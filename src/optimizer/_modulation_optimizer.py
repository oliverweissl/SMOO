from __future__ import annotations

from typing import Any, Iterable, Optional

import torch
from torch import Tensor

from ._optimizer import Optimizer
from .auxiliary_components import OptimizerCandidate


class ModulationOptimizer(Optimizer):
    """
    The search of MODUS: find the failure with the smallest visual change, from the outputs of the SUT only.

    A solution holds the share of every concept at every start step. The search applies one concept at a time, from its start step to the last step,
    so every combination of both is a path along which the share grows from 0 to 1. The failure margin observed on a path tells where the prediction will change.
    The next evaluations go to the paths with the smallest expected visual change at this point.
    """

    PROPOSALS = ("guided", "random_paths", "random_mixes")

    def __init__(self, num_objectives: int = 2, round_size: int = 20, proposals: str = "guided") -> None:
        """
        Initialize the optimizer.

        :param num_objectives: The failure margin and the visual change, in this order.
        :param round_size: How many solutions are proposed at once.
        :param proposals: Who chooses the next solutions: the outputs of the SUT (guided), or chance (random_paths, random_mixes), used in the ablation.
        """
        super().__init__(num_objectives)
        assert num_objectives == 2, "The search needs the failure margin and the visual change."
        assert proposals in self.PROPOSALS, f"Unknown proposals {proposals}, choose from {self.PROPOSALS}."
        self._round_size, self._proposals = round_size, proposals

    def init_new(self, margin: Tensor, concepts: int, starts: int, generator: torch.Generator, budget: int) -> None:
        """
        Start the search for a new seed.

        :param margin: The failure margin of the seed.
        :param concepts: The number of concepts.
        :param starts: The number of start steps.
        :param generator: The source of randomness for this seed.
        :param budget: The number of SUT evaluations.
        """
        self._concepts, self._starts, self._gen, self._budget = concepts, starts, generator, budget
        self._device, self._n_var, self._seed_margin = margin.device, concepts * starts, margin
        self._best_candidates, self._previous_best, self._used = [], [], 0
        # Per path: the largest share without and the smallest share with a failure, and the margins there. Share 0 is the seed.
        self._lo, self._lo_margin = self._full(0.0), self._full(0.0) + margin
        self._hi, self._hi_margin = self._full(torch.inf), self._full(torch.inf)
        self._slope = self._full(torch.nan)  # Visual change per share, unknown until the path is visited.
        self.update()

    def get_x_current(self) -> Tensor:
        """
        Get the solutions to evaluate next.

        :returns: The shares, shape: [B, Start Steps, Concepts].
        """
        return self._x_current

    def assign_fitness(self, fitness: Iterable[Tensor], *data: Optional[Iterable[Any]]) -> None:
        """
        Learn from the evaluated solutions and keep the failure with the smallest visual change.

        :param fitness: The failure margins (positive for a failure) and the visual changes.
        :param data: Additional data per solution, returned with the best candidate.
        """
        margin, change = fitness
        self._used += len(margin)
        cost = change.where(margin > 0, torch.inf)
        i = int(cost.argmin())
        self._previous_best = self._best_candidates
        if margin[i] > 0 and (not self._best_candidates or change[i] < self._best_candidates[0].fitness[1]):
            solution = OptimizerCandidate(self._x_current[i], (margin[i].item(), change[i].item()), data=tuple(d[i] for d in data))
            self._best_candidates = [solution]
        if self._visited is None:
            return
        for path, share, m, c in zip(self._visited[0].tolist(), self._visited[1].tolist(), margin, change):
            self._slope[path] = c / share
            if m > 0 and share < self._hi[path]:
                self._hi[path], self._hi_margin[path] = share, m
            elif m <= 0 and share > self._lo[path]:
                self._lo[path], self._lo_margin[path] = share, m

    def update(self) -> None:
        """Choose the solutions of the next round."""
        n = min(self._round_size, self._budget - self._used)
        self._visited = None
        if n <= 0:
            self._x_current = self._x_current[:0]
        elif self._proposals == "random_mixes":
            self._x_current = self._random_mixes(n)
        else:
            self._visited = self._random_paths(n) if self._proposals == "random_paths" else self._guided(n)
            self._x_current = self._on_paths(*self._visited)

    def reset(self) -> None:
        """Forget the last seed."""
        self._best_candidates, self._previous_best = [], []

    def _guided(self, n: int) -> tuple[Tensor, Tensor]:
        """Every path once half way, then the promising ones."""
        new = self._slope.isnan().nonzero()[:n, 0]
        path, share = new, torch.full((len(new),), 0.5, device=self._device)
        if len(new) < n:
            more, shares = self._promising(n - len(new))
            path, share = torch.cat([path, more]), torch.cat([share, shares])
        return path, share

    def _promising(self, n: int) -> tuple[Tensor, Tensor]:
        """Paths with the smallest expected change at the point where the prediction changes, and the share where the margins predict this point."""
        lo, hi, lo_margin = self._lo, self._hi, self._lo_margin
        known = ~self._slope.isnan() & ((hi - lo) > 0.02) & (lo < 0.99)
        # Between a share without and one with a failure: interpolate. Without a failure yet: extend the line from the seed.
        inside = lo + (hi - lo) * (-lo_margin / (self._hi_margin - lo_margin)).clamp(0.15, 0.85)
        rate = ((lo_margin - self._seed_margin) / lo.clamp_min(1e-6)).clamp_min(1e-3)
        beyond = torch.minimum(lo - lo_margin / rate * 1.1, (lo + 1) / 2 + 0.25).clamp(max=1)
        beyond = beyond.maximum(lo + 0.05).clamp(max=1)
        share = torch.where(hi.isinf(), beyond, inside)
        order = (share * self._slope).where(known, torch.inf).argsort()[: min(n, int(known.sum()))]
        if len(order) == 0:
            return self._random_paths(n)
        path = order.repeat(-(-n // len(order)))[:n]
        anywhere = lo[path] + (hi[path].clamp(max=1) - lo[path]) * self._rand(n)
        first = torch.arange(n, device=self._device) < len(order)
        return path, torch.where(first, share[path], anywhere)  # A repeated path gets a random share between its two bounds.

    def _random_paths(self, n: int) -> tuple[Tensor, Tensor]:
        path = torch.randint(self._n_var, (n,), generator=self._gen, device=self._device)
        return path, self._rand(n)

    def _random_mixes(self, n: int) -> Tensor:
        """A random total share per start step, spread over random concepts, from a random start step on."""
        share = self._rand(n, self._starts, 1)
        spread = self._rand(n, self._starts, self._concepts).clamp_min(1e-6).log().mul(-1) ** 3
        first = torch.randint(self._starts, (n, 1), generator=self._gen, device=self._device)
        late = torch.arange(self._starts, device=self._device) >= first
        return share * spread / spread.sum(-1, keepdim=True) * late[..., None]

    def _on_paths(self, path: Tensor, share: Tensor) -> Tensor:
        """The solution at a share of a path: concept path % concepts, from start step path // concepts on."""
        x = torch.zeros(len(path), self._starts, self._concepts, device=self._device)
        for n, (p, s) in enumerate(zip(path.tolist(), share.tolist())):
            x[n, p // self._concepts :, p % self._concepts] = s
        return x

    def _rand(self, *shape: int) -> Tensor:
        return torch.rand(*shape, generator=self._gen, device=self._device)

    def _full(self, value: float) -> Tensor:
        return torch.full((self._n_var,), value, device=self._device)
