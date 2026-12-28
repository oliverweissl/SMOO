from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray

from ._optimizer import Optimizer
from .auxiliary_components import OptimizerCandidate

TSampler = Callable[[int, int], NDArray]


def uniform_sampler(bounds: tuple[float, float]) -> TSampler:
    """Return a sampler drawing genomes uniformly from the bounds.

    :param bounds: Lower and upper bound of every genome entry.
    :returns: Callable ``(n_samples, n_var) -> (n_samples, n_var)`` array.
    """

    def _sample(n_samples: int, n_var: int) -> NDArray:
        return np.random.uniform(bounds[0], bounds[1], size=(n_samples, n_var))

    return _sample


class RandomSearchOptimizer(Optimizer):
    """Multi-objective random search.

    Every iteration draws a fresh, independent batch of genomes from a fixed sampling
    distribution; no information from previous evaluations is used to propose new
    candidates. The non-dominated archive over all evaluated candidates is maintained
    by :meth:`Optimizer.assign_fitness`, so ``best_candidates`` is the Pareto front of
    everything sampled so far. Plugging in the same sampler that seeds a genetic
    algorithm's initial population yields a budget-matched random baseline.
    """

    def __init__(
        self,
        bounds: tuple[float, float],
        num_objectives: int,
        solution_shape: tuple[int, ...],
        batch_size: int,
        sampler: Optional[TSampler] = None,
    ) -> None:
        """
        Initialize the random search optimizer.

        :param bounds: Bounds for every genome entry.
        :param num_objectives: The number of objectives.
        :param solution_shape: The shape of a single solution.
        :param batch_size: Number of candidates drawn per iteration (cf. population size).
        :param sampler: Callable ``(n_samples, n_var) -> array``; uniform within bounds if None.
        """
        super().__init__(num_objectives)
        self._bounds = bounds
        self._batch_size = batch_size
        self._sampler = sampler or uniform_sampler(bounds)
        self.update_problem(solution_shape)

    def _draw(self) -> NDArray:
        x = np.asarray(self._sampler(self._batch_size, self._n_var), dtype=np.float64)
        if x.shape != (self._batch_size, self._n_var):
            raise ValueError(
                f"Sampler returned shape {x.shape}, expected {(self._batch_size, self._n_var)}."
            )
        return self._clip_to_bounds(x)

    def update(self, batch: Optional[NDArray] = None) -> None:
        """
        Move on to a new independent batch of candidates.

        :param batch: A batch from :meth:`draw_ahead`; a new one is drawn if None.
        """
        logging.info("Drawing new random search batch...")
        self._x_current = self._draw() if batch is None else batch.reshape(-1, self._n_var)

    def draw_ahead(self) -> NDArray:
        """
        Draw the next batch without changing the current one.

        :return: The batch as array of shape ``(batch_size, *solution_shape)``.
        """
        x = self._draw()
        return x.reshape((x.shape[0], *self._shape))

    def get_x_current(self) -> NDArray:
        """
        Return the current batch in solution shape.

        :return: The batch as array of shape ``(batch_size, *solution_shape)``.
        """
        return self._x_current.reshape((self._x_current.shape[0], *self._shape))

    def update_problem(self, solution_shape: tuple[int, ...]) -> None:
        """
        Change the solution shape and reset.

        :param solution_shape: The new solution shape.
        """
        self._shape = solution_shape
        self._n_var = int(np.prod(solution_shape))
        self.reset()

    def reset(self) -> None:
        """Reset the archive and draw a fresh batch."""
        self._x_current = self._draw()
        self._best_candidates = [
            OptimizerCandidate(
                solution=np.zeros(self._n_var),
                fitness=[np.inf] * self._num_objectives,
            )
        ]
        self._previous_best = self._best_candidates.copy()
