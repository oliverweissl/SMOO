from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch
from torch import Tensor

from ..._candidate import Candidate, CandidateList
from ..._manipulator import Manipulator

TWeights = Optional[Callable[[int], Tensor]]


@dataclass
class ModulationCandidate(Candidate):
    """A seed and the modulations applied to it."""

    states: list[Tensor]  # The latent of the seed before every denoising step.
    weights: Optional[Tensor] = None  # Shares of the concepts, shape: [B, Start Steps, Concepts].
    others: dict[Any, Tensor] = field(default_factory=dict)  # What the ablations mix into the latents.


class ModulationManipulator(Manipulator):
    """
    Mixes the conditioning of other concepts into selected blocks and denoising steps of a frozen diffusion model.

    Everything that defines the method is implemented here and the same for every generator: e = (1 - sum_j w_j) e_0 + sum_j w_j e_j.
    A subclass only says how its generator computes one denoising step with this mix, what the concepts are, and into which groups its blocks are divided.
    """

    STEPS: int = 50
    LATENT_STARTS: tuple[int, ...]  # Start steps for mixed latents, at the same four noise levels for every generator.
    GROUPS: tuple[str, ...]  # The groups of blocks that can receive the mix, in the order of the network.
    DECODE: int = 20  # How many latents are decoded at once.
    PASSES: int = 2  # Images per latent and step that pass through the network, 2 with classifier-free guidance.
    VARIANTS = ("conditioning", "latents", "noise", "latent_noise")

    concepts: list[Any]  # The concepts for the current seed.

    def __init__(
        self,
        device: torch.device,
        blocks: Optional[tuple[int, ...]] = None,
        starts: tuple[int, ...] = (0, 4, 8, 14),
        variant: str = "conditioning",
        batch_size: int = 20,
    ) -> None:
        """
        Initialize the manipulator.

        :param device: The device of the generator.
        :param blocks: The groups of blocks that receive the mix, the others keep the conditioning of the seed. None: all blocks.
        :param starts: The denoising steps from which a concept can be mixed in.
        :param variant: What is mixed. Ablations: the latents that the seed reaches under the concepts (latents), the starting noise (noise), or the noise within a latent (latent_noise).
        :param batch_size: How many images are generated at once.
        """
        assert variant in self.VARIANTS, f"Unknown variant {variant}, choose from {self.VARIANTS}."
        self._device, self.blocks, self._variant, self._batch_size = device, blocks, variant, batch_size
        self.starts = (0,) if variant == "noise" else tuple(starts)
        self.generator_samples = 0  # Images that passed through the denoising network, to calculate the computational cost.

    """What differs between generators."""

    @abstractmethod
    def draw_noise(self, generator: torch.Generator) -> Tensor:
        """
        Draw the noise of a seed.

        :param generator: The source of randomness.
        :returns: The noise, shape: [1, C, H, W].
        """
        ...

    @abstractmethod
    def step(self, x: Tensor, i: int, weights: Optional[Tensor]) -> Tensor:
        """
        Compute one denoising step.

        :param x: The latents before the step.
        :param i: The number of the step.
        :param weights: The shares of the concepts, shape: [B, Concepts]. None: the conditioning of the seed.
        :returns: The latents after the step.
        """
        ...

    @abstractmethod
    def decode(self, x: Tensor) -> Tensor:
        """
        Decode latents.

        :param x: The latents.
        :returns: Images in [-1, 1].
        """
        ...

    @abstractmethod
    def choose_concepts(self, label: int, prediction: Tensor) -> None:
        """
        Choose the concepts for a seed: those that move the SUT most towards a failure.

        :param label: The tested class or attribute.
        :param prediction: The output of the SUT for the seed.
        """
        ...

    def set_label(self, label: int) -> None:
        """
        Set what the next seed shall show.

        :param label: The tested class or attribute.
        """

    def calibrate(self, sut: Callable[[Tensor], Tensor], cache: Path) -> None:
        """
        Measure once how the concepts affect the SUT, if its output for the seed does not already tell it. Uses images of its own, never those of a test case.

        :param sut: Returns the output of the SUT for images.
        :param cache: A folder to store the result.
        """

    def split_latent(self, states: list[Tensor], i: int) -> tuple[Tensor, Tensor, float]:
        """
        Split a latent into the part of the image and the part of the noise.

        :param states: The latents of the seed.
        :param i: The step.
        :returns: The part of the image, the part of the noise, and the scale of the noise at this step.
        """
        raise NotImplementedError(f"Changing the noise within a latent is not implemented for {self.__class__.__name__}.")

    """What is the same for every generator."""

    def mix(self, base: Tensor, others: Tensor, weights: Optional[Tensor], n: int) -> Tensor:
        """
        Mix the conditioning of the seed with those of the concepts.

        :param base: The conditioning of the seed, shape: [1, ...].
        :param others: The conditioning of every concept, shape: [Concepts, ...].
        :param weights: The shares of the concepts, shape: [B, Concepts].
        :param n: The batch size.
        :returns: One conditioning per element, shape: [B, ...].
        """
        if weights is None:
            return base.expand(n, *base.shape[1:])
        moved = torch.einsum("nc,cd->nd", weights.to(others), (others - base).flatten(1))
        return base + moved.view(len(weights), *base.shape[1:])

    def generate_seed(self, generator: torch.Generator) -> tuple[ModulationCandidate, Tensor]:
        """
        Generate an unchanged image.

        :param generator: The source of randomness.
        :returns: The candidate and its image.
        """
        states: list[Tensor] = []
        return ModulationCandidate(states), self.get_images(self._denoise(self.draw_noise(generator), states=states))

    def prepare(self, candidate: ModulationCandidate, case: int) -> tuple[int, int]:
        """
        Compute what a variant needs once per seed, after the concepts are chosen.

        :param candidate: The seed.
        :param case: The number of the test case, seeds the additional noise of the ablations.
        :returns: The number of directions and of start steps the search can use.
        """
        n, first = len(self.concepts), candidate.states[0]
        if self._variant == "latents":
            reached: list[Tensor] = []
            full = torch.eye(n, device=self._device)
            self._denoise(first.expand(n, -1, -1, -1), lambda i: full, states=reached, stop=max(self.starts) + 1)
            candidate.others = {s: reached[s] for s in self.starts}
        elif self._variant != "conditioning":
            # The starting noise has only one start step. It gets as many directions as the other variants have paths.
            n, base = (4 * n, 5 * 10**7) if self._variant == "noise" else (n, 6 * 10**7)
            gen = torch.Generator(self._device).manual_seed(base + case)
            candidate.others = {"noise": torch.randn(n, *first.shape[1:], generator=gen, device=self._device)}
        return n, len(self.starts)

    def manipulate(self, candidates: CandidateList[ModulationCandidate], **_: Any) -> Tensor:
        """
        Generate the images of one seed with the modulations of the candidate. Steps before the first change are those of the seed.

        :param candidates: A list with one candidate.
        :param _: Unused kwargs.
        :returns: The latents of the images.
        """
        (candidate,) = candidates
        w, states = candidate.weights, candidate.states
        assert w.min() >= 0 and w.sum(-1).max() <= 1.001, "The shares are no mix."
        used, out = (w.sum(-1) > 0).float(), [None] * len(w)
        first = torch.where(used.any(1), used.argmax(1), len(self.starts) - 1)
        for f in first.unique().tolist():
            for idx in (first == f).nonzero()[:, 0].split(self._batch_size):
                start, part = self.starts[f], w[idx]
                if self._variant == "conditioning":
                    shares = lambda i, part=part: part[:, sum(i >= s for s in self.starts) - 1]
                    x = self._denoise(states[start].expand(len(idx), -1, -1, -1), shares, start)
                else:  # The latent is changed once, all later steps run as usual.
                    x = self._denoise(self._mix_latents(candidate, part[:, f], start), None, start)
                for j, latent in zip(idx.tolist(), x):
                    out[j] = latent
        return torch.stack(out)

    def get_images(self, z: Tensor) -> Tensor:
        """
        Decode latents to the images that are stored: rounded to 8 bit, so the SUT sees exactly what is saved.

        :param z: The latents.
        :returns: The images in [0, 1].
        """
        with torch.no_grad():
            images = [self.decode(c).float() * 0.5 + 0.5 for b in z.split(self._batch_size) for c in b.split(self.DECODE)]
        return (torch.cat(images).clamp(0, 1) * 255 + 0.5).floor() / 255

    @torch.no_grad()
    def _denoise(self, x: Tensor, weights: TWeights = None, start: int = 0, states: Optional[list[Tensor]] = None, stop: Optional[int] = None) -> Tensor:
        """Run the steps from start on. weights(i) are the shares at step i, states receives the latent before every step."""
        for i in range(start, stop or self.STEPS):
            if states is not None:
                states.append(x)
            self.generator_samples += len(x) * self.PASSES
            x = self.step(x, i, None if weights is None else weights(i))
        return x

    def _mix_latents(self, candidate: ModulationCandidate, w: Tensor, start: int) -> Tensor:
        """The changed latent of an ablation."""
        states = candidate.states
        w = w.to(states[0])
        keep = (1 - w.sum(1))[:, None, None, None]
        if self._variant == "latents":
            return keep * states[start] + torch.einsum("nc,cdhw->ndhw", w, candidate.others[start])
        image, own, scale = (0, states[0], 1.0) if self._variant == "noise" else self.split_latent(states, start)
        other = scale * candidate.others["noise"].to(own)
        x = keep * own + torch.einsum("nc,cdhw->ndhw", w, other)
        length = own.norm() * (1 - w.sum(1)) + w @ other.flatten(1).norm(dim=1)  # A mix of noises is shorter than noise.
        return image + x * (length / x.flatten(1).norm(dim=1))[:, None, None, None]
