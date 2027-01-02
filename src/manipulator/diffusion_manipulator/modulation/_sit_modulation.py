from typing import Any, Optional

import torch
from torch import Tensor

from .._load_models import load_default_sit
from ._modulation_manipulator import ModulationManipulator


class SiTModulation(ModulationManipulator):
    """A class-conditional diffusion transformer. The conditioning is the class embedding, the concepts are the classes the SUT finds most likely after the tested one."""

    LATENT_STARTS = (4, 8, 14, 20)
    GROUPS = ("blocks 1-7", "blocks 8-14", "blocks 15-21", "blocks 22-28")

    def __init__(self, device: torch.device, model_file: str, guidance: float = 1.5, n_concepts: int = 8, **kwargs: Any) -> None:
        """
        Initialize the manipulator.

        :param device: The device of the generator.
        :param model_file: The weights.
        :param guidance: The strength of classifier-free guidance.
        :param n_concepts: The number of concepts.
        :param kwargs: See ModulationManipulator.
        """
        super().__init__(device, **kwargs)
        self._container = load_default_sit(model_file, device)
        self._model, self._guidance, self._n_concepts = self._container.model, guidance, n_concepts
        self._model.requires_grad_(False)
        self._table = self._model.y_embedder.embedding_table.weight
        self._grid = torch.linspace(1, 0, self.STEPS + 1, device=device)
        self._group = {b: b * len(self.GROUPS) // len(self._model.blocks) for b in range(len(self._model.blocks))}

    def set_label(self, label: int) -> None:
        """
        Set the class of the next seed.

        :param label: The class.
        """
        self._base, self._others = self._table[label][None], None

    def choose_concepts(self, label: int, prediction: Tensor) -> None:
        """
        Take the most likely classes after the tested one.

        :param label: The tested class.
        :param prediction: The output of the SUT for the seed.
        """
        self.concepts = [c for c in prediction.argsort(descending=True).tolist() if c != label][: self._n_concepts]
        self._others = self._table[self.concepts]

    def draw_noise(self, generator: torch.Generator) -> Tensor:
        """
        Draw the noise of a seed.

        :param generator: The source of randomness.
        :returns: The noise.
        """
        size = self._container.latent_size
        return torch.randn(1, self._container.in_channels, size, size, generator=generator, device=self._device)

    def step(self, x: Tensor, i: int, weights: Optional[Tensor]) -> Tensor:
        """
        Compute one Euler step.

        :param x: The latents before the step.
        :param i: The number of the step.
        :param weights: The shares of the concepts.
        :returns: The latents after the step.
        """
        m, n, (t, t_next) = self._model, len(x), self._grid[i : i + 2]
        with torch.autocast("cuda", torch.bfloat16):
            null = self._table[m.y_embedder.num_classes].expand(n, -1)
            h = m.x_embedder(torch.cat([x, x])) + m.pos_embed
            time = m.t_embedder(t.expand(2 * n))
            mixed = time + torch.cat([self.mix(self._base, self._others, weights, n), null])
            kept = mixed if self.blocks is None else time + torch.cat([self._base.expand(n, -1), null])
            for b, block in enumerate(m.blocks):
                h = block(h, mixed if self.blocks is None or self._group[b] in self.blocks else kept)
            v, v_null = m.unpatchify(m.final_layer(h, kept)).chunk(2)
            return x + (t_next - t) * (v_null + self._guidance * (v - v_null))

    def decode(self, x: Tensor) -> Tensor:
        """
        Decode latents.

        :param x: The latents.
        :returns: Images in [-1, 1].
        """
        with torch.autocast("cuda", torch.bfloat16):
            return self._container.vae.decode(x / self._container.latents_scale + self._container.latents_bias).sample

    def split_latent(self, states: list[Tensor], i: int) -> tuple[Tensor, Tensor, float]:
        """
        Split a latent x_t = (1 - t) image + t noise. The step taken from here gives noise - image.

        :param states: The latents of the seed.
        :param i: The step.
        :returns: The part of the image, the part of the noise, and the scale of the noise.
        """
        t, t_next = self._grid[i].item(), self._grid[i + 1].item()
        v = (states[i + 1] - states[i]) / (t_next - t)
        return (1 - t) * (states[i] - t * v), t * (states[i] + (1 - t) * v), t
