from pathlib import Path
from typing import Any, Callable, Optional

import torch
from torch import Tensor

from .._load_models import load_ldm_celebhq
from ._modulation_manipulator import ModulationManipulator


class LDMModulation(ModulationManipulator):
    """
    An unconditional generator of faces. Its deep features h take the role of the conditioning, a concept is h + gamma * d_j.

    The direction d_j is the mean difference of the features between generated faces with and without attribute j, as seen by the SUT.
    The concepts are the tested attribute itself and the attributes that move its score most towards the other value.
    """

    LATENT_STARTS = (11, 18, 25, 31)
    GROUPS = ("D1", "D2", "D3", "M")
    DECODE, PASSES = 8, 1
    BIN = 5  # Directions are averaged over this many consecutive steps.

    def __init__(self, device: torch.device, labels: list[int], gamma: float = 2.0, bank: int = 1024, n_concepts: int = 8, **kwargs: Any) -> None:
        """
        Initialize the manipulator.

        :param device: The device of the generator.
        :param labels: The tested attributes.
        :param gamma: How far a concept is from the seed, as a multiple of the mean difference.
        :param bank: How many faces are generated once to find the directions.
        :param n_concepts: The number of concepts.
        :param kwargs: See ModulationManipulator.
        """
        from diffusers import DDIMScheduler

        super().__init__(device, **kwargs)
        self._labels, self._gamma, self._bank, self._n_concepts = labels, gamma, bank, n_concepts
        self._unet, self._vae, scheduler = load_ldm_celebhq(device)
        self._scheduler = DDIMScheduler.from_config(scheduler.config)
        self._scheduler.set_timesteps(self.STEPS, device=device)
        self._change: Optional[Callable[[tuple[int, int], Tensor], Tensor]] = None
        for group, block in enumerate([*self._unet.down_blocks[-3:], self._unet.mid_block]):
            block.register_forward_hook(lambda m, i, o, group=group: self._hook(group, o))

    def _hook(self, group: int, out: Any) -> Any:
        """Change every feature map a block passes on, down blocks also return their skip connections."""
        if self._change is None or (self.blocks is not None and group not in self.blocks):
            return out
        if torch.is_tensor(out):
            return self._change((group, 0), out)
        skips = tuple(self._change((group, 1 + i), h) for i, h in enumerate(out[1]))
        return skips[-1], skips  # The last skip connection is the output of the block.

    def draw_noise(self, generator: torch.Generator) -> Tensor:
        """
        Draw the noise of a seed.

        :param generator: The source of randomness.
        :returns: The noise.
        """
        return torch.randn(1, 3, 64, 64, generator=generator, device=self._device)

    def step(self, x: Tensor, i: int, weights: Optional[Tensor]) -> Tensor:
        """
        Compute one DDIM step.

        :param x: The latents before the step.
        :param i: The number of the step.
        :param weights: The shares of the concepts.
        :returns: The latents after the step.
        """

        def change(key: tuple[int, int], h: Tensor) -> Tensor:  # The mix of h and the concepts h + gamma * d_j.
            d = self._directions[i // self.BIN, key]
            return h + self._gamma * torch.einsum("nc,cdhw->ndhw", weights.to(h), d.to(h))

        if weights is not None:
            self._change = change
        x = self._run_step(x, i)
        self._change = None
        return x

    def _run_step(self, x: Tensor, i: int) -> Tensor:
        t = self._scheduler.timesteps[i]
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            v = self._unet(x, t, return_dict=False)[0]
        return self._scheduler.step(v.float(), t, x, eta=0.0, return_dict=False)[0]

    def decode(self, x: Tensor) -> Tensor:
        """
        Decode latents.

        :param x: The latents.
        :returns: Images in [-1, 1].
        """
        return self._vae.decode(x, return_dict=False)[0]

    def calibrate(self, sut: Callable[[Tensor], Tensor], cache: Path) -> None:
        """
        Generate the bank of faces, let the SUT predict their attributes, and compute the directions.

        :param sut: Returns the output of the SUT for images.
        :param cache: A folder to store the result.
        """
        noise = torch.randn(self._bank, 3, 64, 64, generator=torch.Generator(self._device).manual_seed(777), device=self._device)
        predictions, directions = cache / f"ldm_bank_{self._bank}.pt", cache / f"ldm_directions_{self._bank}.pt"
        if not predictions.exists():
            torch.save(torch.cat([sut(self.get_images(self._denoise(x))) for x in noise.split(16)]).cpu(), predictions)
        bank = torch.load(predictions, weights_only=True).to(self._device)
        self._chosen = {(c, v): self._choose_attributes(bank, c, v) for c in self._labels for v in (0, 1)}
        if not directions.exists():  # One pass over the bank for all directions.
            weights, total = torch.stack([w for k in self._chosen for _, _, w in self._chosen[k]]).float(), {}
            for idx in torch.arange(len(noise), device=self._device).split(16):
                x, w = noise[idx], weights[:, idx] / self.BIN
                for i in range(self.STEPS):

                    def add(key: tuple[int, int], h: Tensor) -> Tensor:
                        total[i // self.BIN, key] = total.get((i // self.BIN, key), 0) + torch.tensordot(w, h.float(), 1)
                        return h

                    blocks, self.blocks, self._change = self.blocks, None, add
                    x = self._run_step(x, i)
                    self.blocks, self._change = blocks, None
            torch.save({k: v.half().cpu() for k, v in total.items()}, directions)
        self._all_directions = torch.load(directions, weights_only=True)

    def _choose_attributes(self, bank: Tensor, label: int, value: int) -> list[tuple[str, int, Tensor]]:
        """
        Find the concepts for a tested attribute and the value it has in the seed.

        The effect of an attribute is measured among faces with the same value of the tested one. Attributes that nearly coincide with it (|r| > 0.5) are left out.
        """
        has = (bank > 0).float()
        r, found = torch.corrcoef(has.T)[label].nan_to_num(1.0), []
        for group in (has[:, label] == value, torch.ones(len(has), dtype=torch.bool, device=has.device)):  # All faces only if too few have this value.
            for a in range(has.shape[1]):
                with_, without = group & (has[:, a] == 1), group & (has[:, a] == 0)
                if a == label or r[a].abs() > 0.5 or min(with_.sum(), without.sum()) < 16 or a in [f[2] for f in found]:
                    continue
                effect = (bank[with_, label].mean() - bank[without, label].mean()).item() * (-1 if value else 1)
                weight = with_ / with_.sum() - without / without.sum()
                found.append((abs(effect), "+" if effect > 0 else "-", a, weight if effect > 0 else -weight))
            if len(found) >= self._n_concepts:
                break
        found = [f[1:] for f in sorted(found, key=lambda f: -f[0])]
        other, same = has[:, label] != value, has[:, label] == value
        return [("-" if value else "+", label, other / other.sum() - same / same.sum()), *found][: self._n_concepts]

    def choose_concepts(self, label: int, prediction: Tensor) -> None:
        """
        Take the tested attribute and those that move its score most.

        :param label: The tested attribute.
        :param prediction: The output of the SUT for the seed.
        """
        key = (label, int(prediction[label] > 0))
        first = self._n_concepts * list(self._chosen).index(key)
        self.concepts = [sign + str(a) for sign, a, _ in self._chosen[key]]
        self._directions = {k: d[first : first + self._n_concepts].to(self._device) for k, d in self._all_directions.items()}
