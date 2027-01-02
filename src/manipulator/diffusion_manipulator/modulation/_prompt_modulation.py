import hashlib
import json
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from ._modulation_manipulator import ModulationManipulator


class PromptModulation(ModulationManipulator):
    """
    A text-conditional generator (Stable Diffusion 1.5). The conditioning is the embedding of the prompt, a concept is another prompt.

    The concepts of a label are the prompts that move the SUT most towards a failure on images of their own. Every concept keeps the tested attribute and adds others.
    """

    LATENT_STARTS = (1, 9, 17, 25)
    GROUPS = ("down 1-2", "down 3 + middle", "up 1", "up 2-3")  # Only blocks with a text input.
    DECODE = 4
    _PARTS = (("down_blocks.0", "down_blocks.1"), ("down_blocks.2", "mid_block"), ("up_blocks.1",), ("up_blocks.2", "up_blocks.3"))

    def __init__(
        self,
        device: torch.device,
        prompts: dict[int, str],
        additions: dict[int, list[str]],
        without: dict[int, str],
        negative: str,
        lora: Optional[str] = None,
        controlnet: Optional[str] = None,
        maps: Optional[str] = None,
        guidance: float = 5.0,
        stack: int = 1,
        own: bool = True,
        images: int = 8,
        n_concepts: int = 8,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the manipulator.

        :param device: The device of the generator.
        :param prompts: The prompt of the seed for every label.
        :param additions: What can be added to the prompt of every label.
        :param without: The prompt without the tested attribute for every label.
        :param negative: The negative prompt.
        :param lora: A LoRA to load.
        :param controlnet: A ControlNet that receives a map. The map is part of the seed and never changed.
        :param maps: The pattern of the files with the maps, needed for the ControlNet.
        :param guidance: The strength of classifier-free guidance.
        :param stack: How many additions one concept can have. Combinations are built from the four best additions.
        :param own: Whether the prompt without the tested attribute is one of the concepts.
        :param images: How many images per prompt are used to measure its effect.
        :param n_concepts: The number of concepts.
        :param kwargs: See ModulationManipulator.
        """
        from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionPipeline

        super().__init__(device, **kwargs)
        self._prompts, self._additions, self._without, self._negative = prompts, additions, without, negative
        self._guidance, self._stack, self._own, self._images, self._n_concepts = guidance, stack, own, images, n_concepts
        name = "stable-diffusion-v1-5/stable-diffusion-v1-5"
        self._pipe = StableDiffusionPipeline.from_pretrained(name, torch_dtype=torch.float16, safety_checker=None).to(device)
        if lora:
            self._pipe.load_lora_weights(lora)
            self._pipe.fuse_lora()
        self._controlnet = ControlNetModel.from_pretrained(controlnet, torch_dtype=torch.float16).to(device) if controlnet else None
        self._maps = sorted(Path().glob(maps)) if maps else []
        assert bool(controlnet) == bool(self._maps), "A ControlNet needs maps."
        self._scheduler = DDIMScheduler.from_config(self._pipe.scheduler.config)  # Has no memory of earlier steps, so generation can start from any step of the seed.
        self._scheduler.set_timesteps(self.STEPS, device=device)
        self._mixed: Optional[Tensor] = None
        for layer, module in self._pipe.unet.named_modules():
            if layer.endswith("attn2"):
                group = next(g for g, part in enumerate(self._PARTS) if layer.startswith(part))
                module.register_forward_pre_hook(lambda m, a, k, group=group: self._hook(group, a, k), with_kwargs=True)

    def _hook(self, group: int, args: Any, kwargs: dict[str, Any]) -> Any:
        """Give the mixed prompt to the selected blocks."""
        if self._mixed is not None and (self.blocks is None or group in self.blocks):
            return args, kwargs | {"encoder_hidden_states": self._mixed}
        return None

    @torch.no_grad()
    def _encode(self, prompts: list[str]) -> Tensor:
        text, negative = self._pipe.encode_prompt(prompts, self._device, 1, True, [self._negative] * len(prompts))
        self._null = negative[:1]
        return text

    def _full_prompt(self, label: int, concept: str) -> str:
        return self._without[label] if concept == "without" else f"{self._prompts[label]} and {concept}" if " with " in self._prompts[label] else f"{self._prompts[label]} with {concept}"

    def calibrate(self, sut: Callable[[Tensor], Tensor], cache: Path) -> None:
        """
        Measure the mean output of the SUT for every label and prompt.

        :param sut: Returns the output of the SUT for images.
        :param cache: A folder to store the result.
        """
        settings = [self._prompts, self._additions, self._negative, self._guidance, self._images]
        file = cache / f"prompts_{hashlib.md5(json.dumps(settings).encode()).hexdigest()[:10]}.json"
        effect = {int(k): v for k, v in json.loads(file.read_text()).items()} if file.exists() else {k: {} for k in self._additions}
        noise = torch.randn(self._images, 4, 64, 64, generator=torch.Generator(self._device).manual_seed(777), device=self._device).half()

        def measure(label: int, concepts: list[str]) -> dict[str, float]:
            missing = [c for c in concepts if c not in effect[label]]
            for concept, text in zip(missing, self._encode([self._full_prompt(label, c) for c in missing]) if missing else []):
                self._base = text[None]
                if self._controlnet is not None:  # Every prompt is measured with the same noises and the same map.
                    self._map = self._load_map(self._maps[0])
                effect[label][concept] = sut(self.get_images(self._denoise(noise)))[:, label].mean().item()
            if missing:
                file.write_text(json.dumps(effect, indent=1))
            return {c: effect[label][c] for c in concepts}

        self._ranking = {}
        for label, additions in self._additions.items():
            scores = measure(label, additions)
            best = sorted(additions, key=scores.get)[:4]
            scores |= measure(label, [" and ".join(c) for k in range(2, self._stack + 1) for c in combinations(best, k)])
            self._ranking[label] = sorted(scores, key=scores.get)

    def set_label(self, label: int) -> None:
        """
        Set what the next seed shall show.

        :param label: The tested attribute.
        """
        n = self._n_concepts
        self.concepts = ["without", *self._ranking[label][: n - 1]] if self._own else self._ranking[label][:n]
        text = self._encode([self._prompts[label], *(self._full_prompt(label, c) for c in self.concepts)])
        self._base, self._others = text[:1], text[1:]

    def choose_concepts(self, label: int, prediction: Tensor) -> None:
        """
        The concepts only depend on the label and were set before.

        :param label: The tested attribute.
        :param prediction: The output of the SUT for the seed.
        """

    def draw_noise(self, generator: torch.Generator) -> Tensor:
        """
        Draw the noise of a seed.

        :param generator: The source of randomness.
        :returns: The noise.
        """
        if self._controlnet is not None:
            self._map = self._load_map(self._maps[int(torch.randint(len(self._maps), (1,), generator=generator, device=self._device))])
        return torch.randn(1, 4, 64, 64, generator=generator, device=self._device).half()

    def _load_map(self, file: Path) -> Tensor:
        """The central square of a map at the size of the image."""
        image = Image.open(file).convert("RGB")
        width = int(image.width * 512 / image.height)
        left = (width - 512) // 2
        image = image.resize((width, 512), Image.LANCZOS).crop((left, 0, left + 512, 512))
        return torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].half().to(self._device) / 255

    def step(self, x: Tensor, i: int, weights: Optional[Tensor]) -> Tensor:
        """
        Compute one DDIM step.

        :param x: The latents before the step.
        :param i: The number of the step.
        :param weights: The shares of the concepts.
        :returns: The latents after the step.
        """
        n, t, null = len(x), self._scheduler.timesteps[i], self._null.expand(len(x), -1, -1)
        kept = torch.cat([null, self._base.expand(n, -1, -1)])
        if weights is not None:
            self._mixed = torch.cat([null, self.mix(self._base, self._others, weights, n)])
        v_null, v = self._predict(torch.cat([x, x]), t, kept).chunk(2)
        self._mixed = None
        return self._scheduler.step(v_null + self._guidance * (v - v_null), t, x, return_dict=False)[0]

    def _predict(self, x: Tensor, t: Tensor, text: Tensor) -> Tensor:
        if self._controlnet is None:
            return self._pipe.unet(x, t, encoder_hidden_states=text, return_dict=False)[0]
        down, mid = self._controlnet(x, t, encoder_hidden_states=text, controlnet_cond=self._map.expand(len(x), -1, -1, -1), return_dict=False)
        return self._pipe.unet(
            x, t, encoder_hidden_states=text, down_block_additional_residuals=down, mid_block_additional_residual=mid, return_dict=False
        )[0]

    def decode(self, x: Tensor) -> Tensor:
        """
        Decode latents.

        :param x: The latents.
        :returns: Images in [-1, 1].
        """
        return self._pipe.vae.decode(x / self._pipe.vae.config.scaling_factor, return_dict=False)[0]
