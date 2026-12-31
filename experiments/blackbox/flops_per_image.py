"""Cost of one image in one denoising step and of one decoded image, with fvcore as for the baselines (RQ2_Flops.ipynb). fvcore skips fused attention,
so every value is given twice: as in the notebook, and with the attention counted. Run: python flops_per_image.py <output .json>"""

import json
import sys
from pathlib import Path

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]
from _flop import VaeDecodeWrapper, count_flops  # noqa: E402
from diffusers.models.attention_processor import AttnProcessor  # noqa: E402
from steering import Sampler  # noqa: E402

from src.manipulator.diffusion_manipulator._load_models import load_default_sit, load_ldm_celebhq  # noqa: E402


class Step(torch.nn.Module):
    """One step of the sampler: one image, two guidance halves."""

    def __init__(self, model):
        super().__init__()
        self.model, self.sampler = model, Sampler(model, steps=1)

    def forward(self, x, y):
        return self.sampler(x, y)


def main(out: str) -> None:
    device, report = torch.device("cuda:0"), {}
    sit = load_default_sit("models/generators/ldm_im.pt", device)
    x, y = torch.randn(1, 32, 16, 16, device=device), sit.model.y_embedder.embedding_table.weight[:1]
    if sit.model.x_embedder.proj.in_channels != x.shape[1]:
        x = torch.randn(1, sit.model.x_embedder.proj.in_channels, *[int(sit.model.pos_embed.shape[1] ** 0.5) * sit.model.x_embedder.patch_size[0]] * 2, device=device)
    for fused in (True, False):
        for b in sit.model.blocks:
            b.attn.fused_attn = fused
        report[f"imagenet_step{'' if fused else '_attention'}"] = count_flops(Step(sit.model).eval(), (x, y)) / 2
    report["imagenet_decode"] = count_flops(VaeDecodeWrapper(sit.vae), x)
    unet, vae, _ = load_ldm_celebhq(device)
    z = torch.randn(1, 3, 64, 64, device=device)
    report["celeba_step"] = count_flops(unet, (z, torch.tensor([500], device=device)))
    for m in unet.modules():
        if hasattr(m, "set_processor"):
            m.set_processor(AttnProcessor())
    report["celeba_step_attention"] = count_flops(unet, (z, torch.tensor([500], device=device)))
    report["celeba_decode"] = count_flops(VaeDecodeWrapper(vae), z)
    print({k: round(v / 1e12, 4) for k, v in report.items()})
    Path(out).write_text(json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1])
