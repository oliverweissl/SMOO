"""Check the black-box steering spaces and the projector on a tiny, randomly initialized SiT (CPU)."""

import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiments/blackbox"))
from space_test import mix_classes, run_case
from steering import Projector, Sampler, Space, collect, contrast, predictability

from src.manipulator.diffusion_manipulator._internal.models.sit import SiT

SPACES = ["noise", "class", "shift", "lora"]


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    model = SiT(
        input_size=8, patch_size=1, in_channels=4, hidden_size=32, decoder_hidden_size=32, encoder_depth=2, depth=3,
        num_heads=8, num_classes=20, z_dims=[8], projector_dim=16, fused_attn=True, qk_norm=False,
    ).eval()
    for n, p in model.named_parameters():  # Zero-initialized gates would block every change.
        if p.ndim > 1 and p.abs().sum() == 0:
            nn.init.normal_(p, std=0.05)
    sampler = Sampler(model, steps=11)
    noise, y = torch.randn(12, 4, 8, 8), model.y_embedder.embedding_table.weight[:12].detach()
    shift, tokens = collect(sampler, noise, y, depth=2, k=8, batch=5)
    return sampler, noise[:1], y[:1], {s: Space(s, sampler, 8, 2, shift, tokens) for s in SPACES}


@pytest.mark.parametrize("name", SPACES)
def test_zero_is_the_seed_and_batches_do_not_mix(setup, name):
    sampler, noise, y, spaces = setup
    seed, z = sampler(noise, y), torch.randn(3, 8)
    z[1] = 0
    out = spaces[name](z, noise, y)
    assert torch.allclose(out[1:2], seed, atol=1e-5)
    assert (out[0] - seed[0]).abs().max() > 1e-4
    assert torch.allclose(out[2:], spaces[name](z[2:], noise, y), atol=1e-5)


def test_projector_finds_the_change_that_gives_the_contrast():
    torch.manual_seed(0)
    jac, z = torch.randn(8, 5), torch.randn(100, 8)
    delta = z @ jac + 0.05 * torch.randn(100, 5)
    want = torch.tensor([-1.0, 1.0, 0, 0, 0])
    got = Projector(z, delta, ridge=1e-3)(want) @ jac
    assert torch.allclose(got, want, atol=0.15)
    assert predictability(z, delta[:, 0]) > 0.9 and predictability(z, torch.randn(100)) < 0.2


def test_contrast_lets_the_target_win():
    logits = torch.tensor([6.0, 1.0, 4.1])
    after = logits + contrast(logits, torch.arange(3), origin=0, target=2)
    assert after[2] - after[0] == pytest.approx(0.5) and after[1] == 1


@pytest.mark.parametrize("name, wanted", [*((s, None) for s in SPACES), ("lora", "last")])
def test_one_round_end_to_end(setup, name, wanted):
    sampler, noise, y, spaces = setup
    head = nn.Linear(3 * 64, 20)
    decode = lambda l: torch.sigmoid(l[:, :3])
    sut = torch.no_grad()(lambda x: head(x.flatten(1)))
    distance = lambda a, b: (a - b).abs().mean((1, 2, 3))
    image = decode(sampler(noise, y))
    logits = sut(image)[0]
    ranking = logits.argsort(descending=True).tolist()
    wanted = ranking[-1] if wanted else None
    args = Namespace(target=wanted, top=5, batch=8, samples=24, lpips=0.02, steps=[1.0, 2.0])
    common = (decode, sut, sut, distance, noise, y, logits, image, logits.argmax().item())
    r = run_case(spaces[name], *common, args, torch.Generator().manual_seed(0))
    assert len(r["margin"]) == 24 and r["queries"] == 32 and set(r["proposals"]) == {"projector", "shuffled", "evolution", "random"}
    assert 0.005 < torch.tensor(r["lpips"]).median() < 0.08
    assert r["target"] == (ranking[1] if wanted is None else wanted)
    assert len(mix_classes(sampler, *common, wanted)["margin"]) == 10


def test_to_8bit_equals_the_saved_png(tmp_path):
    """The search must judge the same image as the evaluation, which reads the PNG."""
    from evaluate import read_png
    from steering import to_8bit
    from torchvision.utils import save_image

    x = torch.rand(3, 32, 32) * 1.2 - 0.1
    save_image(x, tmp_path / "x.png")
    assert torch.equal(read_png(tmp_path / "x.png"), to_8bit(x))
    save_image(to_8bit(x), tmp_path / "y.png")
    assert torch.equal(read_png(tmp_path / "y.png"), to_8bit(x))
