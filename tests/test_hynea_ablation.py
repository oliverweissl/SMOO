"""Run the HyNeA ablation arms end to end on a tiny, randomly initialized SiT (CPU)."""

import csv
import json
from types import SimpleNamespace

import pytest
import torch
from diffusers import DDIMScheduler, UNet2DModel
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from defaults.hynea import ExperimentConfig, HyNeATester
from src.manipulator.diffusion_manipulator import LDMHyNeAManipulator, SitHyNeAManipulator
from src.manipulator.diffusion_manipulator._internal.models.sit import SiT
from src.objectives import CriterionCollection
from src.objectives.classifier_criteria import TorchLossCriterion
from src.objectives.image_criteria import MatrixDistance
from src.optimizer import TorchModelOptimizer
from src.sut import ClassifierSUT

MODES = {"none": "full", "noise": "off", "no_fidelity": "full", "no_control": "no_control"}


class FakeVAE(nn.Module):
    def decode(self, z):
        return SimpleNamespace(sample=z[:, :3])


def make_manipulator(control_mode):
    torch.manual_seed(0)
    model = SiT(
        input_size=8, patch_size=2, in_channels=4, hidden_size=32, decoder_hidden_size=32,
        encoder_depth=2, depth=3, num_heads=8, num_classes=1000, z_dims=[8], projector_dim=16,
        fused_attn=True, qk_norm=False,
    ).eval()
    nn.init.normal_(model.final_layer.linear.weight, std=0.1)  # Zero-initialized otherwise.
    m = SitHyNeAManipulator.__new__(SitHyNeAManipulator)
    m._device, m._batch_size, m._cfg, m._n_steps = torch.device("cpu"), 0, 1.5, 50
    m._model, m._vae = model, FakeVAE()
    m._latents_scale, m._latents_bias = torch.ones(1), torch.zeros(1)
    m._latent_size, m._in_channels = 8, 4
    m._embed_y = lambda y: model.y_embedder(torch.tensor(y), False)
    m.control_shape, m._control_mode = (1000,), control_mode
    m.make_fresh_hyper_net()
    return m


def run_arm(arm, tmp_path, max_steps=3):
    manipulator = make_manipulator(MODES[arm])
    base = {k: v.clone() for k, v in manipulator._model.state_dict().items()}
    torch.manual_seed(1)
    classifier = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 1000))
    sut = ClassifierSUT(model=classifier, device=torch.device("cpu"), require_grad=True)
    sut.input_valid = lambda image, class_id: (True, sut.process_input(image).detach())
    skip, noise = int(arm == "no_fidelity"), arm == "noise"
    optimizer = TorchModelOptimizer(
        grad_optimizer=AdamW,
        grad_optimizer_params={"lr": 1e-2},
        num_objectives=2,
        loss_reductor=lambda x: torch.cat([f.flatten() for f in x[skip:]]).sum(),
        scheduler=None if noise else OneCycleLR,
        scheduler_params={"max_lr": 1e-2, "total_steps": 100},
    )
    tester = HyNeATester(
        manipulator=manipulator,
        sut=sut,
        optimizer=optimizer,
        objectives=CriterionCollection(
            MatrixDistance(return_tensor=True),
            TorchLossCriterion(loss_fn=nn.CrossEntropyLoss(reduction="none")),
        ),
        config=ExperimentConfig(
            classes=[1, 2], samples_per_class=1, generations=10, pop_size=10,
            save_as=str(tmp_path / arm), max_steps=max_steps, case_seed=0, optimize_noise=noise,
        ),
    )
    tester.test()
    for k, v in manipulator._model.state_dict().items():
        assert torch.equal(v, base[k]), f"{k} of the pretrained model changed."
    cases = {}
    for folder in (tmp_path / arm).iterdir():
        stats = json.loads((folder / "stats.json").read_text())
        with open(folder / "data.csv") as f:
            cases[stats["class_id"]] = (stats, [list(map(float, r.values())) for r in csv.DictReader(f)])
    return cases


def test_arms_are_paired_and_optimize(tmp_path):
    results = {arm: run_arm(arm, tmp_path) for arm in MODES}
    for class_id in (1, 2):
        ref_stats, ref_rows = results["none"][class_id]
        for arm, cases in results.items():
            stats, rows = cases[class_id]
            assert stats["y_0"] == ref_stats["y_0"] and stats["target"] == ref_stats["target"]
            assert rows[0] == pytest.approx(ref_rows[0], rel=1e-4)  # Same start in all arms.
            assert stats["budget_used"] == len(rows) <= 3
            assert len(rows) == 1 or rows[-1][2] < rows[0][2], f"{arm} does not reduce the target loss."


def test_control_input_only_matters_in_full_mode():
    x, y = torch.randn(1, 4, 8, 8), torch.randn(1, 32)
    for mode, matters in (("full", True), ("no_control", False), ("off", False)):
        net = make_manipulator(mode).hyper_net
        for p in net.trainable_parameters():
            nn.init.normal_(p, std=0.05) if p.ndim > 1 else None
        out = [
            net(x, y, c, cfg=1.0, guidance_bounds=(0.0, 1.0), timesteps=3)
            for c in (torch.zeros(1, 1000), torch.eye(1000)[:1])
        ]
        assert torch.allclose(*out) != matters


def make_ldm_manipulator(control_mode):
    torch.manual_seed(0)
    model = UNet2DModel(
        sample_size=8, in_channels=3, out_channels=3, block_out_channels=(8, 16), layers_per_block=1,
        down_block_types=("DownBlock2D", "AttnDownBlock2D"), up_block_types=("AttnUpBlock2D", "UpBlock2D"),
        norm_num_groups=4, attention_head_dim=4,
    ).eval()
    m = LDMHyNeAManipulator.__new__(LDMHyNeAManipulator)
    m._device, m._batch_size, m._diffusion_steps = torch.device("cpu"), 0, 4
    m._model, m._scheduler = model, DDIMScheduler()
    m.control_shape, m._control_mode = (40,), control_mode
    m.make_fresh_hyper_net()
    return m


def test_celeba_arms_start_equal_and_only_full_uses_control():
    x, controls = torch.randn(1, 3, 8, 8), (torch.zeros(1, 40), torch.ones(1, 40))
    start = {}
    for mode, matters in (("full", True), ("no_control", False), ("off", False)):
        m = make_ldm_manipulator(mode)
        net = m.hyper_net
        base = m.get_diff_steps([1], x_0=x)[0][-1]
        start[mode] = net(controls[0], x, timesteps=4)
        assert torch.allclose(start[mode], base, atol=1e-5)  # The pretrained output, as in every arm.
        for zero in (net.zero_in, net.zero_mid, *(z for zs in net.zero_downs for z in zs)):
            for p in zero.parameters():
                nn.init.normal_(p, std=0.5)
        out = [net(c, x, timesteps=4) for c in controls]
        assert torch.allclose(*out, atol=1e-5) != matters
        noise = nn.Parameter(x.clone())
        net(controls[0], noise, timesteps=4).square().sum().backward()
        assert noise.grad.abs().sum() > 0  # Needed for the noise arm.
        if mode != "off":
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.control_mid.parameters())
    assert torch.equal(start["full"], start["off"]) or torch.allclose(start["full"], start["off"], atol=1e-5)
