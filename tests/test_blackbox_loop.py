"""Check the budgeted black-box search on a linear stand-in for generator and SUT (CPU)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiments/blackbox"))
from full_loop import lead, search


def problem(gap):
    torch.manual_seed(0)
    jac, seed = torch.randn(32, 20) * 0.1, torch.randn(20) * 0.1
    seed[3], seed[7] = gap, gap / 2
    return (lambda z: z), (lambda x: seed + x @ jac), seed


@pytest.mark.parametrize("method", ["projector", "evolution"])
def test_search_reaches_the_target_and_stops(method):
    images, sut, seed = problem(gap=8.0)
    x, logits, hit, used, history = search(images, sut, 32, seed, 7, 0.5, torch.Generator().manual_seed(0), method)
    assert hit.any() and used < 2500 and used == 100 * len(history)
    assert (logits[hit].argmax(1) == 7).all() and torch.allclose(sut(x), logits)


def test_search_never_exceeds_the_budget():
    images, _, seed = problem(gap=8.0)
    calls = []

    def sut(x):  # Never changes its prediction.
        calls.append(len(x))
        return seed.expand(len(x), -1) + 1e-3 * torch.randn(len(x), 20)

    _, _, hit, used, _ = search(images, sut, 32, seed, 7, 0.5, torch.Generator().manual_seed(0), budget=250)
    assert not hit.any() and used == sum(calls) == 250


def test_lead_is_positive_only_for_the_predicted_target():
    assert lead(torch.tensor([[1.0, 3.0, 2.0], [1.0, 2.0, 3.0]]), 1).tolist() == [1.0, -1.0]


@pytest.mark.parametrize("target", [7, None])
@pytest.mark.parametrize("method", ["projector", "evolution", "random", "search"])
def test_shrink_search_keeps_the_smallest_failure(method, target):
    from shrink_loop import shrink_search

    images, sut, seed = problem(gap=2.0)
    best, history = shrink_search(images, sut, lambda x: x.norm(dim=1), 32, seed, target, 0.5, torch.Generator().manual_seed(0), method, budget=290)
    assert (best["logits"].argmax() == 7 if target else best["logits"].argmax() != 3) and history[-1]["used"] == 290
    found = [h["best_lpips"] for h in history if h["best_lpips"]]
    assert found == sorted(found, reverse=True) and found[-1] == best["lpips"].item()


@pytest.mark.parametrize("blind", [False, True])
@pytest.mark.parametrize("target", [7, None])
@pytest.mark.parametrize("method", ["projector", "evolution", "random", "search"])
def test_guided_search_keeps_the_best_failure(method, target, blind):
    from guided_loop import guided_search

    images, sut, seed = problem(gap=2.0)
    probe = lambda z: (z, sut(z), z.norm(dim=1) / 10, 1 - z[:, 0].abs())
    best, history = guided_search(probe, 32, seed, torch.tensor(1.0), target, None, lambda n: torch.randn(n, 32), lambda z: z, 0.5,
                                  torch.Generator().manual_seed(0), method, blind, budget=290)
    assert (best["logits"].argmax() == 7 if target else best["logits"].argmax() != 3) and history[-1]["used"] == 290
    costs = [h["cost"] for h in history if h["cost"] is not None]
    assert costs == sorted(costs, reverse=True) and costs[-1] == best["cost"].item()


def test_convex_mix_only_allows_real_mixes():
    from steering import ConvexMix

    space = ConvexMix(None, torch.zeros(1, 6), torch.randn(5, 6), (0, 4, 8))
    for z in (space.project(torch.randn(50, 15) * 3), space.sample(50, torch.Generator().manual_seed(0)), space.warm(12)):
        w = z.view(-1, 3, 5)
        assert w.min() >= 0 and w.sum(-1).max() <= 1.001
        assert torch.allclose(space.project(z), z, atol=1e-5)
    assert (space.warm(12).view(-1, 3, 5)[..., 1:] == 0).all()


@pytest.mark.parametrize("target", [None, 1])
def test_boundary_scan_finds_the_flip_and_spends_the_budget_there(target):
    from boundary_loop import Search
    from steering import ConvexMix

    torch.manual_seed(0)
    seed = torch.tensor([4.0, 2.0, 1.5, 1.0, 0.5, 0.0])
    space = ConvexMix(None, torch.zeros(1, 6), torch.eye(6)[1:], (0, 4, 8))
    effect = torch.tensor([3.0, 2.0, 0.5])  # Early phases change more.

    def probe(z):  # The share of a class raises its logit and lowers that of the origin.
        w = (z.view(-1, 3, 5) * effect[:, None]).sum(1)
        return z, seed + torch.cat([-w.sum(1, keepdim=True), w], 1), z.norm(dim=1)

    s = Search(probe, space, seed, target, torch.Generator().manual_seed(0))
    for _ in range(6):
        s.scan(20)
    assert len(s.z) == 121 and s.best is not None and s.gain(s.best["logits"][None]) > 0
    # Class 1 needs w = 1, from phase 0 that is a share of 1 / 5.5.
    assert s.best["lpips"] < 1.1 * (1 / 5.5) * 3**0.5
    for method in ("projector", "random", "evolution"):
        c = s.copy()
        c.combine(20, method)
        assert len(c.z) == 141 and len(s.z) == 121 and c.best["lpips"] <= s.best["lpips"]


def test_noise_mix_keeps_the_length_of_the_noise():
    from steering import NoiseMix

    torch.manual_seed(0)
    seed, others = torch.randn(1, 4, 16, 16), torch.randn(6, 4, 16, 16)
    space = NoiseMix(lambda x, y: x, torch.zeros(1, 3), others)
    x = space(space.project(torch.rand(10, 6)), [seed])
    assert torch.allclose(x.flatten(1).norm(dim=1), seed.norm().expand(10), rtol=0.1)
    assert torch.allclose(space(torch.zeros(1, 6), [seed]), seed)
