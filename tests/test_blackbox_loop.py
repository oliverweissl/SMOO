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
