"""Checks for the Mimicry search: independent cases and early termination on any flipped individual."""

import json
from glob import glob

import numpy as np
import pytest
import torch
from defaults.mimicry import ExperimentConfig, MimicryTester
from defaults.mimicry import _mimicry_tester as module
from pymoo.algorithms.moo.age2 import AGEMOEA2
from pymoo.operators.sampling.lhs import LHS

from src.objectives import CriterionCollection
from src.objectives.classifier_criteria import TorchLossCriterion
from src.objectives.image_criteria import MatrixDistance
from src.optimizer import PymooOptimizer
from src.sut import ClassifierSUT


def _optimizer(pop: int = 20) -> PymooOptimizer:
    return PymooOptimizer(
        bounds=(0, 1),
        algorithm=AGEMOEA2,
        algo_params={"pop_size": pop, "sampling": LHS()},
        num_objectives=2,
        solution_shape=(4,),
    )


def test_reset_restarts_from_new_population() -> None:
    """A finished search must not leak its converged population into the next case."""
    opt = _optimizer(50)
    for _ in range(20):
        x = opt.get_x_current()
        opt.assign_fitness((x.sum(1), (x**2).sum(1)), [None] * len(x), x.tolist())
        opt.update()
    assert opt.get_x_current().mean() < 0.2
    opt.reset()
    assert opt.get_x_current().mean() == pytest.approx(0.5, abs=0.05)


class _Manipulator:
    """Renders the mean mixing weight as a constant grey image."""

    def manipulate(self, candidates, cond, weights):  # noqa: ANN001, ANN201
        level = torch.tensor(np.asarray(weights).mean(1), dtype=torch.float32)
        return level[:, None, None, None].expand(-1, 3, 8, 8).clone()


class _Net(torch.nn.Module):
    """Predicts class 1 above the threshold, class 0 below, class 2 is never the maximum."""

    def __init__(self, threshold: float) -> None:
        super().__init__()
        self.threshold = threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        diff = x.mean((1, 2, 3)) - self.threshold
        return torch.stack([-diff, diff, torch.full_like(diff, -5.0)], dim=1)


@pytest.mark.parametrize("threshold,evals,flips", [(0.6, 20, True), (2.0, 80, False)])
def test_early_termination(tmp_path, monkeypatch, threshold, evals, flips) -> None:  # noqa: ANN001
    """The search ends once any individual reaches the target and saves that individual."""
    monkeypatch.setattr(module, "__file__", str(tmp_path / "tester.py"))
    tester = MimicryTester(
        sut=ClassifierSUT(model=_Net(threshold), device=torch.device("cpu")),
        manipulator=_Manipulator(),
        optimizer=_optimizer(),
        objectives=CriterionCollection(
            MatrixDistance(),
            TorchLossCriterion(loss_fn=torch.nn.CrossEntropyLoss(reduction="none")),
        ),
        config=ExperimentConfig(classes=[0], samples_per_class=1, generations=3, save_as="t"),
        frontier_pairs=False,
    )
    y0 = torch.tensor([[2.0, 1.0, -5.0]])
    monkeypatch.setattr(
        tester,
        "_generate_seeds",
        lambda *_, **__: (torch.zeros(1, 1, 4), torch.zeros(1, 1, 3, 8, 8), y0, 1),
    )
    tester.test()
    (path,) = glob(str(tmp_path / "runs" / "t_class_0_*" / "stats.json"))
    stats = json.load(open(path))
    assert stats["budget_used"] == evals
    assert (int(np.argmax(stats["best_0_y_hat"])) == stats["expected_target"]) is flips
