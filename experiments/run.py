from __future__ import annotations
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import copy
import random

import numpy as np
import torch

from defaults.early_termination import get_early_termination
from defaults.mmm import ExperimentConfig, MMMTester
from defaults.mmm._genome import active_solution_shape
from defaults.objective_configs import MMM as MMM_OBJECTIVES
from defaults.optimizer_configs import PYMOO_NSGA2_DEFAULT_PARAMS
from defaults.mmm.optimizer_modules import BudgetRepair, BudgetAwareSampling
from src.manipulator.pertubation_manipulator import (
    ImagePertubationManipulator,
    MultimodalManipulator,
    TextualPerturbationManipulator,
)

from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from defaults.logging_utils import setup_logging
from src.objectives import CriterionCollection
from src.optimizer import PymooOptimizer, RandomSearchOptimizer
from src.sut import VLMSUT
from experiments.config.models import MODEL_SPECS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one MMM experiment in SMOO.")
    parser.add_argument("--vlm", required=True, choices=sorted(MODEL_SPECS.keys()))
    parser.add_argument("--mode", required=True, choices=["multi", "image", "text"])
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--selection-dir", default="selection")
    parser.add_argument("--save-as", default=None)
    parser.add_argument(
        "--optimizer",
        choices=["nsga2", "random"],
        default="nsga2",
        help="Search strategy. 'random' is the budget-matched random search baseline.",
    )
    parser.add_argument(
        "--reference-save-as",
        default=None,
        help="Only process samples with a best_result.json in results/<this>/<mode> "
        "(defaults to the VLM name for --optimizer random, i.e. pair with the NSGA-II run).",
    )
    parser.add_argument("--seed", type=int, default=42669)
    parser.add_argument("--pop-size", type=int, default=50)
    parser.add_argument("--num-generations", type=int, default=100)
    parser.add_argument("--budget-max", type=float, default=1.0)
    parser.add_argument("--baseline-iou-min", type=float, default=0.5)
    parser.add_argument("--early-stop-iou-max", type=float, default=0.25)
    parser.add_argument("--early-stop-img-dist-max", type=float, default=0.1)
    parser.add_argument("--early-stop-txt-dist-max", type=float, default=0.3)
    parser.add_argument("--max-resolution", type=int, default=1024)
    parser.add_argument("--min-bbox-area-fraction", type=float, default=0.015)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--served-port", type=int, default=8700)
    return parser.parse_args()


def _infer_dims(manipulator: MultimodalManipulator) -> tuple[int, int]:
    image_dim = 0
    text_dim = 0
    for inner in getattr(manipulator, "_manipulators", []):
        if hasattr(inner, "perturbations"):
            image_dim = len(inner.perturbations)
        if hasattr(inner, "obj_pertubations") and hasattr(inner, "prompt_pertubations"):
            text_dim = len(inner.obj_pertubations) + len(inner.prompt_pertubations)
    if image_dim <= 0 or text_dim <= 0:
        raise ValueError(
            f"Failed to infer MMM manipulator dimensions: image_dim={image_dim}, text_dim={text_dim}"
        )
    return image_dim, text_dim


def main() -> None:
    _ = setup_logging()
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ############# Instantiate Manipulator
    manipulator = MultimodalManipulator(
        manipulator_types=[ImagePertubationManipulator, TextualPerturbationManipulator],
        manipulator_args=[{}, {}],
    )
    image_dim, text_dim = _infer_dims(manipulator)
    solution_shape = active_solution_shape(args.mode, image_dim, text_dim)

    ############# Instantiate SUT
    spec = copy.deepcopy(MODEL_SPECS[args.vlm])
    max_model_len = (
        args.max_model_len if args.max_model_len is not None else spec.pop("max_model_len", None)
    )
    sut = VLMSUT(
        model=spec["model"],
        coord_scale=spec.get("coord_scale"),
        bbox_order=spec.get("bbox_order"),
        prompt_mode=spec.get("prompt_mode", "plain"),
        image_resize=spec.get("image_resize"),
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_new_tokens=args.max_new_tokens,
        max_model_len=max_model_len,
        seed=args.seed,
        served_ports=(args.served_port,),
        sampling_params=spec.get("sampling_params"),
        extra_body=spec.get("extra_body"),
    )

    ############# Instantiate Objectives
    objectives = CriterionCollection(*MMM_OBJECTIVES)

    ############# Instantiate Optimizer
    params = copy.deepcopy(PYMOO_NSGA2_DEFAULT_PARAMS)
    sampling = BudgetAwareSampling(args.budget_max, args.mode, image_dim, text_dim)
    if args.optimizer == "random":
        # Same candidate distribution as the NSGA-II initial population, same batch size and
        # number of iterations (hence the same evaluation budget), but every batch is drawn
        # independently instead of being produced by selection, crossover, and mutation.
        optimizer = RandomSearchOptimizer(
            bounds=params["bounds"],
            num_objectives=objectives.num_objectives,
            solution_shape=solution_shape,
            batch_size=args.pop_size,
            sampler=lambda n_samples, _n_var: sampling._do(None, n_samples),
        )
    else:
        params["algo_params"]["pop_size"] = args.pop_size
        params["algo_params"]["sampling"] = sampling
        params["algo_params"]["repair"] = BudgetRepair(
            args.budget_max, args.mode, image_dim, text_dim
        )
        params["algo_params"]["crossover"] = SBX(prob=0.9, eta=15)
        params["algo_params"]["mutation"] = PM(eta=20)
        optimizer = PymooOptimizer(
            bounds=params["bounds"],
            algorithm=params["algorithm"],
            algo_params=params["algo_params"],
            num_objectives=objectives.num_objectives,
            solution_shape=solution_shape,
            save_history=False,
        )

    ############# Instantiate Early Termination
    early_termination = get_early_termination(
        objectives,
        lambda values: (
            (values[0] <= args.early_stop_iou_max)
            & (values[1] <= args.early_stop_img_dist_max)
            & (values[2] <= args.early_stop_txt_dist_max)
        ),
        fulfill="any",
    )

    ############# Instantiate Config
    config = ExperimentConfig(
        seed=args.seed,
        generations=args.num_generations,
        pop_size=args.pop_size,
        budget_max=args.budget_max,
        baseline_iou=args.baseline_iou_min,
        mode=args.mode,
        save_as=args.save_as
        or (f"random_search/{args.vlm}" if args.optimizer == "random" else args.vlm),
        results_dir=args.results_dir,
        selection_dir=args.selection_dir,
        max_resolution=args.max_resolution,
        min_bbox_area_fraction=args.min_bbox_area_fraction,
        solution_shape=solution_shape,
        reference_save_as=args.reference_save_as
        or (args.vlm if args.optimizer == "random" else None),
    )

    tester = MMMTester(
        sut=sut,
        manipulator=manipulator,
        optimizer=optimizer,
        objectives=objectives,
        config=config,
        early_termination=early_termination,
    )
    tester.test()


if __name__ == "__main__":
    main()
