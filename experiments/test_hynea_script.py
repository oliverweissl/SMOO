"""Run HyNeA on one of the three tasks of the paper (ImageNet, CelebA, Driving)."""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import logging
import random
from argparse import Namespace

import numpy as np
import torch
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torchvision.models import efficientnet_v2_m, vit_l_16, wide_resnet50_2

from defaults.hynea import ExperimentConfig, HyNeATester
from defaults.logging_utils import setup_logging
from models.predictors.attributes_classifier import AttributeClassifier
from src.manipulator.diffusion_manipulator import (
    LDMHyNeAManipulator,
    SDCNHyNeAManipulator,
    SitHyNeAManipulator,
)
from src.objectives import CriterionCollection
from src.objectives.classifier_criteria import TorchLossCriterion
from src.objectives.image_criteria import MatrixDistance
from src.optimizer import TorchModelOptimizer
from src.sut import BinaryClassifierSUT, ClassifierSUT, YoloSUT

IMAGENET_SUTS = {
    "default": (wide_resnet50_2, "IMAGENET1K_V2"),
    "eff": (efficientnet_v2_m, "IMAGENET1K_V1"),
    "vit": (vit_l_16, "IMAGENET1K_V1"),
}

# Per task: target loss and the learning-rate schedule (lr, max_lr) selected in RQ4.
TASKS = {
    "custom": (CrossEntropyLoss(reduction="none"), (1e-6, 1e-4)),
    "custom_binary": (BCEWithLogitsLoss(reduction="none"), (1e-5, 4e-4)),
    "custom_yolo": (CrossEntropyLoss(reduction="mean"), (1e-4, 4e-3)),
}


# Learning rate for optimizing the starting noise, constant as in the reference code of
# Direct Noise Optimization (Tang et al., ICML 2025), which also uses AdamW.
NOISE_LR = 1e-2
CONTROL_MODES = {"noise": "off", "no_control": "no_control"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_components(task: str, sut_name: str, device: torch.device, ablation: str = "none"):
    """Get the SUT and the matching manipulator for a task."""
    if task == "custom":
        model, weights = IMAGENET_SUTS[sut_name]
        sut = ClassifierSUT(model=model(weights=weights), device=device, require_grad=True)
        manipulator = SitHyNeAManipulator(
            model_file="models/generators/ldm_im.pt",
            device=device,
            control_shape=(1000,),
            control_mode=CONTROL_MODES.get(ablation, "full"),
        )
    elif task == "custom_binary":
        model = AttributeClassifier()
        model.load_state_dict(
            torch.load("models/predictors/resnet_celeb_40_single.pth", weights_only=True)
        )
        sut = BinaryClassifierSUT(
            model=model, device=device, require_grad=True, apply_sigmoid=False
        )
        manipulator = LDMHyNeAManipulator(
            control_shape=(40,),
            device=device,
            diffusion_steps=100,
            control_mode=CONTROL_MODES.get(ablation, "full"),
        )
    else:
        sut = YoloSUT(
            "yolov8n.pt",
            device=device,
            return_confidences=True,
            objectness_exists=False,
            require_grad=True,
        )
        n_detections = sum((512 // stride) ** 2 for stride in (32, 16, 8))
        manipulator = SDCNHyNeAManipulator(
            pipeline_path="stable-diffusion-v1-5/stable-diffusion-v1-5",
            controlnet_path="models/generators/fortuna/controlnet_segmentation",
            control_shape=(80, n_detections),
            device=device,
        )
    return sut, manipulator


def main(cargs: Namespace) -> None:
    setup_logging()
    device = torch.device(f"cuda:{cargs.gpu}")
    if cargs.seed is not None:
        set_seed(cargs.seed)

    loss_fn, (lr, max_lr) = TASKS[cargs.objectives]
    sut, manipulator = get_components(cargs.objectives, cargs.sut, device, cargs.ablation)
    objectives = CriterionCollection(
        MatrixDistance(return_tensor=True), TorchLossCriterion(loss_fn=loss_fn)
    )
    optimize_noise = cargs.ablation == "noise"
    skip = 1 if cargs.ablation == "no_fidelity" else 0  # The fidelity loss comes first.
    optimizer = TorchModelOptimizer(
        grad_optimizer=AdamW,
        grad_optimizer_params={"lr": cargs.lr or (NOISE_LR if optimize_noise else lr)},
        num_objectives=objectives.num_objectives,
        loss_reductor=lambda x: torch.cat([f.flatten() for f in x[skip:] if f.numel() > 0]).sum(),
        scheduler=None if optimize_noise else OneCycleLR,
        scheduler_params={
            "max_lr": cargs.max_lr or max_lr,
            "total_steps": cargs.generations * cargs.pop_size,
        },
    )

    save_as = f"{cargs.path}runs/hynea_{cargs.objectives}"
    save_as += "" if cargs.sut == "default" else f"_{cargs.sut}"
    save_as += "" if cargs.seed is None else f"_seed_{cargs.seed}"
    save_as += "" if cargs.case_seed is None else f"_ablation_{cargs.ablation}"
    config = ExperimentConfig(
        classes=cargs.classes,
        samples_per_class=cargs.num_samples,
        generations=cargs.generations,
        pop_size=cargs.pop_size,
        save_as=save_as,
        max_steps=cargs.max_steps,
        case_seed=cargs.case_seed,
        optimize_noise=optimize_noise,
        sample_ids=cargs.sample_ids,
    )

    HyNeATester(
        manipulator=manipulator,
        sut=sut,
        optimizer=optimizer,
        objectives=objectives,
        config=config,
    ).test()
    logging.info(f"Done, results are in defaults/hynea/{save_as}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--objectives", choices=TASKS, required=True, help="The task.")
    parser.add_argument("-c", "--classes", type=int, nargs="+", required=True)
    parser.add_argument("-n", "--num_samples", type=int, default=10, help="Samples per class.")
    parser.add_argument("-g", "--generations", type=int, default=25)
    parser.add_argument("-p", "--pop_size", type=int, default=100)
    parser.add_argument("--sut", choices=IMAGENET_SUTS, default="default", help="ImageNet SUT.")
    parser.add_argument("--lr", type=float, help="AdamW learning rate (OneCycle overrides it, starting at max_lr / 25).")
    parser.add_argument("--max_lr", type=float, help="Overrides the maximum learning rate.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--path", default="", help="Prefix for the output directory.")
    parser.add_argument(
        "--ablation",
        choices=["none", "noise", "no_fidelity", "no_control"],
        default="none",
        help="ImageNet and CelebA: optimize the starting noise instead of the HyperNet, drop the fidelity loss, or drop the control input.",
    )
    parser.add_argument("--case_seed", type=int, help="Seed every test case, needed to compare ablations.")
    parser.add_argument("--sample_ids", type=int, nargs="+", help="Run only these samples of every class, overrides -n.")
    parser.add_argument("--max_steps", type=int, help="Stop after this many steps, keeps the schedule.")
    args = parser.parse_args()
    if args.ablation != "none" and (args.objectives == "custom_yolo" or args.case_seed is None):
        parser.error("--ablation needs -o custom or custom_binary, and --case_seed.")
    main(args)
