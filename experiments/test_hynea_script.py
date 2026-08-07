import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import logging
from argparse import Namespace

import numpy as np
import random
import torch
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
from src.sut import (
    BinaryClassifierSUT,
    ClassifierSUT,
    TorchVLMBinaryClassifierSUT,
    TorchVLMClassifierSUT,
    YoloSUT,
)


VLM_DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"


def build_objectives(objective_name: str, vlm_task_head: str) -> list[object]:
    if objective_name == "custom":
        return [
            MatrixDistance(return_tensor=True),
            TorchLossCriterion(loss_fn=torch.nn.CrossEntropyLoss(reduction="none")),
        ]
    if objective_name == "custom_binary":
        return [
            MatrixDistance(return_tensor=True),
            TorchLossCriterion(loss_fn=torch.nn.BCEWithLogitsLoss(reduction="none")),
        ]
    if objective_name == "custom_yolo":
        return [
            MatrixDistance(return_tensor=True),
            TorchLossCriterion(loss_fn=torch.nn.CrossEntropyLoss(reduction="mean")),
        ]
    if objective_name == "custom_vlm":
        loss_fn = (
            torch.nn.CrossEntropyLoss(reduction="none")
            if vlm_task_head == "multiclass"
            else torch.nn.BCEWithLogitsLoss(reduction="none")
        )
        return [MatrixDistance(return_tensor=True), TorchLossCriterion(loss_fn=loss_fn)]
    raise NotImplementedError(f"Objective {objective_name} has no defined criteria.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def default_vlm_num_outputs(task_head: str) -> int:
    return 1000 if task_head == "multiclass" else 40


def normalize_save_suffix(model_name: str) -> str:
    return model_name.split("/")[-1].replace("-", "_").replace(".", "_")


def instantiate_vlm_branch(cargs: Namespace, device: torch.device):
    num_outputs = cargs.vlm_num_outputs or default_vlm_num_outputs(cargs.vlm_task_head)
    common_kwargs = dict(
        model_name=cargs.vlm_model,
        processor=None,
        feature_dim=None,
        adapter_dim=cargs.vlm_adapter_dim,
        image_size=cargs.vlm_image_size,
        batch_size=cargs.vlm_microbatch_size,
        device=device,
        require_grad=True,
        dtype=cargs.vlm_dtype,
        freeze_backbone=not cargs.vlm_unfreeze_backbone,
        trust_remote_code=cargs.vlm_trust_remote_code,
    )

    if cargs.vlm_task_head == "multiclass":
        sut = TorchVLMClassifierSUT(num_classes=num_outputs, **common_kwargs)
        manipulator = SitHyNeAManipulator(
            model_file="/home/weissl/Projects/SMOO/models/generators/ldm_im.pt",
            device=device,
            batch_size=1,
            control_shape=(num_outputs,),
        )
    else:
        sut = TorchVLMBinaryClassifierSUT(num_attributes=num_outputs, **common_kwargs)
        manipulator = LDMHyNeAManipulator(
            control_shape=(num_outputs,),
            batch_size=1,
            device=device,
            diffusion_steps=100,
        )
    return sut, manipulator, num_outputs


def main(cargs: Namespace) -> None:
    _ = setup_logging()

    logging.info("Load and instantiate HyNeA components.")
    device = torch.device(f"cuda:{cargs.gpu}" if torch.cuda.is_available() else "cpu")

    seed_str = ""
    if cargs.seed is not None:
        set_seed(cargs.seed)
        seed_str = f"seed_{cargs.seed}"

    if cargs.objectives == "custom_vlm" and cargs.pop_size == 100:
        logging.info("Using conservative VLM default pop_size=1 instead of the global default 100.")
        cargs.pop_size = 1

    match cargs.objectives:
        case "custom":
            match cargs.sut:
                case "default":
                    model = wide_resnet50_2(weights="IMAGENET1K_V2")
                case "vit":
                    model = vit_l_16(weights="IMAGENET1K_V1")
                case "eff":
                    model = efficientnet_v2_m(weights="IMAGENET1K_V1")
                case _:
                    raise NotImplementedError(f"No SUT defined for {cargs.sut}")
            sut = ClassifierSUT(
                model=model,
                device=device,
                require_grad=True,
            )
            manipulator = SitHyNeAManipulator(
                model_file="/home/weissl/Projects/SMOO/models/generators/ldm_im.pt",
                device=device,
                control_shape=(1000,),
            )
            save_suffix = "" if cargs.sut == "default" else f"_{cargs.sut}"
        case "custom_binary":
            aclass = AttributeClassifier()
            aclass.load_state_dict(
                torch.load("models/predictors/resnet_celeb_40_single.pth", weights_only=True)
            )

            sut = BinaryClassifierSUT(
                model=aclass,
                device=device,
                require_grad=True,
                apply_sigmoid=False,
            )

            manipulator = LDMHyNeAManipulator(
                control_shape=(40,),
                device=device,
                diffusion_steps=100,
            )
            save_suffix = ""
        case "custom_yolo":
            sut = YoloSUT(
                "yolov8n.pt",
                device=device,
                return_confidences=True,
                objectness_exists=False,
                require_grad=True,
            )

            image_size = 512
            yolo_detections = int(sum((image_size / s) ** 2 for s in [32, 16, 8]))
            manipulator = SDCNHyNeAManipulator(
                pipeline_path="runwayml/stable-diffusion-v1-5",
                controlnet_path="/home/weissl/Projects/DrivingDiff/checkpoint-1500/controlnet",
                control_shape=(80, yolo_detections),
                device=device,
            )
            save_suffix = ""
        case "custom_vlm":
            sut, manipulator, _ = instantiate_vlm_branch(cargs, device)
            save_suffix = (
                f"_{cargs.vlm_task_head}_{normalize_save_suffix(cargs.vlm_model)}"
            )
        case _:
            raise NotImplementedError(
                f"Objective {cargs.objectives} has no defined SUT and manipulator in this experiment."
            )

    objectives = CriterionCollection(*build_objectives(cargs.objectives, cargs.vlm_task_head))

    optimizer = TorchModelOptimizer(
        grad_optimizer=AdamW,
        grad_optimizer_params={"lr": cargs.lr},
        num_objectives=objectives.num_objectives,
        loss_reductor=lambda x: torch.cat([f.flatten() for f in x if f.numel() > 0]).sum(),
        scheduler=OneCycleLR,
        scheduler_params={"max_lr": cargs.max_lr, "total_steps": cargs.generations * cargs.pop_size},
    )

    config = ExperimentConfig(
        classes=list(cargs.classes),
        samples_per_class=cargs.num_samples,
        generations=cargs.generations,
        pop_size=cargs.pop_size,
        save_as=f"{cargs.path}runs/hynea_{cargs.objectives}{save_suffix}"
        + ("" if cargs.seed is None else f"_{seed_str}"),
        run_targeted=cargs.targeted,
        optimizer_schedule=list(),
    )

    tester = HyNeATester(
        manipulator=manipulator,
        sut=sut,
        optimizer=optimizer,
        objectives=objectives,
        config=config,
    )
    logging.info("Run tester.")
    tester.test()


if __name__ == "__main__":
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    parser = argparse.ArgumentParser(description="Run HyNeA tester.")
    parser.add_argument("-c", "--classes", type=int, nargs="+", required=True)
    parser.add_argument("-n", "--num_samples", type=int, required=True)
    parser.add_argument("-g", "--generations", type=int, required=True)
    parser.add_argument("-p", "--pop_size", type=int, default=100)
    parser.add_argument("-o", "--objectives", type=str, required=True)
    parser.add_argument("-ut", "--untargeted", action="store_false", dest="targeted")
    parser.add_argument("--sut", type=str, default="default", help="The SUT to test.")
    parser.add_argument("--lr", type=float, default=1e-6, help="Learning rate.")
    parser.add_argument("--max_lr", type=float, default=1e-4, help="Max learning rate.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--path", type=str, default="")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--vlm_model", type=str, default=VLM_DEFAULT_MODEL)
    parser.add_argument(
        "--vlm_task_head",
        type=str,
        choices=["multiclass", "multi_binary"],
        default="multiclass",
    )
    parser.add_argument("--vlm_num_outputs", type=int, default=None)
    parser.add_argument(
        "--vlm_dtype",
        type=str,
        choices=["auto", "float32", "float16", "bfloat16"],
        default="bfloat16",
    )
    parser.add_argument("--vlm_image_size", type=int, default=None)
    parser.add_argument("--vlm_adapter_dim", type=int, default=0)
    parser.add_argument("--vlm_microbatch_size", type=int, default=1)
    parser.add_argument("--vlm_unfreeze_backbone", action="store_true")
    parser.add_argument(
        "--vlm_trust_remote_code",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.set_defaults(targeted=True)

    args = parser.parse_args()
    main(args)
