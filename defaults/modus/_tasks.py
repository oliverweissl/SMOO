"""What differs between the tasks of the paper: generator, concepts, SUT and tested labels. The method itself is in the tester and the same for all."""

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

from models.predictors.load import load_celeba_classifier, load_imagenet_classifier
from src.manipulator.diffusion_manipulator.modulation import LDMModulation, ModulationManipulator, PromptModulation, SiTModulation
from src.sut import SUT, BinaryClassifierSUT, ClassifierSUT, YoloSUT


@dataclass
class Task:
    """One task."""

    labels: dict[int, str]  # The tested classes or attributes. Test case i uses label i modulo their number.
    output: str  # The kind of output of the SUT, see FailureMargin.
    manipulator: Callable[..., ModulationManipulator]
    sut: Callable[[str, torch.device], SUT]
    blocks: Optional[tuple[int, ...]] = None  # Result of the block selection, None: all.
    generator: dict[str, Any] = field(default_factory=dict)  # Parameters that can be changed for a pilot.
    fixed: dict[str, Any] = field(default_factory=dict)
    required: bool = True  # Whether the SUT has to see the label in the seed. Otherwise, both values of an attribute are tested.


CELEBA = {
    0: "5_o_Clock_Shadow", 17: "Gray_Hair", 21: "Mouth_Slightly_Open", 13: "Chubby", 15: "Eyeglasses",
    16: "Goatee", 18: "Heavy_Makeup", 20: "Male", 31: "Smiling", 5: "Bangs",
}  # fmt: skip
FACES = {5: "Bangs", 15: "Eyeglasses", 16: "Goatee", 18: "Heavy_Makeup", 20: "Male", 31: "Smiling"}
LOOKS = [
    "gray hair", "blond hair", "black hair", "curly hair", "a bald head", "bangs", "a hat", "eyeglasses", "earrings", "a necktie", "a beard", "a mustache",
    "heavy makeup", "red lipstick", "pale skin", "a big nose", "narrow eyes", "a chubby face", "an open mouth", "wrinkles", "a smiling face",
]  # fmt: skip
SAME = {  # Additions that are the tested attribute itself or would hide it.
    5: ["bangs", "a bald head"], 15: ["eyeglasses"], 16: ["a beard", "a mustache"], 18: ["heavy makeup", "red lipstick"], 20: [], 31: ["a smiling face", "an open mouth"],
}  # fmt: skip
PERSON = "A photo of a person"
SCENE = "A photorealistic urban traffic scene with cars, traffic lights, and stop signs, clear skies, daytime, featuring a {}"
OBJECTS = {2: "car", 5: "bus", 7: "truck", 9: "traffic light", 11: "stop sign"}
CONDITIONS = ["street lights at night", "dense fog", "heavy rain on a wet road", "heavy snowfall", "low sun and strong glare", "motion blur", "construction works", "dense traffic"]


def _binary(_: str, device: torch.device) -> SUT:
    return BinaryClassifierSUT(load_celeba_classifier(), batch_size=20, device=device, apply_sigmoid=False)


TASKS = {
    "imagenet": Task(
        labels={c: str(c) for c in (1, 2, 3, 4, 5, 6, 7, 8, 850, 963)},
        output="multiclass",
        manipulator=SiTModulation,
        sut=lambda name, device: ClassifierSUT(load_imagenet_classifier(name), batch_size=20, device=device),
        generator={"guidance": 1.5, "n_concepts": 8},
        fixed={"model_file": "models/generators/ldm_im.pt"},
    ),
    "celeba": Task(
        labels=CELEBA,
        output="binary",
        manipulator=LDMModulation,
        sut=_binary,
        blocks=(1,),
        generator={"gamma": 2.0, "bank": 1024, "n_concepts": 8},
        fixed={"labels": list(CELEBA)},
        required=False,
    ),
    # Experiment: the same SUT with the face generator of GIFTbench. Not in the paper.
    "faces": Task(
        labels=FACES,
        output="binary",
        manipulator=PromptModulation,
        sut=_binary,
        generator={"guidance": 5.0, "stack": 1, "own": True, "images": 8, "n_concepts": 8},
        fixed={
            "prompts": {
                5: f"{PERSON} with bangs", 15: f"{PERSON} with eyeglasses", 16: f"{PERSON} with a goatee", 18: f"{PERSON} with heavy makeup",
                20: "A photo of a man", 31: f"{PERSON} with a smiling face",
            },
            "additions": {k: [x for x in LOOKS if x not in SAME[k]] for k in FACES},
            "without": {k: "A photo of a woman" if k == 20 else PERSON for k in FACES},
            "negative": "blurry, distorted, cartoon, sketch",
            "lora": "models/generators/celeb-lora-512.safetensors",
        },
    ),
    # Waits for the original ControlNet. Concepts are ranked as for the faces, this has not been run yet.
    "driving": Task(
        labels=OBJECTS,
        output="detection",
        manipulator=PromptModulation,
        sut=lambda _, device: YoloSUT("yolov8n.pt", batch_size=20, device=device, return_confidences=True, objectness_exists=False),
        generator={"guidance": 5.0, "stack": 1, "own": False, "images": 8, "n_concepts": 8},
        fixed={
            "prompts": {k: SCENE.format(v) for k, v in OBJECTS.items()},
            "additions": {k: [*CONDITIONS, *(f"a {v}" for j, v in OBJECTS.items() if j != k)] for k in OBJECTS},
            "without": {k: SCENE.split(", featuring")[0] for k in OBJECTS},
            "negative": "blurry, distorted, ugly, low quality, cartoon, sketch",
            "controlnet": "models/generators/fortuna/controlnet_segmentation",
            "maps": "_data_semantics/training/semantic_rgb/*.png",
        },
    ),
}  # fmt: skip
