"""The module for SUT models."""

from ..utils.optional_import import optional_import
from ._binary_classifier_sut import BinaryClassifierSUT
from ._classifier_sut import ClassifierSUT
from ._preprocessing import ImageNetPreprocessing
from ._sut import SUT
from ._torch_vlm_sut import TorchVLMBinaryClassifierSUT, TorchVLMClassifierSUT

YoloSUT = optional_import("src.sut._yolo_sut", "YoloSUT")
VLMSUT = optional_import("src.sut._vlm_sut", "VLMSUT")

__all__ = [
    "SUT",
    "ClassifierSUT",
    "ImageNetPreprocessing",
    "BinaryClassifierSUT",
    "TorchVLMClassifierSUT",
    "TorchVLMBinaryClassifierSUT",
    "YoloSUT",
    "VLMSUT",
]
