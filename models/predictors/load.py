"""The classifiers under test, each with the preprocessing it was trained with. Used by all methods."""

import torch
from torch import nn
from torchvision.models import efficientnet_v2_m, get_model_weights, vit_l_16, wide_resnet50_2

from src.sut import ImageNetPreprocessing

from .attributes_classifier import AttributeClassifier

IMAGENET_SUTS = {
    "default": (wide_resnet50_2, "IMAGENET1K_V2"),
    "eff": (efficientnet_v2_m, "IMAGENET1K_V1"),
    "vit": (vit_l_16, "IMAGENET1K_V1"),
}


def imagenet_input_size(name: str) -> int:
    """The input size the published accuracy of the weights was measured with."""
    model, weights = IMAGENET_SUTS[name]
    return get_model_weights(model)[weights].transforms().crop_size[0]


def load_imagenet_classifier(name: str) -> nn.Module:
    """Load an ImageNet classifier that takes images in [0, 1]."""
    model, weights = IMAGENET_SUTS[name]
    return ImageNetPreprocessing(model(weights=weights), imagenet_input_size(name))


def load_celeba_classifier(file: str = "models/predictors/resnet_celeb_40_single.pth") -> nn.Module:
    """Load the CelebA attribute classifier that takes images in [0, 1]. Its authors use 224px and ImageNet normalization."""
    model = AttributeClassifier()
    model.load_state_dict(torch.load(file, weights_only=True))
    return ImageNetPreprocessing(model, 224)
