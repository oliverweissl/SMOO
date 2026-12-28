"""The classifiers under test must get their images exactly as in the reference preprocessing."""

import pytest
import torch
from torch import nn
from torchvision.models import get_model_weights

from models.predictors.load import IMAGENET_SUTS, imagenet_input_size
from src.sut import ClassifierSUT, ImageNetPreprocessing


@pytest.mark.parametrize("name", IMAGENET_SUTS)
def test_same_input_as_the_reference(name):
    model, weights = IMAGENET_SUTS[name]
    size = imagenet_input_size(name)
    x = torch.rand(2, 3, size, size)
    reference = get_model_weights(model)[weights].transforms(resize_size=size)
    assert torch.allclose(ImageNetPreprocessing(nn.Identity(), size)(x), reference(x), atol=1e-6)


def test_scales_the_whole_image_and_keeps_gradients():
    x = torch.rand(2, 3, 256, 256, requires_grad=True)
    sut = ClassifierSUT(ImageNetPreprocessing(nn.Flatten(), 224), device=torch.device("cpu"), require_grad=True)
    out = sut.process_input(x)
    assert out.shape == (2, 3 * 224 * 224)
    out.sum().backward()
    assert (x.grad != 0).all()
