from types import SimpleNamespace

import torch
from torch import nn

from src.sut import TorchVLMBinaryClassifierSUT, TorchVLMClassifierSUT


class FakeVisionBackbone(nn.Module):
    def __init__(self, hidden_size: int = 8) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.proj = nn.Conv2d(3, hidden_size, kernel_size=1)
        self.gc_enabled = False
        self.gc_disabled = False

    def forward(self, pixel_values, output_hidden_states=True, return_dict=True):
        features = self.proj(pixel_values).flatten(2).transpose(1, 2)
        cls = features.mean(dim=1, keepdim=True)
        return SimpleNamespace(last_hidden_state=torch.cat([cls, features], dim=1))

    def gradient_checkpointing_enable(self):
        self.gc_enabled = True

    def gradient_checkpointing_disable(self):
        self.gc_disabled = True


class FakeMultimodalBackbone(nn.Module):
    def __init__(self, hidden_size: int = 8) -> None:
        super().__init__()
        self.vision_model = FakeVisionBackbone(hidden_size=hidden_size)


class FakeProcessor:
    def __init__(self, image_size: int = 16) -> None:
        self.image_processor = SimpleNamespace(
            size={"height": image_size, "width": image_size},
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
        )


def test_torch_vlm_classifier_matches_classifier_contract_and_backprops():
    backbone = FakeMultimodalBackbone(hidden_size=6)
    sut = TorchVLMClassifierSUT(
        backbone=backbone,
        processor=FakeProcessor(),
        num_classes=5,
        feature_dim=6,
        device=torch.device("cpu"),
        dtype="float32",
    )

    images = torch.rand(2, 3, 20, 20, requires_grad=True)
    logits = sut.process_input(images)

    assert logits.shape == (2, 5)
    loss = logits.sum()
    loss.backward()

    assert images.grad is not None
    assert sut._model.head[-1].weight.grad is not None
    assert backbone.vision_model.proj.weight.grad is None

    valid, pred = sut.input_valid(images.detach(), cond=int(logits[0].argmax().item()))
    assert pred.shape == (2, 5)
    assert pred.requires_grad is False
    assert isinstance(valid, bool)


def test_torch_vlm_binary_matches_binary_contract():
    backbone = FakeMultimodalBackbone(hidden_size=4)
    sut = TorchVLMBinaryClassifierSUT(
        backbone=backbone,
        processor=FakeProcessor(image_size=12),
        num_attributes=7,
        feature_dim=4,
        device=torch.device("cpu"),
        dtype="float32",
    )

    images = torch.rand(3, 1, 10, 10, requires_grad=True)
    logits = sut.process_input(images)

    assert logits.shape == (3, 7)
    logits.mean().backward()
    assert images.grad is not None

    valid, pred = sut.input_valid(images.detach(), cond=2)
    assert valid is True
    assert pred.shape == (3, 7)


def test_torch_vlm_checkpointing_delegates_to_backbone():
    backbone = FakeMultimodalBackbone(hidden_size=6)
    sut = TorchVLMClassifierSUT(
        backbone=backbone,
        processor=FakeProcessor(),
        num_classes=3,
        feature_dim=6,
        device=torch.device("cpu"),
        dtype="float32",
    )

    sut.gradient_checkpointing(enable=True)
    sut.gradient_checkpointing(enable=False)

    assert backbone.vision_model.gc_enabled is True
    assert backbone.vision_model.gc_disabled is True
