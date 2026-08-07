from __future__ import annotations

import logging
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ._binary_classifier_sut import BinaryClassifierSUT
from ._classifier_sut import ClassifierSUT

logger = logging.getLogger(__name__)

try:
    from transformers import AutoModel, AutoProcessor
except ModuleNotFoundError:
    AutoModel = None
    AutoProcessor = None


def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype

    resolved = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "auto": torch.float32,
    }.get(dtype)
    if resolved is None:
        raise ValueError(f"Unsupported VLM dtype: {dtype}.")
    return resolved


def _resolve_image_size(processor: Any, override: Optional[int]) -> int:
    if override is not None:
        return override

    image_processor = getattr(processor, "image_processor", processor)
    size = getattr(image_processor, "size", None)
    if isinstance(size, int):
        return size
    if isinstance(size, dict):
        for key in ("height", "width", "shortest_edge", "longest_edge"):
            if key in size and size[key] is not None:
                return int(size[key])
    crop_size = getattr(image_processor, "crop_size", None)
    if isinstance(crop_size, int):
        return crop_size
    if isinstance(crop_size, dict):
        for key in ("height", "width"):
            if key in crop_size and crop_size[key] is not None:
                return int(crop_size[key])
    return 224


def _resolve_norm_stats(processor: Any) -> tuple[list[float], list[float]]:
    image_processor = getattr(processor, "image_processor", processor)
    mean = getattr(image_processor, "image_mean", None) or [0.5, 0.5, 0.5]
    std = getattr(image_processor, "image_std", None) or [0.5, 0.5, 0.5]
    if len(mean) == 1:
        mean = mean * 3
    if len(std) == 1:
        std = std * 3
    return [float(v) for v in mean], [float(v) for v in std]


def _resolve_feature_dim(module: nn.Module) -> int:
    configs = [
        getattr(module, "config", None),
        getattr(getattr(module, "config", None), "vision_config", None),
    ]
    for cfg in configs:
        if cfg is None:
            continue
        for attr in ("hidden_size", "embed_dim", "projection_dim", "output_dim"):
            value = getattr(cfg, attr, None)
            if value is not None:
                return int(value)
    for attr in ("hidden_size", "embed_dim", "projection_dim", "output_dim"):
        value = getattr(module, attr, None)
        if value is not None:
            return int(value)
    raise ValueError(
        f"Could not infer feature dimension from VLM vision module {module.__class__.__name__}."
    )


def _resolve_vision_module(backbone: nn.Module) -> nn.Module:
    for attr in ("vision_model", "vision_tower", "visual", "vision_encoder", "image_tower"):
        if not hasattr(backbone, attr):
            continue
        module = getattr(backbone, attr)
        if isinstance(module, (list, tuple, nn.ModuleList)):
            module = module[0]
        if isinstance(module, nn.Module):
            return module
    return backbone


class TorchVLMTaskAdapter(nn.Module):
    """Differentiable visual task head on top of a frozen multimodal backbone."""

    image_size: int

    def __init__(
        self,
        *,
        model_name: Optional[str] = None,
        num_outputs: int,
        processor: Any = None,
        backbone: Optional[nn.Module] = None,
        feature_dim: Optional[int] = None,
        image_size: Optional[int] = None,
        adapter_dim: int = 0,
        dtype: str | torch.dtype = "auto",
        freeze_backbone: bool = True,
        trust_remote_code: bool = True,
    ) -> None:
        super().__init__()
        if backbone is None:
            if model_name is None:
                raise ValueError("Either model_name or backbone must be provided for TorchVLMTaskAdapter.")
            if AutoModel is None or AutoProcessor is None:
                raise ImportError(
                    "TorchVLMTaskAdapter requires transformers to be installed for Hugging Face loading."
                )
            processor = processor or AutoProcessor.from_pretrained(
                model_name, trust_remote_code=trust_remote_code
            )
            backbone = AutoModel.from_pretrained(
                model_name,
                torch_dtype=None if dtype == "auto" else _resolve_dtype(dtype),
                trust_remote_code=trust_remote_code,
                low_cpu_mem_usage=True,
            )
        elif processor is None:
            processor = object()

        self.backbone = backbone
        self.vision_backbone = _resolve_vision_module(backbone)
        self.image_size = _resolve_image_size(processor, image_size)
        mean, std = _resolve_norm_stats(processor)
        self.register_buffer("_mean", torch.tensor(mean).view(1, -1, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor(std).view(1, -1, 1, 1), persistent=False)

        inferred_dim = feature_dim or _resolve_feature_dim(self.vision_backbone)
        self.compute_dtype = _resolve_dtype(dtype)

        if adapter_dim > 0:
            self.head = nn.Sequential(
                nn.LayerNorm(inferred_dim),
                nn.Linear(inferred_dim, adapter_dim),
                nn.GELU(),
                nn.Linear(adapter_dim, num_outputs),
            )
        else:
            self.head = nn.Sequential(
                nn.LayerNorm(inferred_dim),
                nn.Linear(inferred_dim, num_outputs),
            )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad_(False)

    def forward(self, images: Tensor) -> Tensor:
        pixel_values = self._preprocess(images)
        features = self._encode_visual(pixel_values)
        return self.head(features)

    def _preprocess(self, images: Tensor) -> Tensor:
        if images.ndim != 4:
            raise ValueError(
                f"TorchVLMTaskAdapter expects images shaped [B, C, H, W], got {tuple(images.shape)}."
            )
        if images.size(1) == 1:
            images = images.repeat(1, 3, 1, 1)
        if images.size(1) != 3:
            raise ValueError(f"TorchVLMTaskAdapter requires 1 or 3 channels, got {images.size(1)}.")

        if images.shape[-2:] == (self.image_size, self.image_size):
            resized = images
        else:
            resized = F.interpolate(
                images,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        resized = resized.clamp(0.0, 1.0)
        mean = self._mean.to(device=resized.device, dtype=resized.dtype)
        std = self._std.to(device=resized.device, dtype=resized.dtype)
        normalized = (resized - mean) / std.clamp_min(1e-6)
        return normalized.to(dtype=self.compute_dtype)

    def _encode_visual(self, pixel_values: Tensor) -> Tensor:
        outputs: Any
        try:
            outputs = self.vision_backbone(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True,
            )
        except TypeError:
            outputs = self.vision_backbone(pixel_values)
        return self._pool_features(outputs)

    @staticmethod
    def _pool_features(outputs: Any) -> Tensor:
        if isinstance(outputs, Tensor):
            hidden = outputs
        elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            hidden = outputs.pooler_output
        elif hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            hidden = outputs.last_hidden_state
        elif isinstance(outputs, (tuple, list)):
            hidden = next((o for o in outputs if isinstance(o, Tensor)), None)
            if hidden is None:
                raise ValueError("TorchVLMTaskAdapter could not find tensor features in VLM outputs.")
        else:
            raise ValueError(
                f"TorchVLMTaskAdapter received unsupported backbone output type {type(outputs).__name__}."
            )

        if hidden.ndim == 2:
            return hidden
        if hidden.ndim == 3:
            # Skip CLS pooling assumptions if no patch tokens exist.
            return hidden[:, 1:, :].mean(dim=1) if hidden.size(1) > 1 else hidden[:, 0, :]
        if hidden.ndim == 4:
            return hidden.flatten(start_dim=2).mean(dim=-1)
        raise ValueError(
            f"TorchVLMTaskAdapter cannot pool feature tensor with shape {tuple(hidden.shape)}."
        )

    def gradient_checkpointing_enable(self) -> None:
        for module in (self.backbone, self.vision_backbone):
            if hasattr(module, "gradient_checkpointing_enable"):
                module.gradient_checkpointing_enable()
                return
        logger.warning("Gradient checkpointing not exposed in VLM backbone API.")

    def gradient_checkpointing_disable(self) -> None:
        for module in (self.backbone, self.vision_backbone):
            if hasattr(module, "gradient_checkpointing_disable"):
                module.gradient_checkpointing_disable()
                return
        logger.warning("Gradient checkpointing not exposed in VLM backbone API.")


class TorchVLMClassifierSUT(ClassifierSUT):
    """Differentiable VLM-backed multi-class classifier SUT."""

    _model: TorchVLMTaskAdapter

    def __init__(
        self,
        *,
        model_name: Optional[str] = None,
        num_classes: int,
        processor: Any = None,
        backbone: Optional[nn.Module] = None,
        feature_dim: Optional[int] = None,
        adapter_dim: int = 0,
        image_size: Optional[int] = None,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        require_grad: bool = True,
        dtype: str | torch.dtype = "auto",
        freeze_backbone: bool = True,
        trust_remote_code: bool = True,
    ) -> None:
        adapter = TorchVLMTaskAdapter(
            model_name=model_name,
            num_outputs=num_classes,
            processor=processor,
            backbone=backbone,
            feature_dim=feature_dim,
            adapter_dim=adapter_dim,
            image_size=image_size,
            dtype=dtype,
            freeze_backbone=freeze_backbone,
            trust_remote_code=trust_remote_code,
        )
        super().__init__(
            model=adapter,
            apply_softmax=False,
            batch_size=batch_size,
            device=device,
            require_grad=require_grad,
        )
        self._dtype = adapter.compute_dtype

    def input_valid(self, inpt: Tensor, cond: int) -> tuple[bool, Tensor]:
        previous = self._require_grad
        self._require_grad = False
        try:
            return super().input_valid(inpt, cond)
        finally:
            self._require_grad = previous


class TorchVLMBinaryClassifierSUT(BinaryClassifierSUT):
    """Differentiable VLM-backed multi-attribute binary classifier SUT."""

    _model: TorchVLMTaskAdapter

    def __init__(
        self,
        *,
        model_name: Optional[str] = None,
        num_attributes: int,
        processor: Any = None,
        backbone: Optional[nn.Module] = None,
        feature_dim: Optional[int] = None,
        adapter_dim: int = 0,
        image_size: Optional[int] = None,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        require_grad: bool = True,
        dtype: str | torch.dtype = "auto",
        freeze_backbone: bool = True,
        trust_remote_code: bool = True,
    ) -> None:
        adapter = TorchVLMTaskAdapter(
            model_name=model_name,
            num_outputs=num_attributes,
            processor=processor,
            backbone=backbone,
            feature_dim=feature_dim,
            adapter_dim=adapter_dim,
            image_size=image_size,
            dtype=dtype,
            freeze_backbone=freeze_backbone,
            trust_remote_code=trust_remote_code,
        )
        super().__init__(
            model=adapter,
            batch_size=batch_size,
            device=device,
            require_grad=require_grad,
            apply_sigmoid=False,
        )
        self._dtype = adapter.compute_dtype

    def input_valid(self, inpt: Tensor, cond: int) -> tuple[bool, Tensor]:
        previous = self._require_grad
        self._require_grad = False
        try:
            return super().input_valid(inpt, cond)
        finally:
            self._require_grad = previous
