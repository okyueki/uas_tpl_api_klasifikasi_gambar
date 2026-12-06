"""Pretrained ImageNet classifier wrapper for CPU inference."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image
from torchvision import models

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "mobilenet_v3_large"


@dataclass(frozen=True)
class _ModelSpec:
    builder_attr: str
    weights_enum_attr: str
    weights_member: str


MODEL_SPECS: dict[str, _ModelSpec] = {
    "mobilenet_v3_large": _ModelSpec(
        builder_attr="mobilenet_v3_large",
        weights_enum_attr="MobileNet_V3_Large_Weights",
        weights_member="IMAGENET1K_V2",
    ),
    "efficientnet_b0": _ModelSpec(
        builder_attr="efficientnet_b0",
        weights_enum_attr="EfficientNet_B0_Weights",
        weights_member="IMAGENET1K_V1",
    ),
}


class ImageClassifier:
    """CPU ImageNet classifier holding a single active model and its transforms."""

    def __init__(
        self,
        model: torch.nn.Module,
        transforms: Callable[[Image.Image], torch.Tensor],
        categories: Sequence[str],
        model_name: str = DEFAULT_MODEL_NAME,
        weights_name: str = "",
    ) -> None:
        self.model = model
        self.transforms = transforms
        self.categories = list(categories)
        self.model_name = model_name
        self.weights_name = weights_name

    @classmethod
    def load(cls, model_name: str | None = None) -> ImageClassifier:
        """Load the configured pretrained torchvision model onto CPU in eval mode."""
        raw_name = model_name if model_name is not None else os.environ.get("MODEL_NAME")
        selected = DEFAULT_MODEL_NAME if raw_name is None else raw_name.strip()

        spec = MODEL_SPECS.get(selected)
        if spec is None:
            allowed = ", ".join(MODEL_SPECS.keys())
            raise ValueError(
                f"Unsupported MODEL_NAME: {raw_name!r}. Expected one of: {allowed}."
            )

        weights_enum = getattr(models, spec.weights_enum_attr)
        weights: Any = getattr(weights_enum, spec.weights_member)
        builder = getattr(models, spec.builder_attr)

        model = builder(weights=weights)
        model = model.to("cpu")
        model.eval()

        categories = list(weights.meta["categories"])
        transforms = weights.transforms()
        weights_label = f"{spec.weights_enum_attr}.{spec.weights_member}"

        logger.info(
            "Loaded model=%s weights=%s categories=%d torch_threads=%d",
            selected,
            weights_label,
            len(categories),
            torch.get_num_threads(),
        )
        return cls(
            model=model,
            transforms=transforms,
            categories=categories,
            model_name=selected,
            weights_name=weights_label,
        )

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Run single-image CPU inference and return top-1 label and softmax confidence."""
        tensor = self.transforms(image).unsqueeze(0).to("cpu")
        with torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)
            confidence_tensor, idx_tensor = torch.max(probs, dim=1)

        idx = int(idx_tensor.item())
        confidence = float(confidence_tensor.item())
        if not math.isfinite(confidence):
            raise RuntimeError("Model produced non-finite confidence score.")

        return {
            "label": self.categories[idx],
            "confidence": confidence,
        }
