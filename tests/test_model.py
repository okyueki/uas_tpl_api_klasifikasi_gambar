from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image

import app.model as model_module
from app.model import DEFAULT_MODEL_NAME, ImageClassifier


def _make_dummy_image() -> Image.Image:
    return Image.new("RGB", (32, 32), color=(120, 40, 200))


def test_predict_returns_top1_label_confidence_batch_shape_and_inference_mode():
    categories = ["tench", "golden retriever", "tabby cat"]
    logits = torch.tensor([[0.2, 2.5, -0.5]], dtype=torch.float32)
    expected_probs = torch.softmax(logits, dim=1)
    expected_confidence = float(expected_probs[0, 1].item())

    observed: dict = {}

    class FakeModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            observed["shape"] = tuple(x.shape)
            observed["device"] = x.device.type
            observed["inference_mode"] = torch.is_inference_mode_enabled()
            return logits

    def fake_transform(img: Image.Image) -> torch.Tensor:
        assert img.mode == "RGB"
        return torch.zeros((3, 224, 224), dtype=torch.float32)

    classifier = ImageClassifier(
        model=FakeModel().eval(),
        transforms=fake_transform,
        categories=categories,
        model_name="mobilenet_v3_large",
    )

    result = classifier.predict(_make_dummy_image())

    assert observed["shape"] == (1, 3, 224, 224)
    assert observed["device"] == "cpu"
    assert observed["inference_mode"] is True
    assert result["label"] == "golden retriever"
    assert isinstance(result["confidence"], float)
    assert result["confidence"] == pytest.approx(expected_confidence, rel=1e-6)


@pytest.mark.parametrize(
    ("env_value", "expected_ctor_attr", "expected_weights_attr"),
    [
        (
            "mobilenet_v3_large",
            "mobilenet_v3_large",
            "MobileNet_V3_Large_Weights",
        ),
        (
            "efficientnet_b0",
            "efficientnet_b0",
            "EfficientNet_B0_Weights",
        ),
    ],
)
def test_load_constructs_only_selected_model_and_calls_eval(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
    expected_ctor_attr: str,
    expected_weights_attr: str,
):
    monkeypatch.setenv("MODEL_NAME", env_value)

    fake_mobilenet_model = MagicMock()
    fake_mobilenet_model.to.return_value = fake_mobilenet_model
    fake_mobilenet_model.eval.return_value = fake_mobilenet_model

    fake_efficientnet_model = MagicMock()
    fake_efficientnet_model.to.return_value = fake_efficientnet_model
    fake_efficientnet_model.eval.return_value = fake_efficientnet_model

    fake_weights_v2 = MagicMock()
    fake_weights_v2.transforms.return_value = lambda img: torch.zeros((3, 224, 224))
    fake_weights_v2.meta = {"categories": ["cat A", "dog B"]}

    fake_weights_b0 = MagicMock()
    fake_weights_b0.transforms.return_value = lambda img: torch.zeros((3, 224, 224))
    fake_weights_b0.meta = {"categories": ["bird C", "car D"]}

    mock_mobilenet_ctor = MagicMock(return_value=fake_mobilenet_model)
    mock_efficientnet_ctor = MagicMock(return_value=fake_efficientnet_model)

    with (
        patch.object(model_module.models, "mobilenet_v3_large", mock_mobilenet_ctor),
        patch.object(model_module.models, "efficientnet_b0", mock_efficientnet_ctor),
        patch.object(
            model_module.models,
            "MobileNet_V3_Large_Weights",
            SimpleNamespace(IMAGENET1K_V2=fake_weights_v2),
        ),
        patch.object(
            model_module.models,
            "EfficientNet_B0_Weights",
            SimpleNamespace(IMAGENET1K_V1=fake_weights_b0),
        ),
    ):
        classifier = ImageClassifier.load()

    if expected_ctor_attr == "mobilenet_v3_large":
        mock_mobilenet_ctor.assert_called_once_with(weights=fake_weights_v2)
        mock_efficientnet_ctor.assert_not_called()
        fake_mobilenet_model.eval.assert_called_once()
        assert classifier.categories == ["cat A", "dog B"]
    else:
        mock_efficientnet_ctor.assert_called_once_with(weights=fake_weights_b0)
        mock_mobilenet_ctor.assert_not_called()
        fake_efficientnet_model.eval.assert_called_once()
        assert classifier.categories == ["bird C", "car D"]


def test_load_uses_default_model_when_env_unset(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MODEL_NAME", raising=False)
    assert DEFAULT_MODEL_NAME == "mobilenet_v3_large"

    fake_model = MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.eval.return_value = fake_model

    fake_weights = MagicMock()
    fake_weights.transforms.return_value = lambda img: torch.zeros((3, 224, 224))
    fake_weights.meta = {"categories": ["tench"]}

    mock_mobilenet = MagicMock(return_value=fake_model)
    mock_efficientnet = MagicMock()

    with (
        patch.object(model_module.models, "mobilenet_v3_large", mock_mobilenet),
        patch.object(model_module.models, "efficientnet_b0", mock_efficientnet),
        patch.object(
            model_module.models,
            "MobileNet_V3_Large_Weights",
            SimpleNamespace(IMAGENET1K_V2=fake_weights),
        ),
    ):
        classifier = ImageClassifier.load()

    mock_mobilenet.assert_called_once_with(weights=fake_weights)
    mock_efficientnet.assert_not_called()
    assert classifier.model_name == "mobilenet_v3_large"


@pytest.mark.parametrize("bad_name", ["", "resnet50", "mobilenet_v3_small"])
def test_load_rejects_unknown_model_name(
    monkeypatch: pytest.MonkeyPatch,
    bad_name: str,
):
    monkeypatch.setenv("MODEL_NAME", bad_name)
    with pytest.raises(ValueError, match="Unsupported MODEL_NAME"):
        ImageClassifier.load()
