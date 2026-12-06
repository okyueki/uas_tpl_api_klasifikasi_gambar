import math
from pathlib import Path

import pytest

from app.images import decode_image
from app.model import ImageClassifier

FIXTURES_DIR = Path(__file__).parent / "fixtures"

LABELED_IMAGES = [
    ("golden_retriever.jpg", "image/jpeg", "golden retriever"),
    ("coffee_mug.jpg", "image/jpeg", "coffee mug / cup / espresso"),
    ("banana.jpg", "image/jpeg", "banana"),
    ("coffee_mug.png", "image/png", "coffee mug / cup / espresso"),
]


@pytest.mark.integration
@pytest.mark.parametrize("model_name", ["mobilenet_v3_large", "efficientnet_b0"])
def test_real_model_inference_on_jpeg_and_png(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
):
    monkeypatch.setenv("MODEL_NAME", model_name)
    classifier = ImageClassifier.load()

    assert len(classifier.categories) == 1000

    for filename, content_type, expected_hint in LABELED_IMAGES:
        image_bytes = (FIXTURES_DIR / filename).read_bytes()
        image = decode_image(image_bytes, content_type)
        result = classifier.predict(image)

        label = result["label"]
        confidence = result["confidence"]

        assert isinstance(label, str) and len(label) > 0
        assert label in classifier.categories
        assert isinstance(confidence, float)
        assert math.isfinite(confidence)
        assert 0.0 <= confidence <= 1.0

        print(
            f"[integration] model={model_name} file={filename} "
            f"expected=({expected_hint}) predicted={label!r} confidence={confidence:.4f}"
        )
