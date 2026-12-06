import io
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.images import MAX_BYTES
from app.main import create_app


def _make_bytes(fmt: str = "JPEG", mode: str = "RGB", size: tuple[int, int] = (24, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, (10, 120, 200)).save(buf, format=fmt)
    return buf.getvalue()


class FakeClassifier:
    def __init__(self, label: str = "golden retriever", confidence: float = 0.875) -> None:
        self.label = label
        self.confidence = confidence
        self.predict_calls = 0

    def predict(self, image: Image.Image) -> dict:
        self.predict_calls += 1
        assert image.mode == "RGB"
        return {"label": self.label, "confidence": self.confidence}


def test_health_and_predict_jpeg_png_call_loader_once():
    load_count = 0
    fake_classifier = FakeClassifier(label="tabby", confidence=0.9125)

    def fake_loader():
        nonlocal load_count
        load_count += 1
        return fake_classifier

    app = create_app(loader=fake_loader)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        jpg_resp = client.post(
            "/predict",
            files={"file": ("sample.jpg", _make_bytes("JPEG"), "image/jpeg")},
        )
        assert jpg_resp.status_code == 200
        assert jpg_resp.json() == {"label": "tabby", "confidence": 0.9125}

        png_resp = client.post(
            "/predict",
            files={"file": ("sample.png", _make_bytes("PNG", mode="RGBA"), "image/png")},
        )
        assert png_resp.status_code == 200
        assert png_resp.json() == {"label": "tabby", "confidence": 0.9125}

    assert load_count == 1
    assert fake_classifier.predict_calls == 2


def test_predict_missing_file_returns_422():
    app = create_app(loader=lambda: FakeClassifier())
    with TestClient(app) as client:
        resp = client.post("/predict")
        assert resp.status_code == 422


def test_predict_empty_corrupt_and_mime_mismatch_return_400():
    app = create_app(loader=lambda: FakeClassifier())
    with TestClient(app) as client:
        empty_resp = client.post(
            "/predict",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        assert empty_resp.status_code == 400
        assert "detail" in empty_resp.json()

        corrupt_resp = client.post(
            "/predict",
            files={"file": ("bad.jpg", b"corrupted-bytes", "image/jpeg")},
        )
        assert corrupt_resp.status_code == 400
        assert "detail" in corrupt_resp.json()

        mismatch_resp = client.post(
            "/predict",
            files={"file": ("wrong.jpg", _make_bytes("PNG"), "image/jpeg")},
        )
        assert mismatch_resp.status_code == 400
        assert "detail" in mismatch_resp.json()


def test_predict_unsupported_format_returns_415():
    app = create_app(loader=lambda: FakeClassifier())
    with TestClient(app) as client:
        gif_resp = client.post(
            "/predict",
            files={"file": ("anim.gif", _make_bytes("GIF", mode="P"), "image/gif")},
        )
        assert gif_resp.status_code == 415
        assert "detail" in gif_resp.json()

        disguised_gif = client.post(
            "/predict",
            files={"file": ("fake.jpg", _make_bytes("GIF", mode="P"), "image/jpeg")},
        )
        assert disguised_gif.status_code == 415
        assert "detail" in disguised_gif.json()


def test_predict_oversize_bytes_and_pixels_return_413():
    app = create_app(loader=lambda: FakeClassifier())
    with TestClient(app) as client:
        oversized = _make_bytes("JPEG") + b"\x00" * (MAX_BYTES + 1)
        resp_bytes = client.post(
            "/predict",
            files={"file": ("huge.jpg", oversized, "image/jpeg")},
        )
        assert resp_bytes.status_code == 413
        assert "detail" in resp_bytes.json()

        with patch("app.images.MAX_PIXELS", 100):
            resp_pixels = client.post(
                "/predict",
                files={"file": ("big_dims.png", _make_bytes("PNG", size=(20, 20)), "image/png")},
            )
        assert resp_pixels.status_code == 413
        assert "detail" in resp_pixels.json()


def test_model_unavailable_returns_503_on_health_and_predict():
    app = create_app(loader=lambda: None)  # type: ignore[arg-type]
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json() == {"detail": "Model not ready"}

        predict = client.post(
            "/predict",
            files={"file": ("sample.jpg", _make_bytes("JPEG"), "image/jpeg")},
        )
        assert predict.status_code == 503
        assert predict.json() == {"detail": "Model not ready"}


def test_inference_exception_returns_generic_500():
    class ExplodingClassifier:
        def predict(self, image: Image.Image) -> dict:
            raise RuntimeError("sensitive internal tensor failure")

    app = create_app(loader=lambda: ExplodingClassifier())
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("sample.jpg", _make_bytes("JPEG"), "image/jpeg")},
        )
        assert resp.status_code == 500
        body = resp.json()
        assert body == {"detail": "Inference failed"}
        assert "sensitive" not in body["detail"]


def test_startup_load_failure_fails_fast():
    def failing_loader():
        raise RuntimeError("Failed to load weights")

    app = create_app(loader=failing_loader)
    with pytest.raises(RuntimeError, match="Failed to load weights"):
        with TestClient(app):
            pass
