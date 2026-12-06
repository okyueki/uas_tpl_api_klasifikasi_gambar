import io
from unittest.mock import patch

import pytest
from PIL import Image

from app.images import MAX_BYTES, MAX_PIXELS, ImageValidationError, decode_image


def _make_image_bytes(
    fmt: str,
    mode: str = "RGB",
    size: tuple[int, int] = (32, 24),
    color: tuple[int, ...] | int = (255, 0, 0),
    exif_orientation: int | None = None,
) -> bytes:
    buf = io.BytesIO()
    img = Image.new(mode, size, color)
    save_kwargs: dict = {}
    if exif_orientation is not None:
        exif = img.getexif()
        exif[274] = exif_orientation  # 274 = Orientation
        save_kwargs["exif"] = exif.tobytes()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def test_decode_valid_jpeg_rgb():
    data = _make_image_bytes("JPEG", mode="RGB", size=(40, 30))
    result = decode_image(data, "image/jpeg")
    assert isinstance(result, Image.Image)
    assert result.mode == "RGB"
    assert result.size == (40, 30)


def test_decode_valid_png_rgba_converts_to_rgb():
    data = _make_image_bytes("PNG", mode="RGBA", size=(20, 20), color=(10, 20, 30, 128))
    result = decode_image(data, "image/png")
    assert result.mode == "RGB"
    assert result.size == (20, 20)


def test_decode_grayscale_png_converts_to_rgb():
    data = _make_image_bytes("PNG", mode="L", size=(16, 16), color=128)
    result = decode_image(data, "image/png")
    assert result.mode == "RGB"
    assert result.size == (16, 16)


def test_decode_exif_orientation_transposes_image():
    # Orientation 6 rotates 90 degrees CW (or 270 CCW), swapping width and height.
    data = _make_image_bytes("JPEG", mode="RGB", size=(40, 20), exif_orientation=6)
    result = decode_image(data, "image/jpeg")
    assert result.mode == "RGB"
    assert result.size == (20, 40)


def test_decode_empty_bytes_raises_400():
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(b"", "image/jpeg")
    assert exc_info.value.status_code == 400


def test_decode_corrupt_bytes_raises_400():
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(b"not-a-valid-image-stream", "image/jpeg")
    assert exc_info.value.status_code == 400


def test_decode_truncated_jpeg_raises_400():
    data = _make_image_bytes("JPEG", mode="RGB", size=(64, 64))
    truncated = data[: len(data) // 2]
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(truncated, "image/jpeg")
    assert exc_info.value.status_code == 400


def test_decode_truncated_png_raises_400():
    data = _make_image_bytes("PNG", mode="RGB", size=(64, 64))
    truncated = data[: len(data) // 2]
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(truncated, "image/png")
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    ("actual_fmt", "declared_mime"),
    [
        ("PNG", "image/jpeg"),
        ("JPEG", "image/png"),
    ],
)
def test_decode_mime_mismatch_raises_400(actual_fmt: str, declared_mime: str):
    data = _make_image_bytes(actual_fmt)
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(data, declared_mime)
    assert exc_info.value.status_code == 400


def test_decode_gif_content_type_raises_415():
    data = _make_image_bytes("GIF", mode="P", color=1)
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(data, "image/gif")
    assert exc_info.value.status_code == 415


def test_decode_gif_payload_disguised_as_jpeg_raises_415():
    data = _make_image_bytes("GIF", mode="P", color=1)
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(data, "image/jpeg")
    assert exc_info.value.status_code == 415


def test_decode_exact_max_bytes_succeeds_and_limit_plus_one_raises_413():
    assert MAX_BYTES == 5242880
    base_jpeg = _make_image_bytes("JPEG", mode="RGB", size=(16, 16))
    # JPEG decoders ignore trailing bytes after EOI (0xFF 0xD9), allowing an exact-size fixture.
    exact_payload = base_jpeg + b"\x00" * (MAX_BYTES - len(base_jpeg))
    assert len(exact_payload) == MAX_BYTES

    result = decode_image(exact_payload, "image/jpeg")
    assert result.mode == "RGB"
    assert result.size == (16, 16)

    oversized_payload = exact_payload + b"\x00"
    assert len(oversized_payload) == MAX_BYTES + 1
    with pytest.raises(ImageValidationError) as exc_info:
        decode_image(oversized_payload, "image/jpeg")
    assert exc_info.value.status_code == 413


def test_decode_pixel_limit_exceeded_raises_413():
    assert MAX_PIXELS == 20000000
    data = _make_image_bytes("PNG", mode="RGB", size=(16, 16))

    class FakeLargeImage:
        format = "PNG"
        size = (5000, 4001)  # 20,005,000 > 20,000,000
        width = 5000
        height = 4001
        closed = False

        def close(self):
            self.closed = True

        def load(self):
            raise AssertionError("Full decode should not happen over pixel limit")

    fake_img = FakeLargeImage()
    with patch("app.images.Image.open", return_value=fake_img):
        with pytest.raises(ImageValidationError) as exc_info:
            decode_image(data, "image/png")
    assert exc_info.value.status_code == 413
    assert fake_img.closed is True


def test_decode_decompression_bomb_raises_413():
    data = _make_image_bytes("PNG", mode="RGB", size=(16, 16))
    with patch(
        "app.images.Image.open",
        side_effect=Image.DecompressionBombError("Image size exceeds limit"),
    ):
        with pytest.raises(ImageValidationError) as exc_info:
            decode_image(data, "image/png")
    assert exc_info.value.status_code == 413
