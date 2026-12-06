"""Image validation and decoding utilities."""

from __future__ import annotations

import io

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 5_242_880  # 5 MiB
MAX_PIXELS = 20_000_000  # 20 million pixels

SUPPORTED_CONTENT_TYPES: dict[str, str] = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
}


class ImageValidationError(Exception):
    """Raised when uploaded image bytes fail HTTP contract validation."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def decode_image(data: bytes, content_type: str | None) -> Image.Image:
    """Validate uploaded bytes and decode into an EXIF-corrected RGB PIL image."""
    if not data:
        raise ImageValidationError(400, "Empty image file.")

    if len(data) > MAX_BYTES:
        raise ImageValidationError(
            413,
            f"File size exceeds maximum limit of {MAX_BYTES} bytes.",
        )

    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    expected_format = SUPPORTED_CONTENT_TYPES.get(media_type)
    if expected_format is None:
        raise ImageValidationError(
            415,
            "Unsupported Content-Type. Only image/jpeg and image/png are supported.",
        )

    buf = io.BytesIO(data)
    img: Image.Image | None = None
    transposed: Image.Image | None = None
    result: Image.Image | None = None
    try:
        img = Image.open(buf)

        width, height = img.size
        if width <= 0 or height <= 0:
            raise ImageValidationError(400, "Invalid image dimensions.")
        if width * height > MAX_PIXELS:
            raise ImageValidationError(
                413,
                f"Image pixel count exceeds maximum limit of {MAX_PIXELS} pixels.",
            )

        actual_format = (img.format or "").upper()
        if actual_format not in SUPPORTED_CONTENT_TYPES.values():
            raise ImageValidationError(
                415,
                f"Unsupported image format: {actual_format or 'unknown'}.",
            )
        if actual_format != expected_format:
            raise ImageValidationError(
                400,
                f"Content-Type '{media_type}' does not match actual format '{actual_format}'.",
            )

        # Force full pixel stream decode so truncated streams fail and buf can close safely.
        img.load()
        transposed = ImageOps.exif_transpose(img)
        result = transposed if transposed.mode == "RGB" else transposed.convert("RGB")
        return result
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            413,
            f"Image pixel count exceeds safety limit of {MAX_PIXELS} pixels.",
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(400, "Invalid, corrupt, or truncated image file.") from exc
    finally:
        if transposed is not None and transposed is not img and transposed is not result:
            transposed.close()
        if img is not None and img is not result:
            img.close()
        buf.close()
