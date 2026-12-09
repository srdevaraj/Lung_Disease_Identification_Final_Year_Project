"""In-memory upload validation for chest X-ray images (PNG, JPG, JPEG)."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

from app.core.exceptions import FileValidationError

ALLOWED_IMAGE_FORMATS = frozenset({"PNG", "JPEG"})
ALLOWED_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})
READ_CHUNK_SIZE = 1024 * 1024  # 1 MB chunks


@dataclass(frozen=True)
class ValidatedUploadImage:
    """In-memory validated image payload and safe metadata."""

    image: Image.Image
    image_format: str
    width: int
    height: int
    size_bytes: int
    filename: str | None


def _sanitize_filename(filename: str | None) -> str | None:
    """Strip any directory components from an uploaded filename."""
    if not filename:
        return None
    cleaned = Path(filename).name.strip()
    return cleaned or None


async def read_and_validate_xray_upload(
    upload_file: UploadFile,
    max_upload_size_mb: int = 10,
) -> ValidatedUploadImage:
    """Read an uploaded file in memory up to the size limit and verify real image bytes.

    Validates actual file contents using Pillow (`verify` + `load`) rather than
    relying solely on filename extensions or MIME headers. Never writes to disk.
    """
    if upload_file is None:
        raise FileValidationError("No chest X-ray image file was provided.", status_code=400)

    safe_filename = _sanitize_filename(upload_file.filename)
    max_bytes = max_upload_size_mb * 1024 * 1024

    chunks: list[bytes] = []
    total_bytes = 0

    try:
        while True:
            chunk = await upload_file.read(READ_CHUNK_SIZE)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise FileValidationError(
                    f"Uploaded file exceeds the maximum allowed size of {max_upload_size_mb} MB.",
                    status_code=413,
                )
            chunks.append(chunk)
    finally:
        await upload_file.close()

    if total_bytes == 0:
        raise FileValidationError("Uploaded file is empty.", status_code=400)

    raw_bytes = b"".join(chunks)
    del chunks

    # Reject obviously unsupported non-image extensions only if extension is present and not allowed?
    # Better: always inspect real bytes first so mislabeled formats get accurate 415 vs 400.
    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            detected_format = (probe.format or "").upper()
            probe.verify()
    except Image.DecompressionBombError as exc:
        raise FileValidationError(
            "Image resolution exceeds safe processing limits.",
            status_code=400,
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        # Check if extension hints at an unsupported image format vs corrupted data.
        ext = Path(safe_filename).suffix.lower() if safe_filename else ""
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise FileValidationError(
                "Unsupported file format. Only PNG, JPG, and JPEG images are accepted.",
                status_code=415,
            ) from exc
        raise FileValidationError(
            "Invalid or corrupted image file. Unable to decode image contents.",
            status_code=400,
        ) from exc

    if detected_format not in ALLOWED_IMAGE_FORMATS:
        raise FileValidationError(
            f"Unsupported image format '{detected_format or 'unknown'}'. "
            "Only PNG, JPG, and JPEG images are accepted.",
            status_code=415,
        )

    try:
        with Image.open(BytesIO(raw_bytes)) as img_handle:
            img_handle.load()
            width, height = img_handle.size
            if width <= 0 or height <= 0:
                raise FileValidationError("Image has invalid dimensions.", status_code=400)
            if width < 32 or height < 32:
                raise FileValidationError(
                    "Image dimensions are too small for evaluation (minimum 32x32 pixels).",
                    status_code=400,
                )
            supported_modes = {
                "1",
                "L",
                "LA",
                "P",
                "PA",
                "RGB",
                "RGBA",
                "I",
                "I;16",
                "I;16L",
                "I;16B",
                "I;16N",
                "F",
                "YCbCr",
            }
            if img_handle.mode not in supported_modes:
                raise FileValidationError(
                    f"Unsupported image color mode '{img_handle.mode}'.",
                    status_code=415,
                )
            preserved_image = img_handle.copy()
            preserved_image.info = dict(getattr(img_handle, "info", {}) or {})
    except FileValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise FileValidationError(
            "Image resolution exceeds safe processing limits.",
            status_code=400,
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise FileValidationError(
            "Invalid or corrupted image data.",
            status_code=400,
        ) from exc

    return ValidatedUploadImage(
        image=preserved_image,
        image_format=detected_format,
        width=width,
        height=height,
        size_bytes=total_bytes,
        filename=safe_filename,
    )
