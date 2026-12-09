"""Image loading and preprocessing utilities for Chest X-Ray AI inference."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Sequence, Union

import cv2
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from app.core.exceptions import ImagePreprocessingError

ImageInput = Union[Image.Image, bytes, str, Path]


def load_rgb_image(image_input: ImageInput) -> Image.Image:
    """Load an image from PIL, bytes, or file path and convert it to 3-channel RGB."""
    if isinstance(image_input, Image.Image):
        image = image_input
    elif isinstance(image_input, (bytes, bytearray)):
        if not image_input:
            raise ImagePreprocessingError("Input image bytes are empty.")
        try:
            image = Image.open(BytesIO(image_input))
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise ImagePreprocessingError(f"Failed to decode image bytes: {exc}") from exc
    elif isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise ImagePreprocessingError(f"Image file does not exist: {path}")
        try:
            with Image.open(path) as opened:
                opened.load()
                image = opened.copy()
        except (UnidentifiedImageError, OSError) as exc:
            raise ImagePreprocessingError(f"Failed to open image '{path}': {exc}") from exc
    else:
        raise ImagePreprocessingError(
            f"Unsupported image input type: {type(image_input).__name__}"
        )

    return inspect_and_prepare_image(image).rgb_image


def preprocess_xray_image(
    image_input: ImageInput,
    target_size: Sequence[int] = (224, 224),
    mean: Sequence[float] = (0.4967, 0.4967, 0.4967),
    std: Sequence[float] = (0.2478, 0.2478, 0.2478),
) -> torch.Tensor:
    """Convert an image into a normalized CPU tensor of shape (1, 3, H, W)."""
    if len(target_size) != 2:
        raise ImagePreprocessingError(f"target_size must have 2 elements, got {target_size}")
    if len(mean) != 3 or len(std) != 3:
        raise ImagePreprocessingError("Normalization mean and std must each have 3 values.")
    if any(float(s) == 0.0 for s in std):
        raise ImagePreprocessingError("Normalization std values must be non-zero.")

    rgb_image = load_rgb_image(image_input)
    rgb_array = np.asarray(rgb_image, dtype=np.uint8)

    target_h, target_w = int(target_size[0]), int(target_size[1])
    resized = cv2.resize(rgb_array, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    scaled = resized.astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (scaled - mean_arr) / std_arr

    chw = np.transpose(normalized, (2, 0, 1))
    tensor = torch.from_numpy(chw).unsqueeze(0).to(dtype=torch.float32, device="cpu").contiguous()
    if not torch.isfinite(tensor).all():
        raise ImagePreprocessingError("Preprocessed tensor contains non-finite values.")
    return tensor


from dataclasses import dataclass, field  # noqa: E402
from io import BytesIO as _BytesIO  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from typing import Any as _Any  # noqa: E402

SUPPORTED_IMAGE_MODES: frozenset[str] = frozenset(
    {"1", "L", "LA", "P", "PA", "RGB", "RGBA", "I", "I;16", "I;16L", "I;16B", "I;16N", "F", "YCbCr"}
)
RESIZE_STRATEGY_DIRECT = "direct_linear_224x224"


@dataclass(frozen=True)
class PreparedImageInfo:
    """Result of bit-depth-safe, polarity-aware radiograph inspection and RGB preparation."""

    rgb_image: Image.Image
    original_mode: str
    bit_depth: int
    width: int
    height: int
    resize_strategy: str = RESIZE_STRATEGY_DIRECT
    polarity_status: str = "standard_or_unknown"
    warnings: list[str] = field(default_factory=list)

    def as_log_metadata(self, target_size: Sequence[int] = (224, 224)) -> dict[str, _Any]:
        """Return safe technical preprocessing metadata without exposing pixel or patient data."""
        return {
            "original_mode": self.original_mode,
            "bit_depth": self.bit_depth,
            "original_dimensions": f"{self.width}x{self.height}",
            "resize_strategy": self.resize_strategy,
            "polarity_status": self.polarity_status,
            "final_tensor_shape": f"(1, 3, {int(target_size[0])}, {int(target_size[1])})",
            "warning_count": len(self.warnings),
        }


def _detect_explicit_polarity(image: Image.Image) -> str | None:
    """Inspect metadata/EXIF for explicit MONOCHROME1 or MONOCHROME2 indicators."""
    info = dict(getattr(image, "info", {}) or {})
    text_chunks = getattr(image, "text", None)
    if isinstance(text_chunks, dict):
        info.update(text_chunks)
    if str(info.get("polarity_normalized", "")).strip().lower() == "true":
        return "ALREADY_NORMALIZED"

    for key, raw_val in info.items():
        key_l = str(key).lower()
        val_u = str(raw_val).upper()
        if "MONOCHROME1" in val_u:
            return "MONOCHROME1"
        if "MONOCHROME2" in val_u:
            return "MONOCHROME2"
        if "photometric" in key_l and val_u.strip() == "0":
            return "MONOCHROME1"
        if "photometric" in key_l and val_u.strip() == "1":
            return "MONOCHROME2"

    try:
        exif = image.getexif()
        if exif:
            photometric_tag = exif.get(262)  # TIFF PhotometricInterpretation
            if photometric_tag == 0:
                return "MONOCHROME1"
            if photometric_tag == 1:
                return "MONOCHROME2"
    except Exception:
        pass
    return None


def _scale_high_bit_depth_to_uint8(image: Image.Image) -> tuple[np.ndarray, int]:
    """Deterministically scale high-bit-depth or float grayscale images without noise-amplifying min-max."""
    mode = image.mode
    arr = np.asarray(image, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ImagePreprocessingError("Input image contains NaN or Inf pixel values.")

    if mode == "F":
        min_v = float(arr.min())
        max_v = float(arr.max())
        if min_v >= 0.0 and max_v <= 1.0:
            scaled = arr * 255.0
        elif min_v >= 0.0 and max_v <= 255.0:
            scaled = arr
        elif min_v >= 0.0 and max_v <= 65535.0:
            denom = 4095.0 if max_v <= 4095.0 else 65535.0
            scaled = (arr / denom) * 255.0
        else:
            low, high = float(np.percentile(arr, 0.5)), float(np.percentile(arr, 99.5))
            if high > low:
                scaled = np.clip((arr - low) / (high - low), 0.0, 1.0) * 255.0
            else:
                scaled = np.zeros_like(arr, dtype=np.float32)
        return np.clip(np.rint(scaled), 0, 255).astype(np.uint8), 32

    arr = np.maximum(arr, 0.0)
    max_val = float(arr.max()) if arr.size > 0 else 0.0
    if max_val <= 255.0 and mode == "I":
        denom = 255.0
        bit_depth = 8
    elif max_val <= 4095.0:
        denom = 4095.0
        bit_depth = 16 if "16" in mode else 12
    elif max_val <= 65535.0:
        denom = 65535.0
        bit_depth = 16
    else:
        denom = max_val
        bit_depth = 32

    scaled = (arr / denom) * 255.0
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8), bit_depth


def inspect_and_prepare_image(image_input: ImageInput) -> PreparedImageInfo:
    """Validate mode/bit-depth, handle MONOCHROME1 metadata safely, emit quality warnings, and return RGB image."""
    if isinstance(image_input, Image.Image):
        image = image_input
    elif isinstance(image_input, (bytes, bytearray)):
        try:
            image = Image.open(_BytesIO(bytes(image_input)))
            image.load()
        except Exception as exc:
            raise ImagePreprocessingError(f"Unable to decode image bytes: {exc}") from exc
    elif isinstance(image_input, (_Path, str)):
        try:
            image = Image.open(image_input)
            image.load()
        except Exception as exc:
            raise ImagePreprocessingError(f"Unable to open image path: {exc}") from exc
    else:
        raise ImagePreprocessingError(f"Unsupported image input type: {type(image_input).__name__}")

    width, height = image.size
    if width <= 0 or height <= 0:
        raise ImagePreprocessingError(f"Invalid image dimensions: {image.size}")

    original_mode = image.mode
    if original_mode not in SUPPORTED_IMAGE_MODES:
        raise ImagePreprocessingError(
            f"Unsupported image mode '{original_mode}'. Supported modes include L, RGB, RGBA, I;16, I, and F."
        )

    warnings: list[str] = []
    explicit_polarity = _detect_explicit_polarity(image)
    preserved_info = dict(getattr(image, "info", {}) or {})

    # Convert safely based on original mode & bit depth before any RGB expansion.
    if original_mode.startswith(("I", "F")):
        uint8_gray, bit_depth = _scale_high_bit_depth_to_uint8(image)
        if explicit_polarity == "MONOCHROME1":
            uint8_gray = 255 - uint8_gray
        rgb_image = Image.fromarray(uint8_gray, mode="L").convert("RGB")
        gray_for_checks = uint8_gray.astype(np.float32)
    elif original_mode in ("RGBA", "LA", "PA"):
        bit_depth = 8
        rgba = image.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        rgb_image = Image.alpha_composite(bg, rgba).convert("RGB")
        if explicit_polarity == "MONOCHROME1":
            inv = 255 - np.asarray(rgb_image, dtype=np.uint8)
            rgb_image = Image.fromarray(inv, mode="RGB")
        gray_for_checks = np.asarray(rgb_image.convert("L"), dtype=np.float32)
    else:
        bit_depth = 1 if original_mode == "1" else 8
        if original_mode == "P":
            if "transparency" in preserved_info:
                rgba = image.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
                rgb_image = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb_image = image.convert("RGB")
        elif original_mode == "1":
            rgb_image = image.convert("L").convert("RGB")
        elif original_mode != "RGB":
            rgb_image = image.convert("RGB")
        else:
            rgb_image = image.copy()

        if explicit_polarity == "MONOCHROME1":
            inv = 255 - np.asarray(rgb_image, dtype=np.uint8)
            rgb_image = Image.fromarray(inv, mode="RGB")
        gray_for_checks = np.asarray(rgb_image.convert("L"), dtype=np.float32)

    # Quality & non-destructive polarity safeguards
    if min(width, height) < 128:
        warnings.append(
            f"Low input resolution ({width}x{height} px); resizing to 224x224 may obscure subtle thoracic details."
        )

    aspect_ratio = max(width / height, height / width)
    if aspect_ratio > 2.0:
        warnings.append(
            f"Unusual aspect ratio ({width}x{height}, {aspect_ratio:.2f}:1); direct resize to 224x224 may alter proportions."
        )

    std_val = float(gray_for_checks.std())
    p1, p5, p95, p99 = (
        float(np.percentile(gray_for_checks, q)) for q in (1, 5, 95, 99)
    )
    if std_val < 2.5 or (p99 - p1) < 5.0:
        warnings.append(
            "Image appears blank or nearly uniform (minimal intensity variation); automated scores may not be meaningful."
        )
    elif std_val < 15.0 or (p95 - p5) < 35.0:
        warnings.append(
            "Very low image contrast detected; radiographic features may have limited visibility."
        )

    if std_val >= 2.5:
        clipped_frac = float(np.mean((gray_for_checks <= 2.0) | (gray_for_checks >= 253.0)))
        if clipped_frac > 0.90:
            warnings.append(
                "Extreme exposure clipping detected across more than 90% of the image."
            )

    if explicit_polarity == "MONOCHROME1":
        polarity_status = "monochrome1_inverted_via_metadata"
        warnings.append(
            "Explicit MONOCHROME1 metadata detected; pixel intensities were normalized to MONOCHROME2 polarity."
        )
    elif explicit_polarity == "MONOCHROME2":
        polarity_status = "monochrome2_confirmed"
    elif explicit_polarity == "ALREADY_NORMALIZED":
        polarity_status = "monochrome1_inverted_via_metadata"
    else:
        polarity_status = "standard_or_unknown"
        if height >= 32 and width >= 32 and std_val > 10.0:
            bh = max(2, int(round(height * 0.08)))
            bw = max(2, int(round(width * 0.08)))
            border_mask = np.zeros((height, width), dtype=bool)
            border_mask[:bh, :] = True
            border_mask[-bh:, :] = True
            border_mask[:, :bw] = True
            border_mask[:, -bw:] = True
            border_med = float(np.median(gray_for_checks[border_mask]))
            center_region = gray_for_checks[
                int(height * 0.25) : max(int(height * 0.75), int(height * 0.25) + 1),
                int(width * 0.25) : max(int(width * 0.75), int(width * 0.25) + 1),
            ]
            center_med = float(np.median(center_region))
            if border_med > 200.0 and (border_med - center_med) > 25.0:
                polarity_status = "suspected_inverted_no_metadata"
                warnings.append(
                    "Border intensity pattern suggests possible inverted polarity (bright background vs. darker center) "
                    "without explicit MONOCHROME1 metadata; original pixels were preserved."
                )

    preserved_info["polarity_normalized"] = "true"
    rgb_image.info = preserved_info

    return PreparedImageInfo(
        rgb_image=rgb_image,
        original_mode=original_mode,
        bit_depth=bit_depth,
        width=width,
        height=height,
        resize_strategy=RESIZE_STRATEGY_DIRECT,
        polarity_status=polarity_status,
        warnings=warnings,
    )
