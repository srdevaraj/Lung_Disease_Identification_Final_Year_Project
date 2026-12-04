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

    width, height = image.size
    if width <= 0 or height <= 0:
        raise ImagePreprocessingError(f"Invalid image dimensions: {image.size}")

    # Normalize high-bit-depth grayscale modes cleanly before RGB conversion.
    if image.mode.startswith(("I", "F")):
        arr = np.asarray(image, dtype=np.float32)
        min_val = float(arr.min())
        max_val = float(arr.max())
        if max_val > min_val:
            arr = (arr - min_val) / (max_val - min_val) * 255.0
        else:
            arr = np.zeros_like(arr, dtype=np.float32)
        image = Image.fromarray(arr.clip(0, 255).astype(np.uint8), mode="L")

    if image.mode != "RGB":
        image = image.convert("RGB")

    return image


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
    return tensor
