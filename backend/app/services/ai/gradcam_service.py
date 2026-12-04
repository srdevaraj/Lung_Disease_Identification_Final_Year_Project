"""Grad-CAM model attention explanation service for Cura chest X-ray models."""

from __future__ import annotations

import gc
import time
from io import BytesIO
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from app.core.config import Settings
from app.core.exceptions import GradCAMError
from app.schemas.prediction import GradCAMResult
from app.services.ai.model_loader import CuraModelBundle, get_cura_model_bundle
from app.utils.image_processing import ImageInput, load_rgb_image, preprocess_xray_image

TARGET_LAYER_NAMES: dict[str, str] = {
    "densenet121": "features.denseblock4",
    "densenet169": "features.denseblock4",
    "convnext_tiny": "features.7",
}

DEFAULT_COLORMAP = cv2.COLORMAP_JET
DEFAULT_COLORMAP_NAME = "COLORMAP_JET"
DEFAULT_IMAGE_WEIGHT = 0.5


class RawDiseaseLogitTarget:
    """Custom Grad-CAM target selecting a single multi-label raw disease logit.

    Does not apply softmax across classes because Cura is a multi-label classifier.
    """

    def __init__(self, class_index: int) -> None:
        if class_index < 0:
            raise GradCAMError(f"class_index must be non-negative, got {class_index}")
        self.class_index = class_index

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        if model_output.ndim == 2:
            return model_output[:, self.class_index]
        if model_output.ndim == 1:
            return model_output[self.class_index]
        raise GradCAMError(
            f"Unexpected model output rank for Grad-CAM target: {tuple(model_output.shape)}"
        )


def resolve_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    """Return the verified convolutional target layer for a Cura architecture."""
    if architecture in ("densenet121", "densenet169"):
        try:
            return model.features.denseblock4
        except AttributeError as exc:
            raise GradCAMError(
                f"Expected 'features.denseblock4' on '{architecture}': {exc}"
            ) from exc
    if architecture == "convnext_tiny":
        try:
            return model.features[7]
        except (AttributeError, IndexError, TypeError) as exc:
            raise GradCAMError(
                f"Expected 'features[7]' on '{architecture}': {exc}"
            ) from exc
    raise GradCAMError(f"Unsupported Cura architecture for Grad-CAM: '{architecture}'")


def normalize_cam(cam: np.ndarray) -> np.ndarray:
    """Normalize a 2D CAM array into float32 [0.0, 1.0]."""
    arr = np.asarray(cam, dtype=np.float32)
    arr = np.maximum(arr, 0.0)
    min_val = float(arr.min())
    max_val = float(arr.max())
    if max_val - min_val > 1e-8:
        arr = (arr - min_val) / (max_val - min_val)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _encode_rgb_png(rgb_array: np.ndarray) -> bytes:
    """Encode a uint8 RGB NumPy array into PNG bytes in memory."""
    buffer = BytesIO()
    Image.fromarray(rgb_array, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


class GradCAMService:
    """Generates individual-model or ensemble Grad-CAM attention maps on CPU."""

    def __init__(
        self,
        settings: Settings | None = None,
        bundle: CuraModelBundle | None = None,
        colormap: int = DEFAULT_COLORMAP,
        colormap_name: str = DEFAULT_COLORMAP_NAME,
        image_weight: float = DEFAULT_IMAGE_WEIGHT,
    ) -> None:
        self._settings = settings
        self._bundle = bundle
        self._colormap = colormap
        self._colormap_name = colormap_name
        self._image_weight = image_weight

    def get_bundle(self) -> CuraModelBundle:
        """Lazily resolve the loaded Cura model bundle."""
        if self._bundle is None:
            self._bundle = get_cura_model_bundle(settings=self._settings)
        return self._bundle

    def _validate_disease(self, disease_name: str, bundle: CuraModelBundle) -> int:
        """Validate disease name against the official 14-class list and return its index."""
        if not isinstance(disease_name, str) or not disease_name.strip():
            raise GradCAMError("Disease name must be a non-empty string.")
        try:
            return bundle.diseases.index(disease_name)
        except ValueError as exc:
            valid_list = ", ".join(bundle.diseases)
            raise GradCAMError(
                f"Unsupported disease name '{disease_name}'. Supported diseases: {valid_list}"
            ) from exc

    def _compute_single_model_cam(
        self,
        model: nn.Module,
        architecture: str,
        input_tensor: torch.Tensor,
        target: RawDiseaseLogitTarget,
    ) -> np.ndarray:
        """Compute normalized (H, W) Grad-CAM for one model and release temporary resources."""
        if torch.is_inference_mode_enabled():
            raise GradCAMError(
                "Grad-CAM cannot run inside torch.inference_mode(); gradients are required."
            )

        target_layer = resolve_target_layer(model, architecture)
        was_training = model.training
        prev_param_requires_grad = {
            name: param.requires_grad for name, param in model.named_parameters()
        }

        cam_extractor: Optional[GradCAM] = None
        try:
            model.eval()
            for param in model.parameters():
                if not param.requires_grad:
                    param.requires_grad_(True)

            model_input = input_tensor.detach().to(device="cpu", dtype=torch.float32)

            with torch.enable_grad():
                cam_extractor = GradCAM(model=model, target_layers=[target_layer])
                raw_cams = cam_extractor(
                    input_tensor=model_input,
                    targets=[target],
                )
            if raw_cams is None or len(raw_cams) == 0:
                raise GradCAMError(f"Grad-CAM returned empty output for '{architecture}'.")
            return normalize_cam(raw_cams[0])
        except GradCAMError:
            raise
        except Exception as exc:
            raise GradCAMError(
                f"Failed to compute Grad-CAM for architecture '{architecture}': {exc}"
            ) from exc
        finally:
            if cam_extractor is not None:
                try:
                    cam_extractor.activations_and_grads.release()
                except Exception:
                    pass
                del cam_extractor
            model.zero_grad(set_to_none=True)
            for name, param in model.named_parameters():
                if name in prev_param_requires_grad:
                    param.requires_grad_(prev_param_requires_grad[name])
            model.train(was_training)
            gc.collect()

    def generate_heatmap(
        self,
        image: ImageInput,
        disease_name: str,
        architecture: str | None = None,
        combine_ensemble: bool = True,
        return_arrays: bool = True,
        return_png_bytes: bool = True,
    ) -> GradCAMResult:
        """Generate Grad-CAM explanation maps for a single model or ensemble average.

        Args:
            image: Input chest X-ray (PIL image, bytes, or file path).
            disease_name: Exact disease label from `config.json`.
            architecture: Optional single model key (`densenet121`, `densenet169`,
                or `convnext_tiny`). When omitted and `combine_ensemble=True`, runs all
                three models and averages their normalized CAMs.
            combine_ensemble: When `architecture` is None, average CAMs across the
                ensemble (`simple_average`). Ignored when `architecture` is provided.
            return_arrays: Include NumPy array outputs in `GradCAMResult`.
            return_png_bytes: Include in-memory PNG bytes for heatmap and overlay.
        """
        bundle = self.get_bundle()
        disease_index = self._validate_disease(disease_name, bundle)

        if architecture is not None:
            if architecture not in bundle.models:
                supported = ", ".join(bundle.architectures)
                raise GradCAMError(
                    f"Unsupported model architecture '{architecture}'. Supported: {supported}"
                )
            selected_arches = [architecture]
            granularity = "individual_model"
            model_name = architecture
        else:
            if not combine_ensemble:
                raise GradCAMError(
                    "Specify 'architecture' for an individual-model heatmap or set combine_ensemble=True."
                )
            selected_arches = list(bundle.architectures)
            granularity = "ensemble"
            model_name = bundle.model_name

        # Load original RGB image (preserving dimensions) and preprocess to (1, 3, 224, 224).
        rgb_pil = load_rgb_image(image)
        orig_rgb = np.asarray(rgb_pil, dtype=np.uint8)
        orig_h, orig_w = orig_rgb.shape[:2]

        input_tensor = preprocess_xray_image(
            image_input=rgb_pil,
            target_size=bundle.input_size,
            mean=bundle.normalization_mean,
            std=bundle.normalization_std,
        )

        target = RawDiseaseLogitTarget(disease_index)
        start_time = time.perf_counter()

        cam_maps: list[np.ndarray] = []
        for arch in selected_arches:
            cam_map = self._compute_single_model_cam(
                model=bundle.models[arch],
                architecture=arch,
                input_tensor=input_tensor,
                target=target,
            )
            cam_maps.append(cam_map)

        if len(cam_maps) == 1:
            combined_cam_model_size = cam_maps[0]
        else:
            combined_cam_model_size = normalize_cam(np.mean(np.stack(cam_maps, axis=0), axis=0))

        # Resize grayscale CAM back to original image dimensions (width, height for cv2).
        if (combined_cam_model_size.shape[0], combined_cam_model_size.shape[1]) != (orig_h, orig_w):
            grayscale_cam = cv2.resize(
                combined_cam_model_size,
                (orig_w, orig_h),
                interpolation=cv2.INTER_LINEAR,
            )
            grayscale_cam = normalize_cam(grayscale_cam)
        else:
            grayscale_cam = combined_cam_model_size

        # Render consistent colored heatmap (RGB uint8) and overlay over original RGB X-ray.
        cam_uint8 = np.uint8(np.round(grayscale_cam * 255.0))
        heatmap_bgr = cv2.applyColorMap(cam_uint8, self._colormap)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        orig_rgb_float = (orig_rgb.astype(np.float32) / 255.0).clip(0.0, 1.0)
        overlay_rgb = show_cam_on_image(
            orig_rgb_float,
            grayscale_cam,
            use_rgb=True,
            colormap=self._colormap,
            image_weight=self._image_weight,
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        heatmap_png = _encode_rgb_png(heatmap_rgb) if return_png_bytes else None
        overlay_png = _encode_rgb_png(overlay_rgb) if return_png_bytes else None

        target_layers = {
            arch: TARGET_LAYER_NAMES[arch] for arch in selected_arches
        }

        return GradCAMResult(
            disease_name=disease_name,
            disease_index=disease_index,
            granularity=granularity,
            model_name=model_name,
            architectures_used=selected_arches,
            target_layers=target_layers,
            colormap=self._colormap_name,
            original_size=(orig_h, orig_w),
            device=bundle.device,
            processing_time_ms=round(elapsed_ms, 2),
            original_image=orig_rgb if return_arrays else None,
            grayscale_cam=grayscale_cam if return_arrays else None,
            heatmap_image=heatmap_rgb if return_arrays else None,
            overlay_image=overlay_rgb if return_arrays else None,
            heatmap_png_bytes=heatmap_png,
            overlay_png_bytes=overlay_png,
        )
