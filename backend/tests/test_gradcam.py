"""Unit and pipeline tests for Cura Grad-CAM attention explanations on CPU.

Uses synthetic chest-X-ray-like images solely to validate pipeline behavior,
target layers, multi-label raw logit selection, dimensions, normalization,
overlay generation, CPU execution, and resource cleanup. These tests do NOT
evaluate clinical localization accuracy.
"""

from __future__ import annotations

import sys
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402
from app.core.exceptions import GradCAMError, ImagePreprocessingError  # noqa: E402
from app.services.ai.cura_classifier import CuraClassifier  # noqa: E402
from app.services.ai.gradcam_service import (  # noqa: E402
    TARGET_LAYER_NAMES,
    GradCAMService,
    RawDiseaseLogitTarget,
    normalize_cam,
    resolve_target_layer,
)
from app.services.ai.model_loader import get_cura_model_bundle  # noqa: E402
from app.services.localization_service import LocalizationService  # noqa: E402


def _make_synthetic_xray_rgb(width: int = 320, height: int = 260) -> Image.Image:
    """Create a deterministic synthetic RGB X-ray-like image (rib/lung intensity pattern)."""
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    # Simulate darker lung fields inside a brighter thoracic frame.
    left_lung = np.exp(-(((x + 0.35) / 0.28) ** 2 + (y / 0.55) ** 2))
    right_lung = np.exp(-(((x - 0.35) / 0.28) ** 2 + (y / 0.55) ** 2))
    spine = np.exp(-((x / 0.10) ** 2))
    base = 170.0 - 95.0 * (left_lung + right_lung) + 45.0 * spine
    gray = np.clip(base, 0, 255).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


class TestCuraGradCAM(unittest.TestCase):
    """Pipeline tests for Cura Grad-CAM service."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = get_settings()
        cls.bundle = get_cura_model_bundle(cls.settings)
        cls.gradcam_service = GradCAMService(settings=cls.settings, bundle=cls.bundle)
        cls.localization_service = LocalizationService(gradcam_service=cls.gradcam_service)
        cls.synthetic_rgb = _make_synthetic_xray_rgb(width=320, height=260)

    def test_target_layers_for_all_three_models(self) -> None:
        self.assertIs(
            resolve_target_layer(self.bundle.models["densenet121"], "densenet121"),
            self.bundle.models["densenet121"].features.denseblock4,
        )
        self.assertIs(
            resolve_target_layer(self.bundle.models["densenet169"], "densenet169"),
            self.bundle.models["densenet169"].features.denseblock4,
        )
        self.assertIs(
            resolve_target_layer(self.bundle.models["convnext_tiny"], "convnext_tiny"),
            self.bundle.models["convnext_tiny"].features[7],
        )
        with self.assertRaises(GradCAMError):
            resolve_target_layer(self.bundle.models["densenet121"], "unknown_arch")

    def test_custom_raw_disease_logit_target_no_softmax(self) -> None:
        logits_2d = torch.tensor([[1.2, -0.5, 3.4, 0.1]], dtype=torch.float32)
        target_2 = RawDiseaseLogitTarget(2)
        selected = target_2(logits_2d)
        # Must select raw logit 3.4 directly (not softmax probability).
        self.assertAlmostEqual(float(selected.item()), 3.4, places=6)

        logits_1d = torch.tensor([1.2, -0.5, 3.4, 0.1], dtype=torch.float32)
        self.assertAlmostEqual(float(target_2(logits_1d).item()), 3.4, places=6)

        with self.assertRaises(GradCAMError):
            RawDiseaseLogitTarget(-1)

    def test_individual_model_heatmaps_and_cleanup(self) -> None:
        for arch in ("densenet121", "densenet169", "convnext_tiny"):
            result = self.gradcam_service.generate_heatmap(
                image=self.synthetic_rgb,
                disease_name="Effusion",
                architecture=arch,
            )
            self.assertEqual(result.granularity, "individual_model")
            self.assertEqual(result.model_name, arch)
            self.assertEqual(result.architectures_used, [arch])
            self.assertEqual(result.target_layers, {arch: TARGET_LAYER_NAMES[arch]})
            self.assertEqual(result.device, "cpu")
            self.assertEqual(result.original_size, (260, 320))
            self.assertEqual(result.grayscale_cam.shape, (260, 320))
            self.assertEqual(result.heatmap_image.shape, (260, 320, 3))
            self.assertEqual(result.overlay_image.shape, (260, 320, 3))
            self.assertGreaterEqual(float(result.grayscale_cam.min()), 0.0)
            self.assertLessEqual(float(result.grayscale_cam.max()), 1.0)
            self.assertGreater(float(result.grayscale_cam.max()), 0.0)

            # Verify hooks and gradients are released cleanly.
            model = self.bundle.models[arch]
            layer = resolve_target_layer(model, arch)
            self.assertFalse(model.training)
            self.assertEqual(len(layer._forward_hooks), 0)
            self.assertEqual(len(layer._backward_hooks), 0)
            self.assertEqual(len(getattr(layer, "_backward_pre_hooks", {})), 0)
            for param in model.parameters():
                self.assertIsNone(param.grad)

    def test_ensemble_heatmap_normalization_overlay_and_png_bytes(self) -> None:
        result = self.localization_service.explain_finding(
            image=self.synthetic_rgb,
            disease_name="Effusion",
        )
        self.assertEqual(result.disease_name, "Effusion")
        self.assertEqual(result.disease_index, 2)
        self.assertEqual(result.granularity, "ensemble")
        self.assertEqual(
            result.architectures_used,
            ["densenet121", "densenet169", "convnext_tiny"],
        )
        self.assertEqual(result.target_layers, TARGET_LAYER_NAMES)
        self.assertEqual(result.device, "cpu")
        self.assertFalse(torch.cuda.is_available())
        self.assertGreater(result.processing_time_ms, 0.0)
        self.assertIn("not exact disease segmentation", result.explanation_note.lower())

        # Dimensions preserved (H=260, W=320)
        self.assertEqual(result.original_image.shape, (260, 320, 3))
        self.assertEqual(result.original_image.dtype, np.uint8)
        self.assertEqual(result.grayscale_cam.shape, (260, 320))
        self.assertEqual(result.grayscale_cam.dtype, np.float32)
        self.assertGreaterEqual(float(result.grayscale_cam.min()), 0.0)
        self.assertLessEqual(float(result.grayscale_cam.max()), 1.0)

        self.assertEqual(result.heatmap_image.shape, (260, 320, 3))
        self.assertEqual(result.heatmap_image.dtype, np.uint8)
        self.assertEqual(result.overlay_image.shape, (260, 320, 3))
        self.assertEqual(result.overlay_image.dtype, np.uint8)

        # Valid in-memory PNG bytes
        self.assertIsNotNone(result.heatmap_png_bytes)
        self.assertIsNotNone(result.overlay_png_bytes)
        self.assertTrue(result.heatmap_png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(result.overlay_png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))

        decoded_overlay = Image.open(BytesIO(result.overlay_png_bytes))
        self.assertEqual(decoded_overlay.size, (320, 260))
        self.assertEqual(decoded_overlay.mode, "RGB")

        # Cleanup verified across all 3 models
        for arch, model in self.bundle.models.items():
            self.assertFalse(model.training)
            layer = resolve_target_layer(model, arch)
            self.assertEqual(len(layer._forward_hooks), 0)
            self.assertEqual(len(layer._backward_hooks), 0)
            self.assertEqual(len(getattr(layer, "_backward_pre_hooks", {})), 0)
            for param in model.parameters():
                self.assertIsNone(param.grad)
                self.assertEqual(param.device.type, "cpu")

    def test_normalize_cam_handles_range_and_constant_arrays(self) -> None:
        norm = normalize_cam(np.array([[-1.0, 2.0], [5.0, 8.0]], dtype=np.float32))
        self.assertEqual(norm.dtype, np.float32)
        self.assertAlmostEqual(float(norm.min()), 0.0, places=6)
        self.assertAlmostEqual(float(norm.max()), 1.0, places=6)

        flat = normalize_cam(np.zeros((4, 4), dtype=np.float32))
        self.assertTrue(np.all(flat == 0.0))

    def test_invalid_inputs_and_inference_mode_error(self) -> None:
        with self.assertRaises(GradCAMError):
            self.gradcam_service.generate_heatmap(
                image=self.synthetic_rgb,
                disease_name="NonExistentDisease",
            )

        with self.assertRaises(GradCAMError):
            self.gradcam_service.generate_heatmap(
                image=self.synthetic_rgb,
                disease_name="",
            )

        with self.assertRaises(GradCAMError):
            self.gradcam_service.generate_heatmap(
                image=self.synthetic_rgb,
                disease_name="Pneumonia",
                architecture="invalid_arch",
            )

        with self.assertRaises(ImagePreprocessingError):
            self.gradcam_service.generate_heatmap(
                image=b"corrupted-image-bytes",
                disease_name="Pneumonia",
            )

        with torch.inference_mode():
            with self.assertRaises(GradCAMError):
                self.gradcam_service.generate_heatmap(
                    image=self.synthetic_rgb,
                    disease_name="Pneumonia",
                    architecture="densenet121",
                )

    def test_classification_followed_by_gradcam_and_distinct_disease_targets(self) -> None:
        classifier = CuraClassifier(settings=self.settings, bundle=self.bundle)
        cls_result = classifier.predict(self.synthetic_rgb)
        self.assertEqual(len(cls_result.predictions), 14)

        cam_effusion = self.gradcam_service.generate_heatmap(
            image=self.synthetic_rgb,
            disease_name="Effusion",
            architecture="densenet121",
        )
        cam_cardiomegaly = self.gradcam_service.generate_heatmap(
            image=self.synthetic_rgb,
            disease_name="Cardiomegaly",
            architecture="densenet121",
        )
        self.assertFalse(
            np.allclose(cam_effusion.grayscale_cam, cam_cardiomegaly.grayscale_cam),
            "Different disease logits should produce distinct attention maps",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
