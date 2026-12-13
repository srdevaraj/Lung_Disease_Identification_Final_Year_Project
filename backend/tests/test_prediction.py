"""Unit and pipeline tests for Cura model loading, preprocessing, and CPU classification.

These tests use synthetic images and deterministic tensor inputs solely to validate the
software pipeline (loading, preprocessing, ensemble averaging, and response formatting).
They do NOT evaluate clinical or medical diagnostic accuracy.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import save_file

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings, get_settings  # noqa: E402
from app.core.exceptions import ImagePreprocessingError, ModelLoadError  # noqa: E402
from app.schemas.prediction import CuraClassificationResult  # noqa: E402
from app.services.ai.cura_classifier import CuraClassifier  # noqa: E402
from app.services.ai.model_loader import (  # noqa: E402
    CuraModelBundle,
    CuraModelLoader,
    get_cura_model_bundle,
)
from app.services.prediction_service import PredictionService  # noqa: E402
from app.utils.image_processing import preprocess_xray_image  # noqa: E402

EXPECTED_DISEASES = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pleural_Thickening",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Hernia",
]

EXPECTED_THRESHOLDS = {
    "Atelectasis": 0.55,
    "Cardiomegaly": 0.55,
    "Effusion": 0.55,
    "Infiltration": 0.55,
    "Mass": 0.55,
    "Nodule": 0.5,
    "Pneumonia": 0.45,
    "Pleural_Thickening": 0.45,
    "Pneumothorax": 0.5,
    "Consolidation": 0.45,
    "Edema": 0.5,
    "Emphysema": 0.45,
    "Fibrosis": 0.45,
    "Hernia": 0.6,
}


class _ConstantLogitModel(nn.Module):
    """Deterministic stub model emitting fixed logits for testing ensemble math."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.register_buffer("logits", torch.tensor([logits], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits.expand(x.shape[0], -1)


class TestCuraPipeline(unittest.TestCase):
    """Pipeline tests against real local Cura checkpoints and synthetic test images."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = get_settings()
        cls.bundle = get_cura_model_bundle(cls.settings)
        cls.classifier = CuraClassifier(settings=cls.settings, bundle=cls.bundle)

    def test_all_three_checkpoints_load_strictly_on_cpu_eval(self) -> None:
        self.assertEqual(self.bundle.device, "cpu")
        self.assertFalse(torch.cuda.is_available())
        self.assertEqual(
            list(self.bundle.architectures),
            ["densenet121", "densenet169", "convnext_tiny"],
        )
        self.assertEqual(set(self.bundle.models.keys()), {"densenet121", "densenet169", "convnext_tiny"})

        for arch, model in self.bundle.models.items():
            self.assertFalse(model.training, f"{arch} must be in eval mode")
            for param_name, param in model.named_parameters():
                self.assertEqual(
                    param.device.type,
                    "cpu",
                    f"{arch}.{param_name} must remain on CPU",
                )

        # Singleton loader returns the exact same cached bundle/models without duplicating memory.
        second_bundle = get_cura_model_bundle(self.settings)
        self.assertIs(self.bundle, second_bundle)
        for arch in self.bundle.architectures:
            self.assertIs(self.bundle.models[arch], second_bundle.models[arch])

    def test_strict_checkpoint_loading_rejects_missing_and_mismatched_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            config_path = tmp_dir / "config.json"
            thresholds_path = tmp_dir / "ensemble_thresholds.json"
            config_path.write_text(
                self.settings.cura_config_path.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            thresholds_path.write_text(
                self.settings.cura_thresholds_path.read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            # Missing checkpoint file
            bad_settings = Settings(
                device="cpu",
                cura_model_dir=tmp_dir,
                cura_config_path=config_path,
                cura_thresholds_path=thresholds_path,
            )
            with self.assertRaises(ModelLoadError):
                CuraModelLoader.load(bad_settings)

            # Corrupted/incomplete state_dict triggers strict=True failure
            save_file({"wrong.key": torch.zeros((2, 2))}, str(tmp_dir / "densenet121_best.safetensors"))
            save_file({"wrong.key": torch.zeros((2, 2))}, str(tmp_dir / "densenet169_best.safetensors"))
            save_file({"wrong.key": torch.zeros((2, 2))}, str(tmp_dir / "convnext_tiny_best.safetensors"))
            with self.assertRaises(ModelLoadError) as ctx:
                CuraModelLoader.load(bad_settings)
            self.assertIn("Strict state_dict loading failed", str(ctx.exception))

    def test_individual_model_output_shape_1x14(self) -> None:
        synthetic_rgb = Image.new("RGB", (300, 300), color=(120, 120, 120))
        tensor = self.classifier.preprocess(synthetic_rgb)
        self.assertEqual(tuple(tensor.shape), (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(tensor.device.type, "cpu")

        with torch.inference_mode():
            for arch, model in self.bundle.models.items():
                logits = model(tensor)
                self.assertEqual(tuple(logits.shape), (1, 14), f"{arch} output shape mismatch")
                self.assertEqual(logits.device.type, "cpu")

    def test_rgb_preprocessing_and_exact_normalization(self) -> None:
        # Constant RGB image with pixel value 128 across all channels.
        synthetic_rgb = Image.new("RGB", (512, 512), color=(128, 128, 128))
        tensor = preprocess_xray_image(synthetic_rgb)
        self.assertEqual(tuple(tensor.shape), (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(tensor.device.type, "cpu")

        expected_val = ((128.0 / 255.0) - 0.4967) / 0.2478
        self.assertTrue(
            torch.allclose(tensor, torch.full_like(tensor, expected_val), atol=1e-5),
            "Normalized tensor values did not match config.json mean/std formula",
        )

    def test_grayscale_and_rgba_conversion(self) -> None:
        gray_img = Image.new("L", (400, 320), color=96)
        gray_tensor = self.classifier.preprocess(gray_img)
        self.assertEqual(tuple(gray_tensor.shape), (1, 3, 224, 224))
        self.assertEqual(gray_tensor.dtype, torch.float32)
        # Identical values across R, G, B channels after grayscale-to-RGB conversion.
        self.assertTrue(torch.allclose(gray_tensor[:, 0], gray_tensor[:, 1], atol=1e-6))
        self.assertTrue(torch.allclose(gray_tensor[:, 1], gray_tensor[:, 2], atol=1e-6))

        rgba_img = Image.new("RGBA", (256, 256), color=(64, 64, 64, 255))
        rgba_tensor = self.classifier.preprocess(rgba_img)
        self.assertEqual(tuple(rgba_tensor.shape), (1, 3, 224, 224))

        with self.assertRaises(ImagePreprocessingError):
            preprocess_xray_image(b"not-an-image")

    def test_diseases_and_thresholds_match_official_config(self) -> None:
        self.assertEqual(list(self.bundle.diseases), EXPECTED_DISEASES)
        self.assertEqual(len(self.bundle.diseases), 14)
        self.assertEqual(self.bundle.thresholds, EXPECTED_THRESHOLDS)

    def test_ensemble_probability_averaging_and_no_finding_message(self) -> None:
        # Build deterministic stub bundle to verify exact simple_average sigmoid math and thresholds.
        logits_a = [-2.0] * 14
        logits_b = [-2.0] * 14
        logits_c = [-2.0] * 14
        # Make index 0 (Atelectasis, threshold 0.55) cross threshold via sigmoid averaging:
        # sigmoid(2.0)=0.880797, sigmoid(0.0)=0.5, sigmoid(-1.0)=0.268941 -> mean=0.54991 (below 0.55)
        # Let's use [2.0, 1.0, 0.0] -> mean(0.880797, 0.731059, 0.500000) = 0.703952 >= 0.55
        logits_a[0], logits_b[0], logits_c[0] = 2.0, 1.0, 0.0

        stub_bundle = CuraModelBundle(
            model_name=self.bundle.model_name,
            ensemble_type="simple_average",
            architectures=("densenet121", "densenet169", "convnext_tiny"),
            models={
                "densenet121": _ConstantLogitModel(logits_a),
                "densenet169": _ConstantLogitModel(logits_b),
                "convnext_tiny": _ConstantLogitModel(logits_c),
            },
            diseases=tuple(EXPECTED_DISEASES),
            thresholds=dict(EXPECTED_THRESHOLDS),
            input_size=(224, 224),
            normalization_mean=(0.4967, 0.4967, 0.4967),
            normalization_std=(0.2478, 0.2478, 0.2478),
            dropout_p=0.2,
            device="cpu",
        )
        stub_classifier = CuraClassifier(bundle=stub_bundle)
        synthetic_img = Image.new("RGB", (224, 224), color=(100, 100, 100))

        result = stub_classifier.predict(synthetic_img)
        expected_prob_0 = float(
            (torch.sigmoid(torch.tensor(2.0))
             + torch.sigmoid(torch.tensor(1.0))
             + torch.sigmoid(torch.tensor(0.0)))
            / 3.0
        )
        self.assertAlmostEqual(result.predictions[0].probability, expected_prob_0, places=5)
        self.assertTrue(result.predictions[0].predicted)
        self.assertEqual(result.positive_findings, ["Atelectasis"])
        self.assertTrue(result.any_threshold_crossed)

        # Now test when all probabilities are below threshold.
        low_bundle = CuraModelBundle(
            model_name=self.bundle.model_name,
            ensemble_type="simple_average",
            architectures=("densenet121", "densenet169", "convnext_tiny"),
            models={
                "densenet121": _ConstantLogitModel([-3.0] * 14),
                "densenet169": _ConstantLogitModel([-3.0] * 14),
                "convnext_tiny": _ConstantLogitModel([-3.0] * 14),
            },
            diseases=tuple(EXPECTED_DISEASES),
            thresholds=dict(EXPECTED_THRESHOLDS),
            input_size=(224, 224),
            normalization_mean=(0.4967, 0.4967, 0.4967),
            normalization_std=(0.2478, 0.2478, 0.2478),
            dropout_p=0.2,
            device="cpu",
        )
        low_result = CuraClassifier(bundle=low_bundle).predict(synthetic_img)
        self.assertFalse(low_result.any_threshold_crossed)
        self.assertEqual(low_result.positive_findings, [])
        self.assertIn("No finding crossed the configured thresholds", low_result.summary_message)
        self.assertNotIn("normal", low_result.summary_message.lower())

    def test_real_ensemble_end_to_end_structured_response_and_service(self) -> None:
        # Synthetic gradient grayscale image (simulates pipeline input; not clinical data).
        gradient = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (256, 1))
        synthetic_xray = Image.fromarray(gradient, mode="L")

        service = PredictionService(classifier=self.classifier)
        result, per_model_probs = self.classifier.predict_with_details(synthetic_xray)

        self.assertIsInstance(result, CuraClassificationResult)
        self.assertEqual(result.device, "cpu")
        self.assertEqual(result.diseases, EXPECTED_DISEASES)
        self.assertEqual(len(result.predictions), 14)
        self.assertGreater(result.inference_time_ms, 0.0)
        self.assertIn("not confirmed medical diagnoses", result.disclaimer.lower())

        # Verify ensemble probabilities match manual simple_average of the 3 model probabilities.
        manual_avg = (
            per_model_probs["densenet121"]
            + per_model_probs["densenet169"]
            + per_model_probs["convnext_tiny"]
        ) / 3.0
        self.assertIsNotNone(result.individual_model_scores)
        assert result.individual_model_scores is not None
        self.assertEqual(
            list(result.individual_model_scores.keys()),
            ["densenet121", "densenet169", "convnext_tiny"],
        )
        for arch in ("densenet121", "densenet169", "convnext_tiny"):
            self.assertEqual(list(result.individual_model_scores[arch].keys()), EXPECTED_DISEASES)

        for idx, pred in enumerate(result.predictions):
            self.assertEqual(pred.disease_name, EXPECTED_DISEASES[idx])
            self.assertEqual(pred.threshold, EXPECTED_THRESHOLDS[pred.disease_name])
            self.assertAlmostEqual(pred.probability, float(manual_avg[0, idx]), places=5)
            self.assertEqual(pred.predicted, pred.probability >= pred.threshold)
            self.assertIsNotNone(pred.model_scores)
            assert pred.model_scores is not None
            self.assertEqual(
                set(pred.model_scores.keys()),
                {"densenet121", "densenet169", "convnext_tiny"},
            )
            for arch in ("densenet121", "densenet169", "convnext_tiny"):
                expected_arch_score = round(float(per_model_probs[arch][0, idx]), 6)
                self.assertAlmostEqual(pred.model_scores[arch], expected_arch_score, places=6)
                self.assertAlmostEqual(
                    result.individual_model_scores[arch][pred.disease_name],
                    expected_arch_score,
                    places=6,
                )
            mean_of_three = sum(pred.model_scores.values()) / 3.0
            self.assertAlmostEqual(pred.probability, mean_of_three, places=5)

        # Verify PredictionService wrapper returns the same structured schema including model_scores.
        service_result = service.classify_xray(synthetic_xray)
        self.assertEqual(service_result.diseases, EXPECTED_DISEASES)
        self.assertEqual(len(service_result.predictions), 14)
        self.assertEqual(service_result.device, "cpu")
        self.assertEqual(service_result.individual_model_scores, result.individual_model_scores)

    def test_16bit_png_and_high_bit_depth_scaling_preserve_intensity(self) -> None:
        from io import BytesIO
        from app.utils.image_processing import inspect_and_prepare_image, load_rgb_image

        # 16-bit gradient ramp across [0, 16384, 32768, 49152, 65535]
        row = np.repeat(np.array([0, 16384, 32768, 49152, 65535], dtype=np.uint16), 32)
        arr16 = np.tile(row, (160, 1))
        img16 = Image.fromarray(arr16)
        buf = BytesIO()
        img16.save(buf, format="PNG")
        prepared = inspect_and_prepare_image(buf.getvalue())

        self.assertEqual(prepared.original_mode, "I;16")
        self.assertEqual(prepared.bit_depth, 16)
        rgb_arr = np.asarray(prepared.rgb_image, dtype=np.uint8)
        sampled = rgb_arr[80, [16, 48, 80, 112, 144], 0].tolist()
        self.assertEqual(sampled[0], 0)
        self.assertLess(sampled[1], sampled[2])
        self.assertLess(sampled[2], sampled[3])
        self.assertEqual(sampled[4], 255)

        # Deterministic scaling must NOT amplify narrow [10000, 10020] noise to [0, 255]
        low_noise = np.full((128, 128), 10000, dtype=np.uint16)
        low_noise[:, 64:] = 10020
        noise_info = inspect_and_prepare_image(Image.fromarray(low_noise))
        noise_arr = np.asarray(noise_info.rgb_image, dtype=np.uint8)
        self.assertLess(int(noise_arr.max()) - int(noise_arr.min()), 5)
        self.assertTrue(any("blank" in w.lower() or "contrast" in w.lower() for w in noise_info.warnings))
        self.assertEqual(np.asarray(load_rgb_image(noise_info.rgb_image)).dtype, np.uint8)

    def test_monochrome1_monochrome2_polarity_and_no_double_inversion(self) -> None:
        from io import BytesIO
        from PIL import PngImagePlugin
        from app.utils.image_processing import inspect_and_prepare_image, load_rgb_image

        arr = np.tile(np.linspace(20, 220, 160, dtype=np.uint8), (160, 1))
        img = Image.fromarray(arr, mode="L")
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text("PhotometricInterpretation", "MONOCHROME1")
        buf = BytesIO()
        img.save(buf, format="PNG", pnginfo=pnginfo)

        prep_m1 = inspect_and_prepare_image(buf.getvalue())
        self.assertEqual(prep_m1.polarity_status, "monochrome1_inverted_via_metadata")
        out_arr = np.asarray(prep_m1.rgb_image, dtype=np.uint8)
        self.assertGreater(int(out_arr[80, 0, 0]), 200)
        self.assertLess(int(out_arr[80, -1, 0]), 50)

        # Calling load_rgb_image again must NOT double-invert
        second_pass = np.asarray(load_rgb_image(prep_m1.rgb_image), dtype=np.uint8)
        self.assertTrue(np.array_equal(out_arr, second_pass))

        # Suspected inverted image WITHOUT metadata: warn cleanly but preserve original pixels
        inv_like = np.full((160, 160), 240, dtype=np.uint8)
        inv_like[40:120, 40:120] = 60
        prep_suspect = inspect_and_prepare_image(Image.fromarray(inv_like, mode="L"))
        self.assertEqual(prep_suspect.polarity_status, "suspected_inverted_no_metadata")
        self.assertTrue(any("inverted polarity" in w.lower() for w in prep_suspect.warnings))
        self.assertGreater(int(np.asarray(prep_suspect.rgb_image)[0, 0, 0]), 220)

    def test_unsupported_mode_and_non_square_quality_warnings(self) -> None:
        from app.utils.image_processing import inspect_and_prepare_image

        tall = Image.fromarray(
            np.tile(np.linspace(10, 240, 120, dtype=np.uint8), (360, 1)),
            mode="L",
        )
        tall_info = inspect_and_prepare_image(tall)
        self.assertTrue(any("aspect ratio" in w.lower() for w in tall_info.warnings))
        tensor = preprocess_xray_image(tall_info.rgb_image)
        self.assertEqual(tuple(tensor.shape), (1, 3, 224, 224))
        self.assertTrue(torch.isfinite(tensor).all())

        with self.assertRaises(ImagePreprocessingError):
            preprocess_xray_image(Image.new("CMYK", (128, 128), color=(0, 0, 0, 0)))

    def test_borderline_state_and_validated_screening_profile_preserve_official_baseline(self) -> None:
        import json

        official_disk = json.loads(self.settings.cura_thresholds_path.read_text(encoding="utf-8"))
        self.assertEqual(official_disk, EXPECTED_THRESHOLDS)

        # Create logits yielding Effusion (idx 2, thresh 0.55) prob ~ 0.50 (borderline: within 0.10 below 0.55)
        borderline_logits = [-4.0] * 14
        borderline_logits[2] = 0.0  # sigmoid(0) = 0.50 -> diff = -0.05 (near threshold)
        b_bundle = CuraModelBundle(
            model_name=self.bundle.model_name,
            ensemble_type="simple_average",
            architectures=("densenet121", "densenet169", "convnext_tiny"),
            models={
                "densenet121": _ConstantLogitModel(borderline_logits),
                "densenet169": _ConstantLogitModel(borderline_logits),
                "convnext_tiny": _ConstantLogitModel(borderline_logits),
            },
            diseases=tuple(EXPECTED_DISEASES),
            thresholds=dict(EXPECTED_THRESHOLDS),
            input_size=(224, 224),
            normalization_mean=(0.4967, 0.4967, 0.4967),
            normalization_std=(0.2478, 0.2478, 0.2478),
            dropout_p=0.2,
            device="cpu",
        )
        clf = CuraClassifier(settings=self.settings, bundle=b_bundle)
        synthetic_img = Image.new("RGB", (224, 224), color=(110, 110, 110))

        base_res = clf.predict(synthetic_img, operating_profile="official_baseline")
        self.assertEqual(base_res.classification_status, "BORDERLINE")
        self.assertEqual(base_res.borderline_findings, ["Effusion"])
        self.assertFalse(base_res.any_threshold_crossed)
        self.assertEqual(base_res.operating_profile, "official_baseline")
        self.assertTrue(base_res.predictions[2].near_threshold)
        self.assertAlmostEqual(base_res.predictions[2].distance_from_threshold, -0.05, places=4)
        self.assertEqual(base_res.top_ranked_findings[0]["disease_name"], "Effusion")
        self.assertNotIn("normal", base_res.summary_message.lower())

        # Validated screening profile has Cardiomegaly threshold 0.34 & Effusion 0.51
        scr_res = clf.predict(synthetic_img, operating_profile="validated_screening_v1")
        self.assertEqual(scr_res.operating_profile, "validated_screening_v1")
        self.assertAlmostEqual(scr_res.predictions[2].threshold, 0.51, places=4)
        self.assertAlmostEqual(scr_res.predictions[2].probability, 0.50, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
