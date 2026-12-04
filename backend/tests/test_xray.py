"""API tests for `/api/v1/xray/analyze` upload validation, classification, and Grad-CAM."""

from __future__ import annotations

import base64
import json
import sys
import unittest
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.v1.endpoints.xray import get_xray_service  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.core.exceptions import (  # noqa: E402
    GradCAMError,
    ModelLoadError,
    PredictionError,
)
from app.main import create_app  # noqa: E402
from app.schemas.prediction import (  # noqa: E402
    CuraClassificationResult,
    DiseasePrediction,
    GradCAMResult,
)
from app.services.xray_service import XrayService  # noqa: E402

DISEASES = [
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

THRESHOLDS = {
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


def _make_image_bytes(fmt: str, mode: str = "RGB", size: tuple[int, int] = (256, 200)) -> bytes:
    """Create valid encoded PNG/JPEG/BMP bytes in memory."""
    img = Image.new(mode, size, color=140 if mode == "L" else (120, 140, 160))
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_valid_png_stub_bytes() -> bytes:
    """Create minimal valid PNG bytes for mocked Grad-CAM responses."""
    return _make_image_bytes("PNG", mode="RGB", size=(16, 16))


class _StubPredictionService:
    """Fast mock PredictionService for API endpoint tests."""

    def __init__(self, positive_disease: str | None = "Effusion", error: Exception | None = None):
        self.positive_disease = positive_disease
        self.error = error

    def classify_xray(self, image) -> CuraClassificationResult:
        if self.error is not None:
            raise self.error

        preds = []
        positive_findings = []
        for disease in DISEASES:
            thresh = THRESHOLDS[disease]
            if self.positive_disease == disease:
                prob = min(0.95, thresh + 0.25)
                crossed = True
                positive_findings.append(disease)
            else:
                prob = 0.15
                crossed = False
            preds.append(
                DiseasePrediction(
                    disease_name=disease,
                    probability=prob,
                    threshold=thresh,
                    predicted=crossed,
                    status="above_threshold" if crossed else "below_threshold",
                )
            )

        summary = (
            f"{len(positive_findings)} finding(s) crossed the configured thresholds: "
            f"{', '.join(positive_findings)}."
            if positive_findings
            else "No finding crossed the configured thresholds."
        )
        return CuraClassificationResult(
            model_name="Cura Chest X-ray Ensemble (DenseNet121 + DenseNet169 + ConvNeXt-Tiny)",
            ensemble_type="simple_average",
            architectures=["densenet121", "densenet169", "convnext_tiny"],
            device="cpu",
            inference_time_ms=12.5,
            diseases=list(DISEASES),
            predictions=preds,
            positive_findings=positive_findings,
            any_threshold_crossed=bool(positive_findings),
            summary_message=summary,
        )


class _StubLocalizationService:
    """Fast mock LocalizationService for API endpoint tests."""

    def __init__(self, error: Exception | None = None):
        self.error = error
        self.calls: list[dict] = []

    def explain_finding(
        self,
        image,
        disease_name: str,
        architecture: str | None = None,
        combine_ensemble: bool = True,
        return_arrays: bool = True,
        return_png_bytes: bool = True,
    ) -> GradCAMResult:
        self.calls.append(
            {
                "disease_name": disease_name,
                "architecture": architecture,
                "combine_ensemble": combine_ensemble,
            }
        )
        if self.error is not None:
            raise self.error
        if disease_name not in DISEASES:
            raise GradCAMError(f"Unsupported disease name '{disease_name}'.")

        arches = (
            [architecture]
            if architecture is not None
            else ["densenet121", "densenet169", "convnext_tiny"]
        )
        target_layers = {
            a: ("features.denseblock4" if a != "convnext_tiny" else "features.7")
            for a in arches
        }
        png_bytes = _make_valid_png_stub_bytes()
        return GradCAMResult(
            disease_name=disease_name,
            disease_index=DISEASES.index(disease_name),
            granularity="individual_model" if architecture else "ensemble",
            model_name=architecture or "Cura Chest X-ray Ensemble",
            architectures_used=arches,
            target_layers=target_layers,
            colormap="COLORMAP_JET",
            original_size=(image.height, image.width),
            device="cpu",
            processing_time_ms=25.0,
            heatmap_png_bytes=png_bytes,
            overlay_png_bytes=png_bytes,
        )


class TestXrayAnalyzeEndpoint(unittest.TestCase):
    """API tests for POST /api/v1/xray/analyze."""

    def _build_client(
        self,
        positive_disease: str | None = "Effusion",
        pred_error: Exception | None = None,
        cam_error: Exception | None = None,
        max_upload_size_mb: int = 10,
    ) -> tuple[TestClient, _StubLocalizationService]:
        app = create_app()
        loc_stub = _StubLocalizationService(error=cam_error)
        pred_stub = _StubPredictionService(positive_disease=positive_disease, error=pred_error)
        test_settings = Settings(
            device="cpu",
            cura_model_dir=Path("models/cura"),
            cura_config_path=Path("models/cura/config.json"),
            cura_thresholds_path=Path("models/cura/ensemble_thresholds.json"),
            max_upload_size_mb=max_upload_size_mb,
        )
        svc = XrayService(
            prediction_service=pred_stub,
            localization_service=loc_stub,
            settings=test_settings,
        )
        app.dependency_overrides[get_xray_service] = lambda: svc
        return TestClient(app, raise_server_exceptions=False), loc_stub

    def test_valid_png_upload_and_ensemble_gradcam(self) -> None:
        client, loc_stub = self._build_client(positive_disease="Effusion")
        png_bytes = _make_image_bytes("PNG", mode="L")
        with client:
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("chest.png", png_bytes, "image/png")},
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "completed")
        self.assertEqual(data["image"]["format"], "PNG")
        self.assertEqual(data["image"]["width"], 256)
        self.assertEqual(data["image"]["height"], 200)

        cls_data = data["classification"]
        self.assertEqual(len(cls_data["diseases"]), 14)
        self.assertEqual(len(cls_data["predictions"]), 14)
        self.assertEqual(cls_data["device"], "cpu")
        self.assertIn("not confirmed medical diagnoses", cls_data["disclaimer"].lower())

        cam = data["gradcam"]
        self.assertTrue(cam["requested"])
        self.assertTrue(cam["generated"])
        self.assertEqual(cam["disease_name"], "Effusion")
        self.assertEqual(cam["granularity"], "ensemble")
        self.assertEqual(cam["architectures_used"], ["densenet121", "densenet169", "convnext_tiny"])
        self.assertIn("approximate model attention explanation", cam["explanation_note"].lower())
        self.assertIn("not exact disease segmentation", cam["explanation_note"].lower())

        decoded_heatmap = base64.b64decode(cam["heatmap_png_base64"])
        decoded_overlay = base64.b64decode(cam["overlay_png_base64"])
        self.assertTrue(decoded_heatmap.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(decoded_overlay.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(loc_stub.calls[0]["combine_ensemble"], True)

    def test_valid_jpeg_upload_and_individual_architecture(self) -> None:
        client, loc_stub = self._build_client(positive_disease="Cardiomegaly")
        jpg_bytes = _make_image_bytes("JPEG", mode="RGB")
        with client:
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.jpg", jpg_bytes, "image/jpeg")},
                data={
                    "include_gradcam": "true",
                    "gradcam_architecture": "densenet121",
                    "gradcam_disease": "Pneumonia",
                },
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["image"]["format"], "JPEG")
        self.assertEqual(data["gradcam"]["granularity"], "individual_model")
        self.assertEqual(data["gradcam"]["architectures_used"], ["densenet121"])
        self.assertEqual(data["gradcam"]["disease_name"], "Pneumonia")
        self.assertEqual(loc_stub.calls[0]["architecture"], "densenet121")
        self.assertEqual(loc_stub.calls[0]["combine_ensemble"], False)

    def test_gradcam_disabled_and_no_threshold_crossed_behavior(self) -> None:
        client, loc_stub = self._build_client(positive_disease="Effusion")
        png_bytes = _make_image_bytes("PNG")
        with client:
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.png", png_bytes, "image/png")},
                data={"include_gradcam": "false"},
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertFalse(data["gradcam"]["requested"])
        self.assertFalse(data["gradcam"]["generated"])
        self.assertIsNone(data["gradcam"]["heatmap_png_base64"])
        self.assertEqual(len(loc_stub.calls), 0)

        # When no finding crossed its threshold and gradcam_disease is omitted,
        # Grad-CAM must NOT silently invent a positive finding.
        client_none, loc_stub_none = self._build_client(positive_disease=None)
        with client_none:
            resp2 = client_none.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.png", png_bytes, "image/png")},
            )
        self.assertEqual(resp2.status_code, 200)
        cam2 = resp2.json()["gradcam"]
        self.assertTrue(cam2["requested"])
        self.assertFalse(cam2["generated"])
        self.assertIsNone(cam2["disease_name"])
        self.assertEqual(len(loc_stub_none.calls), 0)

    def test_invalid_image_bytes_and_fake_extension_rejected(self) -> None:
        client, _ = self._build_client()
        with client:
            # Corrupted bytes even with .png extension and image/png MIME type
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("fake.png", b"not-a-real-png-at-all", "image/png")},
            )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Invalid or corrupted", resp.json()["detail"])

    def test_unsupported_format_rejected(self) -> None:
        client, _ = self._build_client()
        bmp_bytes = _make_image_bytes("BMP")
        with client:
            # Even with .png filename, real BMP content must be rejected with 415.
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("spoofed.png", bmp_bytes, "image/png")},
            )
        self.assertEqual(resp.status_code, 415)
        self.assertIn("Unsupported image format", resp.json()["detail"])

    def test_missing_upload_and_empty_file_rejected(self) -> None:
        client, _ = self._build_client()
        with client:
            resp_missing = client.post("/api/v1/xray/analyze")
            resp_empty = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("empty.png", b"", "image/png")},
            )
        self.assertEqual(resp_missing.status_code, 422)
        self.assertEqual(resp_empty.status_code, 400)

    def test_oversized_upload_rejected(self) -> None:
        client, _ = self._build_client(max_upload_size_mb=1)
        oversized_bytes = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (1024 * 1024 + 64))
        with client:
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("huge.png", oversized_bytes, "image/png")},
            )
        self.assertEqual(resp.status_code, 413)
        self.assertIn("maximum allowed size", resp.json()["detail"])

    def test_invalid_gradcam_disease_and_architecture_rejected(self) -> None:
        client, _ = self._build_client()
        png_bytes = _make_image_bytes("PNG")
        with client:
            resp_disease = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.png", png_bytes, "image/png")},
                data={"gradcam_disease": "InvalidDisease"},
            )
            resp_arch = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.png", png_bytes, "image/png")},
                data={"gradcam_architecture": "resnet50"},
            )
        self.assertEqual(resp_disease.status_code, 400)
        self.assertIn("Unsupported gradcam_disease", resp_disease.json()["detail"])
        self.assertEqual(resp_arch.status_code, 422)

    def test_internal_ai_errors_do_not_leak_paths_or_tracebacks(self) -> None:
        png_bytes = _make_image_bytes("PNG")

        client_load, _ = self._build_client(
            pred_error=ModelLoadError("Missing C:\\secret\\models\\cura\\densenet121_best.safetensors")
        )
        with client_load:
            r1 = client_load.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.png", png_bytes, "image/png")},
            )
        self.assertEqual(r1.status_code, 503)
        self.assertNotIn("C:\\", r1.text)
        self.assertNotIn("safetensors", r1.text)

        client_pred, _ = self._build_client(pred_error=PredictionError("internal tensor trace"))
        with client_pred:
            r2 = client_pred.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.png", png_bytes, "image/png")},
            )
        self.assertEqual(r2.status_code, 500)
        self.assertNotIn("Traceback", r2.text)

        client_cam, _ = self._build_client(cam_error=GradCAMError("internal backward failure"))
        with client_cam:
            r3 = client_cam.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.png", png_bytes, "image/png")},
            )
        self.assertEqual(r3.status_code, 500)
        self.assertNotIn("Traceback", r3.text)

    def test_real_end_to_end_analyze_endpoint_with_synthetic_png(self) -> None:
        """Integration test exercising real Cura classification + Grad-CAM through FastAPI."""
        app = create_app()
        # Synthetic textured grayscale PNG saved into memory.
        from tests.test_gradcam import _make_synthetic_xray_rgb

        buf = BytesIO()
        _make_synthetic_xray_rgb(224, 224).save(buf, format="PNG")
        png_bytes = buf.getvalue()

        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("synthetic_xray.png", png_bytes, "image/png")},
                data={
                    "include_gradcam": "true",
                    "gradcam_architecture": "densenet121",
                    "gradcam_disease": "Effusion",
                },
            )
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(len(payload["classification"]["predictions"]), 14)
        self.assertEqual(payload["classification"]["device"], "cpu")
        self.assertTrue(payload["gradcam"]["generated"])
        self.assertEqual(payload["gradcam"]["architectures_used"], ["densenet121"])
        self.assertTrue(
            base64.b64decode(payload["gradcam"]["overlay_png_base64"]).startswith(
                b"\x89PNG\r\n\x1a\n"
            )
        )
        # Ensure JSON serialized cleanly without internal file paths.
        dumped = json.dumps(payload)
        self.assertNotIn("C:\\", dumped)


if __name__ == "__main__":
    unittest.main(verbosity=2)
