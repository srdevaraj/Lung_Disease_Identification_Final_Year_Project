"""API tests for `/api/v1/xray/analyze`, `/api/v1/xray/history`, and `/api/v1/xray/{analysis_id}`."""

from __future__ import annotations

import base64
import json
import sys
import unittest
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import delete

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.v1.endpoints.xray import get_xray_service  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.core.exceptions import (  # noqa: E402
    DatabaseError,
    GradCAMError,
    ModelLoadError,
    PredictionError,
)
from app.core.security import get_current_user  # noqa: E402
from app.db.database import get_session_factory  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models.user import User  # noqa: E402
from app.models.xray_analysis import XrayAnalysis  # noqa: E402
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
        individual_model_scores: dict[str, dict[str, float]] = {
            "densenet121": {},
            "densenet169": {},
            "convnext_tiny": {},
        }
        for disease in DISEASES:
            thresh = THRESHOLDS[disease]
            if self.positive_disease == disease:
                prob = min(0.95, thresh + 0.25)
                crossed = True
                positive_findings.append(disease)
            else:
                prob = 0.15
                crossed = False
            m_scores = {
                "densenet121": round(max(0.0, prob - 0.03), 6),
                "densenet169": round(prob, 6),
                "convnext_tiny": round(min(1.0, prob + 0.03), 6),
            }
            prob = round(sum(m_scores.values()) / 3.0, 6)
            for arch, val in m_scores.items():
                individual_model_scores[arch][disease] = val
            preds.append(
                DiseasePrediction(
                    disease_name=disease,
                    probability=prob,
                    threshold=thresh,
                    predicted=crossed,
                    status="above_threshold" if crossed else "below_threshold",
                    model_scores=m_scores,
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
            individual_model_scores=individual_model_scores,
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


class _StubXrayRepository:
    """In-memory fake repository for isolated fast FastAPI unit tests."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.store: dict[uuid.UUID, XrayAnalysis] = {}

    def create_analysis(self, analysis: XrayAnalysis, predictions) -> XrayAnalysis:
        if self.error is not None:
            raise self.error
        if analysis.id is None:
            analysis.id = uuid.uuid4()
        if analysis.created_at is None:
            analysis.created_at = datetime.now(timezone.utc)
        analysis.predictions = list(predictions)
        for idx, pred in enumerate(analysis.predictions, 1):
            pred.id = idx
            pred.analysis_id = analysis.id
            pred.created_at = analysis.created_at
        self.store[analysis.id] = analysis
        return analysis

    def get_analysis_by_id(
        self,
        analysis_id: uuid.UUID,
        user_id: uuid.UUID | None = None,
    ) -> XrayAnalysis | None:
        if self.error is not None:
            raise self.error
        record = self.store.get(analysis_id)
        if record is None:
            return None
        if user_id is not None and record.user_id != user_id:
            return None
        return record

    def list_analyses_for_user(
        self,
        user_id: uuid.UUID,
        limit: int = 10,
        offset: int = 0,
    ) -> tuple[list[XrayAnalysis], int]:
        if self.error is not None:
            raise self.error
        owned = [item for item in self.store.values() if item.user_id == user_id]
        owned.sort(key=lambda r: (r.created_at, str(r.id)), reverse=True)
        return owned[offset : offset + limit], len(owned)


class TestXrayAnalyzeEndpoint(unittest.TestCase):
    """API tests for POST /api/v1/xray/analyze and GET /api/v1/xray/{analysis_id}."""

    def _build_client(
        self,
        positive_disease: str | None = "Effusion",
        pred_error: Exception | None = None,
        cam_error: Exception | None = None,
        db_error: Exception | None = None,
        max_upload_size_mb: int = 10,
    ) -> tuple[TestClient, _StubLocalizationService, _StubXrayRepository, User]:
        app = create_app()
        loc_stub = _StubLocalizationService(error=cam_error)
        pred_stub = _StubPredictionService(positive_disease=positive_disease, error=pred_error)
        repo_stub = _StubXrayRepository(error=db_error)
        stub_user = User(
            id=uuid.uuid4(),
            full_name="Test Clinician",
            email="clinician@example.com",
            hashed_password="$argon2id$stub_not_used",
            is_active=True,
        )
        test_settings = Settings(
            device="cpu",
            cura_model_dir=Path("models/cura"),
            cura_config_path=Path("models/cura/config.json"),
            cura_thresholds_path=Path("models/cura/ensemble_thresholds.json"),
            max_upload_size_mb=max_upload_size_mb,
        )
        svc = XrayService(
            xray_repository=repo_stub,
            prediction_service=pred_stub,
            localization_service=loc_stub,
            settings=test_settings,
        )
        app.dependency_overrides[get_xray_service] = lambda: svc
        app.dependency_overrides[get_current_user] = lambda: stub_user
        return TestClient(app, raise_server_exceptions=False), loc_stub, repo_stub, stub_user

    def test_valid_png_upload_and_ensemble_gradcam(self) -> None:
        client, loc_stub, repo_stub, stub_user = self._build_client(positive_disease="Effusion")
        png_bytes = _make_image_bytes("PNG", mode="L")
        with client:
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("chest.png", png_bytes, "image/png")},
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        analysis_id = uuid.UUID(data["analysis_id"])
        self.assertEqual(data["user_id"], str(stub_user.id))
        self.assertIn(analysis_id, repo_stub.store)
        self.assertEqual(repo_stub.store[analysis_id].user_id, stub_user.id)
        self.assertEqual(len(repo_stub.store[analysis_id].predictions), 14)
        self.assertIsNotNone(data["created_at"])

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

        with client:
            get_resp = client.get(f"/api/v1/xray/{analysis_id}")
        self.assertEqual(get_resp.status_code, 200)
        retrieved = get_resp.json()
        self.assertEqual(retrieved["analysis_id"], str(analysis_id))
        self.assertEqual(retrieved["user_id"], str(stub_user.id))
        self.assertEqual(len(retrieved["classification"]["predictions"]), 14)
        self.assertEqual(retrieved["gradcam"]["disease_name"], "Effusion")

    def test_get_nonexistent_analysis_returns_404(self) -> None:
        client, _, _, _ = self._build_client()
        missing_id = uuid.uuid4()
        with client:
            resp = client.get(f"/api/v1/xray/{missing_id}")
        self.assertEqual(resp.status_code, 404)

    def test_valid_jpeg_upload_and_individual_architecture(self) -> None:
        client, loc_stub, _, _ = self._build_client(positive_disease="Cardiomegaly")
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
        client, loc_stub, _, _ = self._build_client(positive_disease="Effusion")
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

        client_none, loc_stub_none, _, _ = self._build_client(positive_disease=None)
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
        client, _, _, _ = self._build_client()
        with client:
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("fake.png", b"not-a-real-png-at-all", "image/png")},
            )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Invalid or corrupted", resp.json()["detail"])

    def test_unsupported_format_rejected(self) -> None:
        client, _, _, _ = self._build_client()
        bmp_bytes = _make_image_bytes("BMP")
        with client:
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("spoofed.png", bmp_bytes, "image/png")},
            )
        self.assertEqual(resp.status_code, 415)
        self.assertIn("Unsupported image format", resp.json()["detail"])

    def test_missing_upload_and_empty_file_rejected(self) -> None:
        client, _, _, _ = self._build_client()
        with client:
            resp_missing = client.post("/api/v1/xray/analyze")
            resp_empty = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("empty.png", b"", "image/png")},
            )
        self.assertEqual(resp_missing.status_code, 422)
        self.assertEqual(resp_empty.status_code, 400)

    def test_oversized_upload_rejected(self) -> None:
        client, _, _, _ = self._build_client(max_upload_size_mb=1)
        oversized_bytes = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (1024 * 1024 + 64))
        with client:
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("huge.png", oversized_bytes, "image/png")},
            )
        self.assertEqual(resp.status_code, 413)
        self.assertIn("maximum allowed size", resp.json()["detail"])

    def test_invalid_gradcam_disease_and_architecture_rejected(self) -> None:
        client, _, _, _ = self._build_client()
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

    def test_internal_ai_and_db_errors_do_not_leak_paths_credentials_or_sql(self) -> None:
        png_bytes = _make_image_bytes("PNG")

        client_load, _, _, _ = self._build_client(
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

        client_pred, _, _, _ = self._build_client(pred_error=PredictionError("internal tensor trace"))
        with client_pred:
            r2 = client_pred.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.png", png_bytes, "image/png")},
            )
        self.assertEqual(r2.status_code, 500)
        self.assertNotIn("Traceback", r2.text)

        client_cam, _, _, _ = self._build_client(cam_error=GradCAMError("internal backward failure"))
        with client_cam:
            r3 = client_cam.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.png", png_bytes, "image/png")},
            )
        self.assertEqual(r3.status_code, 500)
        self.assertNotIn("Traceback", r3.text)

        client_db, _, _, _ = self._build_client(
            db_error=DatabaseError("postgresql+psycopg://postgres:secret@localhost:5433/db SELECT *")
        )
        with client_db:
            r4 = client_db.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.png", png_bytes, "image/png")},
            )
        self.assertEqual(r4.status_code, 503)
        self.assertNotIn("secret", r4.text)
        self.assertNotIn("postgresql", r4.text)
        self.assertNotIn("SELECT", r4.text)

    def test_real_end_to_end_authenticated_analyze_and_retrieve_with_postgres(self) -> None:
        """Integration test exercising auth + real Cura + Grad-CAM + PostgreSQL persistence."""
        app = create_app()
        from tests.test_gradcam import _make_synthetic_xray_rgb

        buf = BytesIO()
        _make_synthetic_xray_rgb(224, 224).save(buf, format="PNG")
        png_bytes = buf.getvalue()

        test_email = f"e2e_{uuid.uuid4().hex[:8]}@example.com"
        created_analysis_id: uuid.UUID | None = None
        created_user_id: uuid.UUID | None = None

        try:
            with TestClient(app) as client:
                reg = client.post(
                    "/api/v1/auth/register",
                    json={
                        "full_name": "E2E Clinician",
                        "email": test_email,
                        "password": "StrongPass123",
                    },
                )
                self.assertEqual(reg.status_code, 201)
                created_user_id = uuid.UUID(reg.json()["id"])

                login = client.post(
                    "/api/v1/auth/login",
                    json={"email": test_email, "password": "StrongPass123"},
                )
                self.assertEqual(login.status_code, 200)
                token = login.json()["access_token"]
                headers = {"Authorization": f"Bearer {token}"}

                resp = client.post(
                    "/api/v1/xray/analyze",
                    files={"file": ("synthetic_xray.png", png_bytes, "image/png")},
                    data={
                        "include_gradcam": "true",
                        "gradcam_architecture": "densenet121",
                        "gradcam_disease": "Effusion",
                    },
                    headers=headers,
                )
                self.assertEqual(resp.status_code, 200)
                payload = resp.json()
                created_analysis_id = uuid.UUID(payload["analysis_id"])
                self.assertEqual(payload["user_id"], str(created_user_id))
                self.assertEqual(len(payload["classification"]["predictions"]), 14)
                self.assertEqual(
                    payload["classification"]["diseases"],
                    DISEASES,
                )
                self.assertIsNotNone(payload["classification"]["individual_model_scores"])
                self.assertEqual(payload["classification"]["device"], "cpu")
                self.assertTrue(payload["gradcam"]["generated"])
                self.assertEqual(payload["gradcam"]["architectures_used"], ["densenet121"])
                self.assertTrue(
                    base64.b64decode(payload["gradcam"]["overlay_png_base64"]).startswith(
                        b"\x89PNG\r\n\x1a\n"
                    )
                )

                get_resp = client.get(f"/api/v1/xray/{created_analysis_id}", headers=headers)
                self.assertEqual(get_resp.status_code, 200)
                fetched = get_resp.json()
                self.assertEqual(fetched["analysis_id"], str(created_analysis_id))
                self.assertEqual(fetched["user_id"], str(created_user_id))
                self.assertEqual(len(fetched["classification"]["predictions"]), 14)
                self.assertEqual(
                    fetched["classification"]["individual_model_scores"],
                    payload["classification"]["individual_model_scores"],
                )

                hist_resp = client.get("/api/v1/xray/history", headers=headers)
                self.assertEqual(hist_resp.status_code, 200)
                hist = hist_resp.json()
                self.assertEqual(hist["total_items"], 1)
                self.assertEqual(hist["items"][0]["analysis_id"], str(created_analysis_id))

                dumped = json.dumps(payload)
                self.assertNotIn("C:\\", dumped)
        finally:
            session_factory = get_session_factory()
            with session_factory() as cleanup_db:
                if created_analysis_id is not None:
                    cleanup_db.execute(
                        delete(XrayAnalysis).where(XrayAnalysis.id == created_analysis_id)
                    )
                if created_user_id is not None:
                    cleanup_db.execute(delete(User).where(User.id == created_user_id))
                cleanup_db.commit()

    def test_upload_16bit_png_tiny_rejection_and_profile_param(self) -> None:
        import numpy as np

        client, _, _, _ = self._build_client(positive_disease=None)

        # Tiny (< 32x32) image must be rejected cleanly with HTTP 400
        tiny_bytes = _make_image_bytes("PNG", mode="RGB", size=(16, 16))
        with client:
            tiny_resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("tiny.png", tiny_bytes, "image/png")},
                data={"include_gradcam": "false"},
            )
            self.assertEqual(tiny_resp.status_code, 400)

            # True 16-bit PNG upload with uniform dark pixels emits quality warning & 16-bit metadata
            arr16 = np.tile(np.linspace(0, 65535, 256, dtype=np.uint16), (256, 1))
            buf16 = BytesIO()
            Image.fromarray(arr16).save(buf16, format="PNG")
            ok_resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("cxr16.png", buf16.getvalue(), "image/png")},
                data={
                    "include_gradcam": "false",
                    "operating_profile": "validated_screening_v1",
                },
            )
            self.assertEqual(ok_resp.status_code, 200)
            payload = ok_resp.json()
            self.assertEqual(payload["image"]["original_mode"], "I;16")
            self.assertEqual(payload["image"]["bit_depth"], 16)
            self.assertIn("classification_status", payload["classification"])
            self.assertEqual(
                payload["classification"]["classification_status"],
                "NO_THRESHOLD_CROSSED",
            )

    def test_individual_model_scores_api_persistence_and_legacy_records(self) -> None:
        from app.models.prediction import Prediction

        client, _, repo_stub, stub_user = self._build_client(positive_disease="Effusion")
        png_bytes = _make_image_bytes("PNG", mode="L")
        with client:
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("compare.png", png_bytes, "image/png")},
                data={"include_gradcam": "false"},
            )
            self.assertEqual(resp.status_code, 200)
            payload = resp.json()
            cls_data = payload["classification"]
            self.assertEqual(cls_data["diseases"], DISEASES)
            self.assertEqual(
                [p["disease_name"] for p in cls_data["predictions"]],
                DISEASES,
            )
            ind_scores = cls_data["individual_model_scores"]
            self.assertIsNotNone(ind_scores)
            self.assertEqual(
                list(ind_scores.keys()),
                ["densenet121", "densenet169", "convnext_tiny"],
            )
            for arch in ("densenet121", "densenet169", "convnext_tiny"):
                self.assertEqual(list(ind_scores[arch].keys()), DISEASES)

            for pred in cls_data["predictions"]:
                m_scores = pred["model_scores"]
                self.assertIsNotNone(m_scores)
                mean_val = (
                    m_scores["densenet121"]
                    + m_scores["densenet169"]
                    + m_scores["convnext_tiny"]
                ) / 3.0
                self.assertAlmostEqual(pred["probability"], mean_val, places=5)

            # Reopen persisted record and verify saved individual model comparison matches
            get_resp = client.get(f"/api/v1/xray/{payload['analysis_id']}")
            self.assertEqual(get_resp.status_code, 200)
            reopened = get_resp.json()
            self.assertEqual(
                reopened["classification"]["individual_model_scores"],
                cls_data["individual_model_scores"],
            )
            self.assertEqual(
                [p["model_scores"] for p in reopened["classification"]["predictions"]],
                [p["model_scores"] for p in cls_data["predictions"]],
            )

            # Seed an older historical record without model_scores (model_scores=None)
            legacy_id = uuid.uuid4()
            legacy_analysis = XrayAnalysis(
                id=legacy_id,
                user_id=stub_user.id,
                original_filename="legacy.png",
                image_format="PNG",
                image_width=224,
                image_height=224,
                image_size_bytes=1024,
                analysis_status="completed",
                model_name="Cura Chest X-ray Ensemble",
                ensemble_type="simple_average",
                architectures=["densenet121", "densenet169", "convnext_tiny"],
                device="cpu",
                inference_time_ms=100.0,
                any_threshold_crossed=False,
                positive_findings=[],
                summary_message="No finding crossed the configured thresholds.",
                gradcam_requested=False,
                gradcam_generated=False,
                gradcam_architectures=[],
                gradcam_target_layers={},
                created_at=datetime.now(timezone.utc),
            )
            legacy_preds = [
                Prediction(
                    disease_name=d,
                    prediction_score=0.12,
                    threshold=THRESHOLDS[d],
                    predicted=False,
                    status="below_threshold",
                    model_scores=None,
                )
                for d in DISEASES
            ]
            repo_stub.create_analysis(legacy_analysis, legacy_preds)

            legacy_resp = client.get(f"/api/v1/xray/{legacy_id}")
            self.assertEqual(legacy_resp.status_code, 200)
            legacy_data = legacy_resp.json()
            self.assertIsNone(legacy_data["classification"]["individual_model_scores"])
            for p in legacy_data["classification"]["predictions"]:
                self.assertIsNone(p["model_scores"])

            hist_resp = client.get("/api/v1/xray/history")
            self.assertEqual(hist_resp.status_code, 200)
            self.assertEqual(hist_resp.json()["total_items"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
