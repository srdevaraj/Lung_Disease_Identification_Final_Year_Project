"""Tests for local LLM report generation, grounding validation, fallback, persistence, ownership, and export."""

from __future__ import annotations

import re
import sys
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import inspect, text

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402
from app.core.security import create_access_token, hash_password  # noqa: E402
from app.db.database import get_engine, get_session_factory  # noqa: E402
from app.db.session import get_db  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models.generated_report import GeneratedReport  # noqa: E402
from app.models.prediction import Prediction  # noqa: E402
from app.models.user import User  # noqa: E402
from app.models.xray_analysis import XrayAnalysis  # noqa: E402
from app.repositories.report_repository import ReportRepository  # noqa: E402
from app.repositories.xray_repository import XrayRepository  # noqa: E402
from app.api.v1.endpoints.reports import get_report_service  # noqa: E402
from app.schemas.report import ReportResponse  # noqa: E402
from app.schemas.xray import DiseasePredictionSchema  # noqa: E402
from app.services.ai.base_report_generator import NarrativeGenerationResult  # noqa: E402
from app.services.ai.local_llm_service import LocalLLMReportService  # noqa: E402
from app.services.report_grounding import (  # noqa: E402
    REPORT_NON_DIAGNOSTIC_DISCLAIMER,
    REPORT_TITLE,
    build_deterministic_report_context,
    validate_llm_narrative,
)
from app.services.report_service import ReportService  # noqa: E402
from app.utils.report_export import export_report_pdf  # noqa: E402
from tests.test_xray import DISEASES, THRESHOLDS  # noqa: E402


class _FakeReportGenerator:
    """Test double implementing BaseReportGenerator for deterministic API and fallback tests."""

    def __init__(self, result: NarrativeGenerationResult) -> None:
        self._result = result
        self._loaded = False

    def is_loaded(self) -> bool:
        return self._loaded

    def unload_model(self) -> None:
        self._loaded = False

    def generate_narrative(self, structured_context: dict[str, Any]) -> NarrativeGenerationResult:
        return self._result


def _make_sample_analysis(
    user_id: uuid.UUID,
    positive_list: list[str] | None = None,
) -> tuple[XrayAnalysis, list[Prediction]]:
    positives = positive_list if positive_list is not None else ["Effusion"]
    aid = uuid.uuid4()
    analysis = XrayAnalysis(
        id=aid,
        user_id=user_id,
        original_filename="sample_cxr.png",
        image_format="PNG",
        image_width=224,
        image_height=224,
        image_size_bytes=4096,
        analysis_status="completed",
        model_name="Cura Chest X-ray Ensemble (DenseNet121 + DenseNet169 + ConvNeXt-Tiny)",
        ensemble_type="simple_average",
        architectures=["densenet121", "densenet169", "convnext_tiny"],
        device="cpu",
        inference_time_ms=215.4,
        any_threshold_crossed=bool(positives),
        positive_findings=positives,
        summary_message=(
            f"{len(positives)} finding(s) crossed thresholds: {', '.join(positives)}."
            if positives
            else "No evaluated disease crossed its configured threshold."
        ),
        gradcam_requested=bool(positives),
        gradcam_generated=bool(positives),
        gradcam_disease=positives[0] if positives else None,
        gradcam_granularity="ensemble" if positives else None,
        gradcam_architectures=["densenet121", "densenet169", "convnext_tiny"] if positives else [],
        gradcam_target_layers=(
            {
                "densenet121": "features.denseblock4",
                "densenet169": "features.denseblock4",
                "convnext_tiny": "features.7",
            }
            if positives
            else {}
        ),
        gradcam_colormap="COLORMAP_JET" if positives else None,
        gradcam_processing_time_ms=980.0 if positives else None,
        gradcam_reason=None if positives else "No threshold crossed.",
    )
    preds = [
        Prediction(
            disease_name=disease,
            prediction_score=0.79 if disease in positives else 0.14,
            threshold=THRESHOLDS[disease],
            predicted=(disease in positives),
            status="above_threshold" if disease in positives else "below_threshold",
        )
        for disease in DISEASES
    ]
    return analysis, preds


class TestReportGroundingAndValidation(unittest.TestCase):
    """Unit tests verifying deterministic context building, grounding checks, and rejection rules."""

    def test_context_and_valid_grounded_narrative_pass(self) -> None:
        analysis, preds = _make_sample_analysis(uuid.uuid4(), ["Effusion", "Cardiomegaly"])
        analysis.predictions = preds
        context = build_deterministic_report_context(analysis)

        self.assertEqual(len(context.predictions_snapshot), 14)
        self.assertEqual(set(context.positive_findings), {"Effusion", "Cardiomegaly"})
        self.assertIn("NON-DIAGNOSTIC", context.disclaimer)
        self.assertIn("Technical and Clinical Limitations", context.limitations_section)

        outcome = validate_llm_narrative(
            {
                "findings_narrative": (
                    "Automated screening flagged Effusion and Cardiomegaly above model thresholds, "
                    "while the remaining evaluated categories remained below threshold."
                ),
                "impression_narrative": (
                    "Preliminary non-diagnostic screening highlights Effusion and Cardiomegaly for "
                    "qualified clinician review."
                ),
            },
            context,
        )
        self.assertTrue(outcome.passed, msg=f"Unexpected rejection: {outcome.notes}")

    def test_validation_rejects_hallucinated_finding(self) -> None:
        analysis, preds = _make_sample_analysis(uuid.uuid4(), ["Effusion"])
        analysis.predictions = preds
        context = build_deterministic_report_context(analysis)

        outcome = validate_llm_narrative(
            {
                "findings_narrative": "Automated screening indicates Effusion and Pneumonia.",
                "impression_narrative": "Findings suggest Effusion with possible Pneumonia requiring clinician review.",
            },
            context,
        )
        self.assertFalse(outcome.passed)
        self.assertTrue(any("Pneumonia" in note for note in outcome.notes))

    def test_validation_rejects_omitted_positive_finding(self) -> None:
        analysis, preds = _make_sample_analysis(uuid.uuid4(), ["Effusion", "Cardiomegaly"])
        analysis.predictions = preds
        context = build_deterministic_report_context(analysis)

        outcome = validate_llm_narrative(
            {
                "findings_narrative": "Automated screening flagged Effusion above threshold.",
                "impression_narrative": "Preliminary screening shows Effusion requiring clinician evaluation.",
            },
            context,
        )
        self.assertFalse(outcome.passed)
        self.assertTrue(any("Cardiomegaly" in note for note in outcome.notes))

    def test_validation_rejects_false_normal_claim(self) -> None:
        analysis, preds = _make_sample_analysis(uuid.uuid4(), ["Effusion"])
        analysis.predictions = preds
        context = build_deterministic_report_context(analysis)

        outcome = validate_llm_narrative(
            {
                "findings_narrative": "Automated screening notes Effusion, overall normal chest appearance.",
                "impression_narrative": "No acute cardiopulmonary abnormality identified.",
            },
            context,
        )
        self.assertFalse(outcome.passed)

    def test_validation_rejects_ungrounded_laterality_demographics_and_numbers(self) -> None:
        analysis, preds = _make_sample_analysis(uuid.uuid4(), ["Effusion"])
        analysis.predictions = preds
        context = build_deterministic_report_context(analysis)

        outcome = validate_llm_narrative(
            {
                "findings_narrative": "A 64-year-old male demonstrates right lower lobe Effusion at 82% compared with prior exam.",
                "impression_narrative": "Confirmed diagnosis of Effusion; recommend CT chest.",
            },
            context,
        )
        self.assertFalse(outcome.passed)
        self.assertGreaterEqual(len(outcome.notes), 4)

    def test_validation_allows_zero_threshold_crossed_neutral_narrative(self) -> None:
        analysis, preds = _make_sample_analysis(uuid.uuid4(), [])
        analysis.predictions = preds
        context = build_deterministic_report_context(analysis)

        outcome = validate_llm_narrative(
            {
                "findings_narrative": (
                    "None of the evaluated thoracic screening categories crossed their automated "
                    "operating thresholds."
                ),
                "impression_narrative": (
                    "Preliminary non-diagnostic screening shows no threshold crossings; clinician "
                    "review of the radiograph remains necessary."
                ),
            },
            context,
        )
        self.assertTrue(outcome.passed, msg=f"Unexpected rejection: {outcome.notes}")


class TestReportEndpointsPersistenceAndFallback(unittest.TestCase):
    """Integration tests covering PostgreSQL persistence, user ownership, fallback, and PDF/TXT export."""

    def setUp(self) -> None:
        self.engine = get_engine()
        self.session_factory = get_session_factory()
        self._created_analysis_ids: list[uuid.UUID] = []
        self._created_user_ids: list[uuid.UUID] = []

        with self.session_factory() as db:
            self.user_a = User(
                id=uuid.uuid4(),
                full_name="Report Owner A",
                email=f"report-a-{uuid.uuid4().hex[:10]}@example.com",
                hashed_password=hash_password("StrongPass123!"),
                is_active=True,
            )
            self.user_b = User(
                id=uuid.uuid4(),
                full_name="Report Other B",
                email=f"report-b-{uuid.uuid4().hex[:10]}@example.com",
                hashed_password=hash_password("StrongPass123!"),
                is_active=True,
            )
            db.add_all([self.user_a, self.user_b])
            db.commit()
            self._created_user_ids.extend([self.user_a.id, self.user_b.id])

            analysis, preds = _make_sample_analysis(self.user_a.id, ["Effusion"])
            repo = XrayRepository(db)
            repo.create_analysis(analysis, preds)
            self.analysis_id = analysis.id
            self._created_analysis_ids.append(self.analysis_id)

        self.token_a, _, _ = create_access_token(self.user_a.id)
        self.token_b, _, _ = create_access_token(self.user_b.id)

    def tearDown(self) -> None:
        LocalLLMReportService.unload_model()
        with self.session_factory() as db:
            for aid in self._created_analysis_ids:
                row = db.get(XrayAnalysis, aid)
                if row is not None:
                    db.delete(row)
            for uid in self._created_user_ids:
                user_row = db.get(User, uid)
                if user_row is not None:
                    db.delete(user_row)
            db.commit()

    def test_generated_reports_table_exists_and_alembic_is_updated(self) -> None:
        inspector = inspect(self.engine)
        tables = set(inspector.get_table_names())
        self.assertIn("generated_reports", tables)

        with self.session_factory() as db:
            version = db.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        self.assertEqual(version, "9c47cfed57fd")

    def test_protected_generate_retrieve_export_and_ownership_isolation(self) -> None:
        app = create_app()
        fake_llm = _FakeReportGenerator(
            NarrativeGenerationResult(
                model_name="Qwen2.5-1.5B-Instruct (Q4_K_M)",
                raw_text='{"findings_narrative":"...","impression_narrative":"..."}',
                parsed_json={
                    "findings_narrative": (
                        "Automated Cura screening flagged Effusion above threshold while the other "
                        "thirteen thoracic categories remained below threshold."
                    ),
                    "impression_narrative": (
                        "Preliminary non-diagnostic draft notes threshold-crossed Effusion "
                        "pending qualified clinician review."
                    ),
                },
                generation_time_ms=120.5,
                prompt_tokens=150,
                completion_tokens=42,
            )
        )

        def override_report_service() -> ReportService:
            db = next(get_db())
            # Managed per test via TestClient; yield style handled below.
            raise RuntimeError("unused")

        def get_test_report_service():
            with self.session_factory() as db:
                yield ReportService(
                    report_repository=ReportRepository(db),
                    xray_repository=XrayRepository(db),
                    generator=fake_llm,
                )

        app.dependency_overrides[get_report_service] = get_test_report_service

        with TestClient(app) as client:
            # 1. Unauthenticated access rejected
            unauth_resp = client.post(f"/api/v1/reports/generate/{self.analysis_id}")
            self.assertEqual(unauth_resp.status_code, 401)

            # 2. Other authenticated user blocked with 404 (ownership isolation)
            other_resp = client.post(
                f"/api/v1/reports/generate/{self.analysis_id}",
                headers={"Authorization": f"Bearer {self.token_b}"},
            )
            self.assertEqual(other_resp.status_code, 404)

            # 3. Owner generates report successfully
            gen_resp = client.post(
                f"/api/v1/reports/generate/{self.analysis_id}",
                headers={"Authorization": f"Bearer {self.token_a}"},
            )
            self.assertEqual(gen_resp.status_code, 200, msg=gen_resp.text)
            data = gen_resp.json()
            report_id = data["report_id"]
            self.assertEqual(data["analysis_id"], str(self.analysis_id))
            self.assertEqual(data["report_status"], "generated")
            self.assertEqual(data["generation_mode"], "llm_assisted")
            self.assertTrue(data["validation_passed"])
            self.assertEqual(len(data["predictions_snapshot"]), 14)
            self.assertIn("NON-DIAGNOSTIC", data["disclaimer"])
            self.assertIn("Technical and Clinical Limitations", data["limitations_section"])

            # 4. Cached reuse when force_regenerate=false
            reuse_resp = client.post(
                f"/api/v1/reports/generate/{self.analysis_id}",
                json={"force_regenerate": False},
                headers={"Authorization": f"Bearer {self.token_a}"},
            )
            self.assertEqual(reuse_resp.status_code, 200)
            self.assertEqual(reuse_resp.json()["report_id"], report_id)

            # 5. Latest retrieval and history for owner; blocked for User B
            latest_resp = client.get(
                f"/api/v1/reports/analysis/{self.analysis_id}",
                headers={"Authorization": f"Bearer {self.token_a}"},
            )
            self.assertEqual(latest_resp.status_code, 200)
            self.assertEqual(latest_resp.json()["report_id"], report_id)

            history_resp = client.get(
                f"/api/v1/reports/analysis/{self.analysis_id}/history",
                headers={"Authorization": f"Bearer {self.token_a}"},
            )
            self.assertEqual(history_resp.status_code, 200)
            self.assertEqual(history_resp.json()["total_reports"], 1)

            blocked_get = client.get(
                f"/api/v1/reports/{report_id}",
                headers={"Authorization": f"Bearer {self.token_b}"},
            )
            self.assertEqual(blocked_get.status_code, 404)

            # 6. Export TXT and PDF
            txt_resp = client.get(
                f"/api/v1/reports/{report_id}/export?format=txt",
                headers={"Authorization": f"Bearer {self.token_a}"},
            )
            self.assertEqual(txt_resp.status_code, 200)
            self.assertIn("text/plain", txt_resp.headers["content-type"])
            self.assertIn(REPORT_NON_DIAGNOSTIC_DISCLAIMER, txt_resp.text)

            pdf_resp = client.get(
                f"/api/v1/reports/{report_id}/export?format=pdf",
                headers={"Authorization": f"Bearer {self.token_a}"},
            )
            self.assertEqual(pdf_resp.status_code, 200)
            self.assertEqual(pdf_resp.headers["content-type"], "application/pdf")
            self.assertTrue(pdf_resp.content.startswith(b"%PDF-"))
            self.assertGreater(len(pdf_resp.content), 1000)

            blocked_export = client.get(
                f"/api/v1/reports/{report_id}/export?format=pdf",
                headers={"Authorization": f"Bearer {self.token_b}"},
            )
            self.assertEqual(blocked_export.status_code, 404)

    def test_fallback_persists_when_llm_hallucinates(self) -> None:
        app = create_app()
        hallucinating_llm = _FakeReportGenerator(
            NarrativeGenerationResult(
                model_name="Qwen2.5-1.5B-Instruct (Q4_K_M)",
                raw_text='{"findings_narrative":"bad","impression_narrative":"bad"}',
                parsed_json={
                    "findings_narrative": "Right lung Pneumothorax and Effusion seen on follow-up.",
                    "impression_narrative": "Definitive diagnosis of Pneumothorax.",
                },
                generation_time_ms=80.0,
            )
        )

        def get_fallback_service():
            with self.session_factory() as db:
                yield ReportService(
                    report_repository=ReportRepository(db),
                    xray_repository=XrayRepository(db),
                    generator=hallucinating_llm,
                )

        app.dependency_overrides[get_report_service] = get_fallback_service

        with TestClient(app) as client:
            resp = client.post(
                f"/api/v1/reports/generate/{self.analysis_id}",
                headers={"Authorization": f"Bearer {self.token_a}"},
            )
            self.assertEqual(resp.status_code, 200, msg=resp.text)
            payload = resp.json()
            self.assertEqual(payload["report_status"], "fallback")
            self.assertEqual(payload["generation_mode"], "deterministic_fallback")
            self.assertFalse(payload["validation_passed"])
            self.assertTrue(payload["validation_notes"])
            self.assertIn("Effusion", payload["findings_section"])
            self.assertNotIn("Pneumothorax", payload["findings_section"])
            self.assertIn("NON-DIAGNOSTIC", payload["disclaimer"])

        # Verify persisted row in PostgreSQL directly
        with self.session_factory() as db:
            saved = db.get(GeneratedReport, uuid.UUID(payload["report_id"]))
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved.report_status, "fallback")

    def test_real_cpu_llm_lazy_load_generation_and_unload(self) -> None:
        settings = get_settings()
        self.assertTrue(
            settings.report_model_path.is_file(),
            msg=f"Missing GGUF model at {settings.report_model_path}",
        )
        LocalLLMReportService.unload_model()
        self.assertFalse(LocalLLMReportService.is_loaded())

        # Verify explicit lazy load & unload lifecycle
        llm_service = LocalLLMReportService(settings)
        llm_service.load_model()
        self.assertTrue(LocalLLMReportService.is_loaded())
        LocalLLMReportService.unload_model()
        self.assertFalse(LocalLLMReportService.is_loaded())

        # End-to-end report generation using real Qwen2.5-1.5B-Instruct Q4_K_M on CPU
        with self.session_factory() as db:
            service = ReportService(
                report_repository=ReportRepository(db),
                xray_repository=XrayRepository(db),
                generator=llm_service,
            )
            result = service.generate_report(
                analysis_id=self.analysis_id,
                user_id=self.user_a.id,
            )

        self.assertEqual(result.report_status, "generated")
        self.assertEqual(result.generation_mode, "llm_assisted")
        self.assertTrue(result.validation_passed)
        self.assertIn("effusion", result.findings_section.lower())
        self.assertEqual(len(result.predictions_snapshot), 14)
        self.assertIn("NON-DIAGNOSTIC", result.disclaimer)
        self.assertGreater(result.generation_time_ms, 0.0)
        if settings.report_llm_unload_after_generation:
            self.assertFalse(LocalLLMReportService.is_loaded())


class TestSinglePageA4PdfExport(unittest.TestCase):
    """Verify A4 sizing and single-page PDF layout across standard and long-text 14-class reports."""

    def _build_report_response(
        self,
        findings_text: str,
        impression_text: str,
        positives: list[str],
    ) -> ReportResponse:
        analysis, preds = _make_sample_analysis(uuid.uuid4(), positives)
        analysis.predictions = preds
        context = build_deterministic_report_context(analysis)
        return ReportResponse(
            report_id=uuid.uuid4(),
            analysis_id=analysis.id,
            user_id=analysis.user_id,
            report_title=REPORT_TITLE,
            report_status="generated",
            generation_mode="llm_assisted",
            model_name="Qwen2.5-1.5B-Instruct (Q4_K_M)",
            clinical_context_summary=context.clinical_context_summary,
            findings_section=findings_text,
            impression_section=impression_text,
            positive_findings=context.positive_findings,
            predictions_snapshot=[
                DiseasePredictionSchema(**item) for item in context.predictions_snapshot
            ],
            gradcam_summary=context.gradcam_summary,
            limitations_section=context.limitations_section,
            disclaimer=context.disclaimer,
            full_report_text="Full report text",
            validation_passed=True,
            validation_notes=["Validated"],
            generation_time_ms=11200.0,
            prompt_tokens=220,
            completion_tokens=45,
            created_at=datetime.now(timezone.utc),
        )

    def _assert_single_a4_page(self, pdf_bytes: bytes) -> None:
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        page_markers = re.findall(rb"/Type\s*/Page(?![sA-Za-z])", pdf_bytes)
        self.assertEqual(
            len(page_markers),
            1,
            msg=f"Expected exactly 1 PDF page, found {len(page_markers)}.",
        )
        # Verify A4 MediaBox dimensions (595.28 x 841.89 pt)
        self.assertRegex(pdf_bytes, rb"/MediaBox\s*\[\s*0\s+0\s+595\.\d+\s+841\.\d+\s*\]")

    def test_standard_14_class_report_fits_single_a4_page(self) -> None:
        report = self._build_report_response(
            findings_text=(
                "Automated Cura screening flagged Effusion and Cardiomegaly above model thresholds, "
                "while the remaining twelve evaluated thoracic categories remained below threshold."
            ),
            impression_text=(
                "Non-diagnostic preliminary AI-assisted draft highlights Effusion and Cardiomegaly. "
                "Qualified clinician evaluation of the diagnostic radiograph is required."
            ),
            positives=["Effusion", "Cardiomegaly"],
        )
        pdf_bytes = export_report_pdf(report)
        self._assert_single_a4_page(pdf_bytes)

    def test_long_narrative_14_class_report_fits_single_a4_page(self) -> None:
        report = self._build_report_response(
            findings_text=(
                "Automated chest radiograph screening across 14 thoracic categories flagged Effusion, "
                "Cardiomegaly, and Infiltration above their respective calibrated operating thresholds. "
                "The remaining eleven evaluated thoracic categories remained below threshold as itemized "
                "in the structured code-generated summary table. All threshold crossings represent "
                "probability screening flags only rather than confirmed radiographic observations."
            ),
            impression_text=(
                "Non-diagnostic preliminary AI-assisted screening impression: elevated probabilities "
                "identified for Effusion, Cardiomegaly, and Infiltration. Independent clinical "
                "correlation with patient history, physical examination, and qualified radiologist "
                "interpretation is strictly required before any diagnostic conclusion."
            ),
            positives=["Effusion", "Cardiomegaly", "Infiltration"],
        )
        pdf_bytes = export_report_pdf(report)
        self._assert_single_a4_page(pdf_bytes)

    def test_borderline_report_context_validation_fallback_and_single_a4_pdf(self) -> None:
        from app.services.report_grounding import build_deterministic_fallback_narrative

        analysis, preds = _make_sample_analysis(uuid.uuid4(), [])
        for pred in preds:
            if pred.disease_name == "Effusion":
                pred.prediction_score = 0.50  # thresh=0.55 -> near threshold (0.05 below)
        analysis.predictions = preds

        context = build_deterministic_report_context(analysis)
        self.assertEqual(context.classification_status, "BORDERLINE")
        self.assertEqual(context.borderline_findings, ["Effusion"])
        self.assertIn("BORDERLINE", context.clinical_context_summary)

        # Overstating borderline as threshold-crossed must be rejected
        overstated = validate_llm_narrative(
            {
                "findings_narrative": "Automated screening shows above threshold Effusion across thorax.",
                "impression_narrative": "Effusion requires qualified clinician review.",
            },
            context,
        )
        self.assertFalse(overstated.passed)

        # Grounded borderline narrative passes
        grounded = validate_llm_narrative(
            {
                "findings_narrative": (
                    "No category crossed threshold, while Effusion fell near its operating threshold."
                ),
                "impression_narrative": (
                    "Preliminary borderline screening requires careful review of Effusion by a clinician."
                ),
            },
            context,
        )
        self.assertTrue(grounded.passed, msg=f"Unexpected rejection: {grounded.notes}")

        # Deterministic fallback preserves borderline state & single-page PDF renders cleanly
        f_text, i_text = build_deterministic_fallback_narrative(context)
        self.assertIn("near-threshold", f_text.lower())
        self.assertIn("borderline", i_text.lower())

        report = ReportResponse(
            report_id=uuid.uuid4(),
            analysis_id=analysis.id,
            user_id=analysis.user_id,
            report_title=REPORT_TITLE,
            report_status="fallback",
            generation_mode="deterministic_fallback",
            model_name="deterministic-template",
            clinical_context_summary=context.clinical_context_summary,
            findings_section=f_text,
            impression_section=i_text,
            positive_findings=context.positive_findings,
            predictions_snapshot=[
                DiseasePredictionSchema(**item) for item in context.predictions_snapshot
            ],
            gradcam_summary=context.gradcam_summary,
            limitations_section=context.limitations_section,
            disclaimer=context.disclaimer,
            full_report_text="Borderline report",
            validation_passed=False,
            validation_notes=["Fallback used"],
            generation_time_ms=12.0,
            prompt_tokens=None,
            completion_tokens=None,
            created_at=datetime.now(timezone.utc),
        )
        pdf_bytes = export_report_pdf(report)
        self._assert_single_a4_page(pdf_bytes)

    def test_all_three_classification_states_single_page_a4_and_utilization(self) -> None:
        from app.utils.report_export import measure_pdf_page_layout

        # 1. NO_THRESHOLD_CROSSED
        a_none, p_none = _make_sample_analysis(uuid.uuid4(), [])
        a_none.predictions = p_none
        ctx_none = build_deterministic_report_context(a_none)
        rep_none = ReportResponse(
            report_id=uuid.uuid4(),
            analysis_id=a_none.id,
            user_id=a_none.user_id,
            report_title=REPORT_TITLE,
            report_status="generated",
            generation_mode="llm_assisted",
            model_name="Qwen2.5-1.5B-Instruct (Q4_K_M)",
            clinical_context_summary=ctx_none.clinical_context_summary,
            findings_section="None of the evaluated thoracic categories crossed configured operating thresholds.",
            impression_section="Preliminary non-diagnostic screening shows no threshold crossings; clinician review remains required.",
            positive_findings=ctx_none.positive_findings,
            predictions_snapshot=[DiseasePredictionSchema(**i) for i in ctx_none.predictions_snapshot],
            gradcam_summary=ctx_none.gradcam_summary,
            limitations_section=ctx_none.limitations_section,
            disclaimer=ctx_none.disclaimer,
            full_report_text="None report",
            validation_passed=True,
            validation_notes=["Validated"],
            generation_time_ms=8500.0,
            prompt_tokens=180,
            completion_tokens=40,
            created_at=datetime.now(timezone.utc),
            classification_status=ctx_none.classification_status,
            operating_profile=ctx_none.operating_profile,
            operating_profile_label=ctx_none.operating_profile_label,
            borderline_findings=ctx_none.borderline_findings,
            final_result_summary=ctx_none.final_result_summary,
            conclusion_section=ctx_none.conclusion_section,
        )

        # 2. BORDERLINE
        a_bord, p_bord = _make_sample_analysis(uuid.uuid4(), [])
        for pred in p_bord:
            if pred.disease_name == "Infiltration":
                pred.prediction_score = 0.51
        a_bord.predictions = p_bord
        ctx_bord = build_deterministic_report_context(a_bord)
        rep_bord = self._build_report_response(
            findings_text="No category crossed threshold; Infiltration fell near its operating threshold.",
            impression_text="Preliminary borderline screening notes near-threshold Infiltration requiring careful review.",
            positives=[],
        )
        rep_bord = rep_bord.model_copy(
            update={
                "predictions_snapshot": [
                    DiseasePredictionSchema(**i) for i in ctx_bord.predictions_snapshot
                ],
                "clinical_context_summary": ctx_bord.clinical_context_summary,
                "gradcam_summary": ctx_bord.gradcam_summary,
                "classification_status": "BORDERLINE",
                "borderline_findings": ["Infiltration"],
                "final_result_summary": ctx_bord.final_result_summary,
                "conclusion_section": ctx_bord.conclusion_section,
            }
        )

        # 3. DISEASE_PREDICTED
        a_pos, p_pos = _make_sample_analysis(uuid.uuid4(), ["Effusion", "Cardiomegaly"])
        a_pos.predictions = p_pos
        ctx_pos = build_deterministic_report_context(a_pos)
        rep_pos = self._build_report_response(
            findings_text="Automated screening flagged Effusion and Cardiomegaly above model thresholds.",
            impression_text="Non-diagnostic preliminary AI-assisted draft highlights Effusion and Cardiomegaly pending clinician review.",
            positives=["Effusion", "Cardiomegaly"],
        ).model_copy(
            update={
                "clinical_context_summary": ctx_pos.clinical_context_summary,
                "classification_status": "DISEASE_PREDICTED",
                "final_result_summary": ctx_pos.final_result_summary,
                "conclusion_section": ctx_pos.conclusion_section,
            }
        )

        for label, rep in (
            ("NO_THRESHOLD_CROSSED", rep_none),
            ("BORDERLINE", rep_bord),
            ("DISEASE_PREDICTED", rep_pos),
        ):
            pdf_bytes, page_count, utilization = measure_pdf_page_layout(rep)
            self._assert_single_a4_page(pdf_bytes)
            self.assertEqual(page_count, 1, msg=f"{label} exceeded 1 page: {page_count}")
            self.assertGreaterEqual(
                utilization,
                0.96,
                msg=f"{label} utilization too low: {utilization:.3f}",
            )
            self.assertLessEqual(
                utilization,
                0.995,
                msg=f"{label} utilization too tight: {utilization:.3f}",
            )

        # Verify simplified Final Result & Conclusion wording across all three states
        self.assertEqual(
            rep_none.final_result_summary,
            "No abnormal patterns were identified above the selected screening thresholds.",
        )
        self.assertNotIn("%", rep_none.final_result_summary)
        self.assertIn("This does not guarantee that the X-ray is normal", rep_none.conclusion_section)
        self.assertIn("Professional medical review is recommended.", rep_none.conclusion_section)

        self.assertEqual(
            rep_bord.final_result_summary,
            "No findings crossed the selected screening thresholds. "
            "However, 1 finding was identified close to its threshold and requires further review.",
        )
        self.assertNotIn("%", rep_bord.final_result_summary)
        self.assertNotIn("1. ", rep_bord.final_result_summary)
        self.assertEqual(
            rep_bord.conclusion_section,
            "The AI system identified 1 finding close to the selected screening thresholds. "
            "This finding requires further review by a qualified radiologist.",
        )

        self.assertTrue(
            rep_pos.final_result_summary.startswith("The AI system identified 2 abnormal patterns:\n1. ")
        )
        self.assertIn("\n2. ", rep_pos.final_result_summary)
        self.assertNotIn("%", rep_pos.final_result_summary)
        self.assertIn(
            "The AI system identified 2 abnormal patterns in the uploaded chest X-ray:",
            rep_pos.conclusion_section,
        )
        self.assertIn(
            "They are AI-generated findings and do not establish a confirmed medical diagnosis.",
            rep_pos.conclusion_section,
        )

        # 5-flagged + 4-near Validated Screening Profile case
        a_five, p_five = _make_sample_analysis(
            uuid.uuid4(),
            ["Infiltration", "Effusion", "Atelectasis", "Cardiomegaly", "Consolidation"],
        )
        from app.services.ai.cura_classifier import load_operating_profile_thresholds
        settings = get_settings()
        _, _, scr_thresh = load_operating_profile_thresholds(
            "validated_screening_v1",
            THRESHOLDS,
            DISEASES,
            settings,
        )
        near_scores = {
            "Pleural_Thickening": 0.409,
            "Edema": 0.380,
            "Nodule": 0.375,
            "Mass": 0.375,
        }
        flagged_scores = {
            "Infiltration": 0.570,
            "Effusion": 0.528,
            "Atelectasis": 0.508,
            "Cardiomegaly": 0.432,
            "Consolidation": 0.426,
        }
        for pred in p_five:
            pred.threshold = scr_thresh[pred.disease_name]
            if pred.disease_name in flagged_scores:
                pred.prediction_score = flagged_scores[pred.disease_name]
                pred.predicted = True
            elif pred.disease_name in near_scores:
                pred.prediction_score = near_scores[pred.disease_name]
                pred.predicted = False
        a_five.predictions = p_five
        ctx_five = build_deterministic_report_context(a_five)
        self.assertEqual(ctx_five.operating_profile, "validated_screening_v1")
        self.assertEqual(
            ctx_five.final_result_summary,
            "The AI system identified 5 abnormal patterns:\n"
            "1. Infiltration\n"
            "2. Effusion\n"
            "3. Atelectasis\n"
            "4. Cardiomegaly\n"
            "5. Consolidation",
        )
        for forbidden in (
            "%",
            "Operating profile",
            "AI score",
            "Cutoff",
            "Pleural Thickening",
            "Edema",
            "Nodule",
            "Mass",
        ):
            self.assertNotIn(forbidden, ctx_five.final_result_summary)
        self.assertEqual(
            ctx_five.conclusion_section,
            "The AI system identified 5 abnormal patterns in the uploaded chest X-ray: "
            "Infiltration, Effusion, Atelectasis, Cardiomegaly, Consolidation. "
            "These findings require further evaluation by a qualified radiologist. "
            "They are AI-generated findings and do not establish a confirmed medical diagnosis.",
        )

        from app.schemas.xray import FinalResultDetailsSchema
        from app.services.report_grounding import build_final_result_and_conclusion
        unified_five = build_final_result_and_conclusion(ctx_five.predictions_snapshot)
        rep_five = self._build_report_response(
            findings_text="Automated screening flagged 5 categories above screening cutoffs.",
            impression_text="Non-diagnostic screening flags 5 categories pending clinician review.",
            positives=["Infiltration", "Effusion", "Atelectasis", "Cardiomegaly", "Consolidation"],
        ).model_copy(
            update={
                "predictions_snapshot": [DiseasePredictionSchema(**i) for i in ctx_five.predictions_snapshot],
                "clinical_context_summary": ctx_five.clinical_context_summary,
                "classification_status": "DISEASE_PREDICTED",
                "operating_profile": ctx_five.operating_profile,
                "operating_profile_label": ctx_five.operating_profile_label,
                "borderline_findings": ctx_five.borderline_findings,
                "final_result_summary": ctx_five.final_result_summary,
                "conclusion_section": ctx_five.conclusion_section,
                "final_result_details": FinalResultDetailsSchema(
                    classification_status=unified_five.classification_status,
                    status_description=unified_five.status_description,
                    operating_profile=unified_five.operating_profile,
                    operating_profile_label=unified_five.operating_profile_label,
                    operating_profile_explanation=unified_five.operating_profile_explanation,
                    flagged_count=unified_five.flagged_count,
                    evaluated_count=unified_five.evaluated_count,
                    flagged_items=unified_five.flagged_items,
                    near_threshold_items=unified_five.near_threshold_items,
                    glossary_items=unified_five.glossary_items,
                ),
            }
        )
        five_bytes, five_pages, five_util = measure_pdf_page_layout(rep_five)
        self._assert_single_a4_page(five_bytes)
        self.assertEqual(five_pages, 1)
        self.assertGreaterEqual(five_util, 0.96)
        self.assertLessEqual(five_util, 0.995)


if __name__ == "__main__":
    unittest.main(verbosity=2)
