"""PostgreSQL database, Alembic migration, repository, and rollback tests."""

from __future__ import annotations

import sys
import unittest
import uuid
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.exceptions import DatabaseError  # noqa: E402
from app.core.security import get_current_user  # noqa: E402
from app.db.database import get_engine, get_session_factory, reset_db_cache  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models.prediction import Prediction  # noqa: E402
from app.models.user import User  # noqa: E402
from app.models.xray_analysis import XrayAnalysis  # noqa: E402
from app.repositories.xray_repository import XrayRepository  # noqa: E402
from tests.test_xray import DISEASES, THRESHOLDS, _make_image_bytes  # noqa: E402


class TestPostgreSQLIntegration(unittest.TestCase):
    """Integration tests verifying PostgreSQL persistence, Alembic schema, and error handling."""

    def setUp(self) -> None:
        self._created_ids: list[uuid.UUID] = []
        self.engine = get_engine()
        self.session_factory = get_session_factory()

    def tearDown(self) -> None:
        if self._created_ids:
            with self.session_factory() as db:
                for analysis_id in self._created_ids:
                    row = db.get(XrayAnalysis, analysis_id)
                    if row is not None:
                        db.delete(row)
                db.commit()

    def _build_sample_analysis(
        self, analysis_id: uuid.UUID | None = None
    ) -> tuple[XrayAnalysis, list[Prediction]]:
        aid = analysis_id or uuid.uuid4()
        analysis = XrayAnalysis(
            id=aid,
            original_filename="test_sample.png",
            image_format="PNG",
            image_width=224,
            image_height=224,
            image_size_bytes=4096,
            analysis_status="completed",
            model_name="Cura Chest X-ray Ensemble (DenseNet121 + DenseNet169 + ConvNeXt-Tiny)",
            ensemble_type="simple_average",
            architectures=["densenet121", "densenet169", "convnext_tiny"],
            device="cpu",
            inference_time_ms=250.5,
            any_threshold_crossed=True,
            positive_findings=["Effusion"],
            summary_message="1 finding(s) crossed the configured thresholds: Effusion.",
            gradcam_requested=True,
            gradcam_generated=True,
            gradcam_disease="Effusion",
            gradcam_granularity="ensemble",
            gradcam_architectures=["densenet121", "densenet169", "convnext_tiny"],
            gradcam_target_layers={
                "densenet121": "features.denseblock4",
                "densenet169": "features.denseblock4",
                "convnext_tiny": "features.7",
            },
            gradcam_colormap="COLORMAP_JET",
            gradcam_processing_time_ms=1100.0,
            gradcam_reason=None,
        )
        predictions = [
            Prediction(
                disease_name=disease,
                prediction_score=0.72 if disease == "Effusion" else 0.18,
                threshold=THRESHOLDS[disease],
                predicted=(disease == "Effusion"),
                status="above_threshold" if disease == "Effusion" else "below_threshold",
                model_scores={
                    "densenet121": 0.70 if disease == "Effusion" else 0.16,
                    "densenet169": 0.72 if disease == "Effusion" else 0.18,
                    "convnext_tiny": 0.74 if disease == "Effusion" else 0.20,
                },
            )
            for disease in DISEASES
        ]
        return analysis, predictions

    def test_database_connection_and_alembic_head_applied(self) -> None:
        with self.session_factory() as db:
            repo = XrayRepository(db)
            self.assertTrue(repo.ping())

        inspector = inspect(self.engine)
        tables = set(inspector.get_table_names())
        self.assertIn("users", tables)
        self.assertIn("xray_analyses", tables)
        self.assertIn("predictions", tables)
        self.assertIn("alembic_version", tables)

        analysis_cols = {col["name"] for col in inspector.get_columns("xray_analyses")}
        self.assertIn("user_id", analysis_cols)
        pred_cols = {col["name"] for col in inspector.get_columns("predictions")}
        self.assertIn("model_scores", pred_cols)
        for forbidden in ("image_bytes", "raw_bytes", "heatmap_png_bytes", "overlay_png_bytes"):
            self.assertNotIn(forbidden, analysis_cols)

        alembic_cfg = Config(str(BACKEND_DIR / "alembic.ini"))
        alembic_cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
        script_dir = ScriptDirectory.from_config(alembic_cfg)
        head_rev = script_dir.get_current_head()

        with self.engine.connect() as conn:
            current_rev = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        self.assertEqual(current_rev, head_rev)

    def test_create_and_retrieve_analysis_with_all_14_predictions(self) -> None:
        analysis, predictions = self._build_sample_analysis()
        self._created_ids.append(analysis.id)

        with self.session_factory() as db:
            repo = XrayRepository(db)
            saved = repo.create_analysis(analysis, predictions)
            self.assertEqual(saved.id, analysis.id)
            self.assertIsNotNone(saved.created_at)
            self.assertEqual(len(saved.predictions), 14)

        with self.session_factory() as db:
            repo = XrayRepository(db)
            fetched = repo.get_analysis_by_id(analysis.id)
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertEqual(fetched.id, analysis.id)
            self.assertEqual(fetched.device, "cpu")
            self.assertEqual(fetched.inference_time_ms, 250.5)
            self.assertEqual(fetched.gradcam_disease, "Effusion")
            self.assertEqual([p.disease_name for p in fetched.predictions], DISEASES)
            self.assertEqual(len(fetched.predictions), 14)
            for pred in fetched.predictions:
                self.assertIsNotNone(pred.model_scores)
                assert pred.model_scores is not None
                self.assertEqual(
                    set(pred.model_scores.keys()),
                    {"densenet121", "densenet169", "convnext_tiny"},
                )

        # Verify legacy records with model_scores=None remain readable
        legacy_analysis, legacy_preds = self._build_sample_analysis()
        for lp in legacy_preds:
            lp.model_scores = None
        self._created_ids.append(legacy_analysis.id)
        with self.session_factory() as db:
            repo = XrayRepository(db)
            repo.create_analysis(legacy_analysis, legacy_preds)
        with self.session_factory() as db:
            repo = XrayRepository(db)
            fetched_legacy = repo.get_analysis_by_id(legacy_analysis.id)
            self.assertIsNotNone(fetched_legacy)
            assert fetched_legacy is not None
            for lp in fetched_legacy.predictions:
                self.assertIsNone(lp.model_scores)

    def test_transaction_rollback_on_duplicate_disease_failure(self) -> None:
        aid = uuid.uuid4()
        analysis, predictions = self._build_sample_analysis(analysis_id=aid)
        predictions.append(
            Prediction(
                disease_name=DISEASES[0],
                prediction_score=0.5,
                threshold=THRESHOLDS[DISEASES[0]],
                predicted=False,
                status="below_threshold",
            )
        )

        with self.session_factory() as db:
            repo = XrayRepository(db)
            with self.assertRaises(DatabaseError):
                repo.create_analysis(analysis, predictions)

        with self.session_factory() as db:
            repo = XrayRepository(db)
            self.assertIsNone(repo.get_analysis_by_id(aid))

    def test_database_unavailable_handling_in_repository_and_api(self) -> None:
        bad_url = "postgresql+psycopg://postgres:wrong_pw@127.0.0.1:59999/nonexistent"
        try:
            bad_factory = get_session_factory(bad_url)
            with bad_factory() as db:
                repo = XrayRepository(db)
                with self.assertRaises(DatabaseError):
                    repo.ping()
        finally:
            reset_db_cache()

        from app.db.session import get_db

        app = create_app()
        stub_user = User(
            id=uuid.uuid4(),
            full_name="Stub User",
            email="stub@example.com",
            hashed_password="$argon2id$stub_not_used",
            is_active=True,
        )

        def _broken_db():
            raise DatabaseError("Connection refused to postgresql://postgres:secret@host/db")
            yield  # pragma: no cover

        app.dependency_overrides[get_current_user] = lambda: stub_user
        app.dependency_overrides[get_db] = _broken_db
        png_bytes = _make_image_bytes("PNG")
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.png", png_bytes, "image/png")},
            )
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json(), {"detail": "Database service is temporarily unavailable."})
        self.assertNotIn("secret", resp.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
