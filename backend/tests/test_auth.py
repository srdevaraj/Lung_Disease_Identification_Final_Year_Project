"""Comprehensive authentication, JWT security, user ownership, and history tests."""

from __future__ import annotations

import sys
import unittest
import uuid
from datetime import timedelta
from pathlib import Path

import jwt
from fastapi.testclient import TestClient
from sqlalchemy import delete

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.v1.endpoints.xray import get_xray_service  # noqa: E402
from app.core.config import Settings, get_settings  # noqa: E402
from app.core.security import create_access_token, verify_password  # noqa: E402
from app.db.database import get_session_factory  # noqa: E402
from app.db.session import get_db  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models.user import User  # noqa: E402
from app.models.xray_analysis import XrayAnalysis  # noqa: E402
from app.repositories.user_repository import UserRepository  # noqa: E402
from app.repositories.xray_repository import XrayRepository  # noqa: E402
from app.services.xray_service import XrayService  # noqa: E402
from tests.test_xray import (  # noqa: E402
    _StubLocalizationService,
    _StubPredictionService,
    _make_image_bytes,
)


class TestAuthAndOwnership(unittest.TestCase):
    """Tests covering /auth/* endpoints, JWT validation, and X-ray ownership/history."""

    def setUp(self) -> None:
        self.session_factory = get_session_factory()
        self._created_user_ids: list[uuid.UUID] = []
        self._created_analysis_ids: list[uuid.UUID] = []

    def tearDown(self) -> None:
        with self.session_factory() as db:
            if self._created_analysis_ids:
                db.execute(
                    delete(XrayAnalysis).where(XrayAnalysis.id.in_(self._created_analysis_ids))
                )
            if self._created_user_ids:
                db.execute(delete(User).where(User.id.in_(self._created_user_ids)))
            db.commit()

    def _register_user(
        self,
        client: TestClient,
        full_name: str = "Dr. Alice",
        email: str | None = None,
        password: str = "StrongPass123",
    ) -> dict:
        target_email = email or f"user_{uuid.uuid4().hex[:8]}@example.com"
        resp = client.post(
            "/api/v1/auth/register",
            json={"full_name": full_name, "email": target_email, "password": password},
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        data = resp.json()
        self._created_user_ids.append(uuid.UUID(data["id"]))
        return data

    def _login_user(self, client: TestClient, email: str, password: str) -> str:
        resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()["access_token"]

    def _build_fast_xray_app(self):
        """Build FastAPI app using real PostgreSQL User/Xray repositories and stub AI."""
        app = create_app()
        settings = get_settings()

        def _fast_xray_service(db=None):
            # Fallback not called directly; FastAPI injects db via inner closure.
            return XrayService(xray_repository=XrayRepository(db), settings=settings)

        from fastapi import Depends

        def _override_xray_service(db=Depends(get_db)) -> XrayService:
            return XrayService(
                xray_repository=XrayRepository(db),
                prediction_service=_StubPredictionService(positive_disease="Effusion"),
                localization_service=_StubLocalizationService(),
                settings=settings,
            )

        app.dependency_overrides[get_xray_service] = _override_xray_service
        return app

    # ------------------------------------------------------------------
    # Registration tests
    # ------------------------------------------------------------------

    def test_register_success_normalization_argon2_hash_and_no_hash_exposed(self) -> None:
        app = create_app()
        raw_email = f"  Dr.Normalize_{uuid.uuid4().hex[:6]}@Hospital.ORG  "
        expected_email = raw_email.strip().lower()
        password = "SecurePassword99"

        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "  Dr.   Normalize  ",
                    "email": raw_email,
                    "password": password,
                },
            )

        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self._created_user_ids.append(uuid.UUID(data["id"]))

        self.assertEqual(data["full_name"], "Dr. Normalize")
        self.assertEqual(data["email"], expected_email)
        self.assertTrue(data["is_active"])
        self.assertNotIn("hashed_password", data)
        self.assertNotIn("password", data)

        with self.session_factory() as db:
            stored = UserRepository(db).get_by_email(expected_email)
            self.assertIsNotNone(stored)
            assert stored is not None
            self.assertTrue(stored.hashed_password.startswith("$argon2"))
            self.assertNotEqual(stored.hashed_password, password)
            self.assertTrue(verify_password(password, stored.hashed_password))

    def test_register_duplicate_email_case_insensitive_rejected_409(self) -> None:
        app = create_app()
        unique = uuid.uuid4().hex[:8]
        with TestClient(app) as client:
            self._register_user(client, email=f"dup_{unique}@example.com")
            dup_resp = client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Duplicate User",
                    "email": f"  DUP_{unique}@EXAMPLE.COM  ",
                    "password": "AnotherPass123",
                },
            )
        self.assertEqual(dup_resp.status_code, 409)

    def test_register_invalid_email_and_weak_passwords_rejected(self) -> None:
        app = create_app()
        with TestClient(app) as client:
            bad_email = client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Test User",
                    "email": "not-an-email",
                    "password": "StrongPass123",
                },
            )
            short_pw = client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Test User",
                    "email": f"weak1_{uuid.uuid4().hex[:6]}@example.com",
                    "password": "Ab1",
                },
            )
            no_digit_pw = client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Test User",
                    "email": f"weak2_{uuid.uuid4().hex[:6]}@example.com",
                    "password": "OnlyLettersPassword",
                },
            )
            no_letter_pw = client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Test User",
                    "email": f"weak3_{uuid.uuid4().hex[:6]}@example.com",
                    "password": "1234567890",
                },
            )
        self.assertEqual(bad_email.status_code, 422)
        self.assertEqual(short_pw.status_code, 422)
        self.assertEqual(no_digit_pw.status_code, 422)
        self.assertEqual(no_letter_pw.status_code, 422)

    # ------------------------------------------------------------------
    # Login & JWT tests
    # ------------------------------------------------------------------

    def test_login_success_and_generic_401_for_unknown_email_or_wrong_password(self) -> None:
        app = create_app()
        email = f"login_{uuid.uuid4().hex[:8]}@example.com"
        with TestClient(app) as client:
            user = self._register_user(client, email=email, password="CorrectPass123")

            ok_resp = client.post(
                "/api/v1/auth/login",
                json={"email": f"  {email.upper()}  ", "password": "CorrectPass123"},
            )
            self.assertEqual(ok_resp.status_code, 200)
            token_data = ok_resp.json()
            self.assertEqual(token_data["token_type"], "bearer")
            self.assertGreater(token_data["expires_in"], 0)
            self.assertIn("expires_at", token_data)

            # Verify JWT payload claims
            s = get_settings()
            claims = jwt.decode(
                token_data["access_token"],
                s.jwt_secret_key,
                algorithms=[s.jwt_algorithm],
                options={"require": ["sub", "iat", "exp"]},
            )
            self.assertEqual(claims["sub"], user["id"])

            wrong_pw = client.post(
                "/api/v1/auth/login",
                json={"email": email, "password": "WrongPassword99"},
            )
            unknown_email = client.post(
                "/api/v1/auth/login",
                json={"email": "missing_user@example.com", "password": "CorrectPass123"},
            )

        self.assertEqual(wrong_pw.status_code, 401)
        self.assertEqual(unknown_email.status_code, 401)
        self.assertEqual(wrong_pw.json()["detail"], unknown_email.json()["detail"])

    def test_inactive_user_rejected_on_login_and_me(self) -> None:
        app = create_app()
        email = f"inactive_{uuid.uuid4().hex[:8]}@example.com"
        with TestClient(app) as client:
            user = self._register_user(client, email=email, password="ActivePass123")
            token = self._login_user(client, email=email, password="ActivePass123")

            with self.session_factory() as db:
                db_user = db.get(User, uuid.UUID(user["id"]))
                assert db_user is not None
                db_user.is_active = False
                db.commit()

            login_resp = client.post(
                "/api/v1/auth/login",
                json={"email": email, "password": "ActivePass123"},
            )
            me_resp = client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )

        self.assertEqual(login_resp.status_code, 401)
        self.assertEqual(me_resp.status_code, 401)

    def test_me_endpoint_valid_missing_invalid_signature_and_expired_tokens(self) -> None:
        app = create_app()
        email = f"profile_{uuid.uuid4().hex[:8]}@example.com"
        with TestClient(app) as client:
            user = self._register_user(client, full_name="Profile User", email=email)
            token = self._login_user(client, email=email, password="StrongPass123")

            ok_me = client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )
            missing = client.get("/api/v1/auth/me")
            malformed = client.get(
                "/api/v1/auth/me",
                headers={"Authorization": "Bearer not.a.jwt"},
            )

            bad_sig_settings = Settings(
                device="cpu",
                cura_model_dir=Path("models/cura"),
                cura_config_path=Path("models/cura/config.json"),
                cura_thresholds_path=Path("models/cura/ensemble_thresholds.json"),
                jwt_secret_key="completely_different_wrong_secret_key_32bytes!",
                jwt_algorithm="HS256",
            )
            wrong_sig_token, _, _ = create_access_token(
                subject=user["id"],
                settings=bad_sig_settings,
            )
            wrong_sig = client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {wrong_sig_token}"},
            )

            expired_token, _, _ = create_access_token(
                subject=user["id"],
                settings=get_settings(),
                expires_delta=timedelta(seconds=-10),
            )
            expired = client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {expired_token}"},
            )

        self.assertEqual(ok_me.status_code, 200)
        me_data = ok_me.json()
        self.assertEqual(me_data["id"], user["id"])
        self.assertEqual(me_data["email"], email)
        self.assertNotIn("hashed_password", me_data)

        self.assertEqual(missing.status_code, 401)
        self.assertEqual(malformed.status_code, 401)
        self.assertEqual(wrong_sig.status_code, 401)
        self.assertEqual(expired.status_code, 401)

    # ------------------------------------------------------------------
    # X-ray Ownership & History Pagination tests
    # ------------------------------------------------------------------

    def test_unauthenticated_xray_endpoints_rejected_401(self) -> None:
        app = self._build_fast_xray_app()
        png_bytes = _make_image_bytes("PNG")
        random_id = uuid.uuid4()
        with TestClient(app) as client:
            r_analyze = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("scan.png", png_bytes, "image/png")},
            )
            r_get = client.get(f"/api/v1/xray/{random_id}")
            r_hist = client.get("/api/v1/xray/history")

        self.assertEqual(r_analyze.status_code, 401)
        self.assertEqual(r_get.status_code, 401)
        self.assertEqual(r_hist.status_code, 401)

    def test_xray_ownership_isolation_and_history_pagination(self) -> None:
        app = self._build_fast_xray_app()
        png_bytes = _make_image_bytes("PNG")

        email_a = f"usera_{uuid.uuid4().hex[:8]}@example.com"
        email_b = f"userb_{uuid.uuid4().hex[:8]}@example.com"

        with TestClient(app) as client:
            user_a = self._register_user(client, full_name="User A", email=email_a)
            user_b = self._register_user(client, full_name="User B", email=email_b)
            headers_a = {"Authorization": f"Bearer {self._login_user(client, email_a, 'StrongPass123')}"}
            headers_b = {"Authorization": f"Bearer {self._login_user(client, email_b, 'StrongPass123')}"}

            # User A uploads 3 analyses; User B uploads 1 analysis.
            a_ids: list[str] = []
            for idx in range(3):
                resp = client.post(
                    "/api/v1/xray/analyze",
                    files={"file": (f"a_scan_{idx}.png", png_bytes, "image/png")},
                    headers=headers_a,
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["user_id"], user_a["id"])
                a_ids.append(body["analysis_id"])
                self._created_analysis_ids.append(uuid.UUID(body["analysis_id"]))

            resp_b = client.post(
                "/api/v1/xray/analyze",
                files={"file": ("b_scan.png", png_bytes, "image/png")},
                headers=headers_b,
            )
            self.assertEqual(resp_b.status_code, 200)
            b_id = resp_b.json()["analysis_id"]
            self._created_analysis_ids.append(uuid.UUID(b_id))

            # User A can retrieve own analysis; User B gets 404.
            own_get = client.get(f"/api/v1/xray/{a_ids[0]}", headers=headers_a)
            cross_get = client.get(f"/api/v1/xray/{a_ids[0]}", headers=headers_b)
            self.assertEqual(own_get.status_code, 200)
            self.assertEqual(cross_get.status_code, 404)

            # History for User A: 3 items, newest first, paginated.
            hist_p1 = client.get("/api/v1/xray/history?page=1&page_size=2", headers=headers_a)
            hist_p2 = client.get("/api/v1/xray/history?page=2&page_size=2", headers=headers_a)
            hist_b = client.get("/api/v1/xray/history?page=1&page_size=10", headers=headers_b)
            bad_page = client.get("/api/v1/xray/history?page=0", headers=headers_a)
            bad_size = client.get("/api/v1/xray/history?page_size=100", headers=headers_a)

        self.assertEqual(hist_p1.status_code, 200)
        p1 = hist_p1.json()
        self.assertEqual(p1["page"], 1)
        self.assertEqual(p1["page_size"], 2)
        self.assertEqual(p1["total_items"], 3)
        self.assertEqual(p1["total_pages"], 2)
        self.assertEqual(len(p1["items"]), 2)
        # Newest first -> a_ids[2], then a_ids[1]
        self.assertEqual(p1["items"][0]["analysis_id"], a_ids[2])
        self.assertEqual(p1["items"][1]["analysis_id"], a_ids[1])
        # No Base64 heatmaps or image bytes in history items
        self.assertNotIn("heatmap_png_base64", p1["items"][0])
        self.assertNotIn("overlay_png_base64", p1["items"][0])
        self.assertEqual(len(p1["items"][0]["predictions"]), 14)

        self.assertEqual(hist_p2.status_code, 200)
        p2 = hist_p2.json()
        self.assertEqual(len(p2["items"]), 1)
        self.assertEqual(p2["items"][0]["analysis_id"], a_ids[0])

        self.assertEqual(hist_b.status_code, 200)
        hb = hist_b.json()
        self.assertEqual(hb["total_items"], 1)
        self.assertEqual(hb["items"][0]["analysis_id"], b_id)

        self.assertEqual(bad_page.status_code, 422)
        self.assertEqual(bad_size.status_code, 422)

    def test_swagger_includes_bearer_auth_scheme(self) -> None:
        app = create_app()
        with TestClient(app) as client:
            oas = client.get("/openapi.json").json()
        schemes = oas.get("components", {}).get("securitySchemes", {})
        self.assertIn("BearerAuth", schemes)
        self.assertEqual(schemes["BearerAuth"]["type"], "http")
        self.assertEqual(schemes["BearerAuth"]["scheme"], "bearer")


if __name__ == "__main__":
    unittest.main(verbosity=2)
