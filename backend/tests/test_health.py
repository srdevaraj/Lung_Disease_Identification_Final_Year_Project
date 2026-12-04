"""Tests for FastAPI root, health, OpenAPI/Swagger UI, and lazy model loading."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import create_app  # noqa: E402
from app.services.ai.model_loader import CuraModelLoader  # noqa: E402


class TestHealthAndAppFoundation(unittest.TestCase):
    """Verify FastAPI foundation endpoints, Swagger UI, and lazy AI loading."""

    def setUp(self) -> None:
        CuraModelLoader.clear_cache()
        self.app = create_app()

    def test_root_endpoint_returns_app_info(self) -> None:
        with TestClient(self.app) as client:
            response = client.get("/")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["app_name"], "Chest X-Ray GenAI System")
        self.assertEqual(payload["status"], "running")
        self.assertEqual(payload["api_version"], "v1")
        self.assertEqual(payload["docs_url"], "/docs")
        self.assertEqual(payload["health_url"], "/api/v1/health")

    def test_health_endpoint_cpu_and_lazy_model_status(self) -> None:
        with TestClient(self.app) as client:
            response = client.get("/api/v1/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()

        self.assertEqual(payload["app_name"], "Chest X-Ray GenAI System")
        self.assertEqual(payload["status"], "healthy")
        self.assertEqual(payload["api_version"], "v1")

        self.assertEqual(payload["execution"]["device"], "cpu")
        self.assertFalse(payload["execution"]["cuda_available"])
        self.assertTrue(payload["execution"]["cpu_only"])

        cura = payload["ai_models"]["cura"]
        self.assertEqual(cura["loading_strategy"], "lazy")
        self.assertFalse(cura["initialized"])
        self.assertEqual(cura["loaded_architectures"], [])
        self.assertEqual(
            cura["configured_architectures"],
            ["densenet121", "densenet169", "convnext_tiny"],
        )
        self.assertTrue(cura["weights_available"])

        # Confirm model weights were not loaded into memory.
        self.assertEqual(len(CuraModelLoader._cache), 0)

        # Confirm no internal filesystem paths or secrets leak into response.
        serialized = json.dumps(payload)
        self.assertNotIn("C:\\", serialized)
        self.assertNotIn("models/cura", serialized)
        self.assertNotIn("SECRET_KEY", serialized)

    def test_swagger_ui_and_openapi_schema_available(self) -> None:
        with TestClient(self.app) as client:
            docs_resp = client.get("/docs")
            openapi_resp = client.get("/openapi.json")

        self.assertEqual(docs_resp.status_code, 200)
        self.assertIn("Swagger UI", docs_resp.text)

        self.assertEqual(openapi_resp.status_code, 200)
        schema = openapi_resp.json()
        self.assertIn("/", schema["paths"])
        self.assertIn("/api/v1/health", schema["paths"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
