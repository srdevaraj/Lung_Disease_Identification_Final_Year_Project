"""Service layer for application info and non-intrusive health checks."""

from __future__ import annotations

import torch

from app.core.config import Settings, get_settings
from app.schemas.health import (
    AIModelsStatus,
    CuraModelStatus,
    ExecutionConfigStatus,
    HealthResponse,
    RootInfoResponse,
)
from app.services.ai.model_loader import CuraModelLoader


class HealthService:
    """Provides application metadata and lazy AI initialization status."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def get_root_info(self) -> RootInfoResponse:
        """Return basic public application information."""
        return RootInfoResponse(
            app_name=self._settings.app_name,
            status="running",
            api_version=self._settings.api_version,
            app_version=self._settings.app_version,
            docs_url="/docs",
            health_url=f"{self._settings.api_v1_prefix}/health",
        )

    def get_health_status(self) -> HealthResponse:
        """Return health, CPU execution config, and lazy model status without loading weights."""
        cuda_available = bool(torch.cuda.is_available())
        cura_status = CuraModelLoader.get_status(settings=self._settings)

        return HealthResponse(
            app_name=self._settings.app_name,
            status="healthy",
            api_version=self._settings.api_version,
            app_version=self._settings.app_version,
            execution=ExecutionConfigStatus(
                device=self._settings.device,
                cuda_available=cuda_available,
                cpu_only=self._settings.device == "cpu" and not cuda_available,
            ),
            ai_models=AIModelsStatus(
                cura=CuraModelStatus(
                    loading_strategy=str(cura_status["loading_strategy"]),
                    initialized=bool(cura_status["initialized"]),
                    loaded_architectures=list(cura_status["loaded_architectures"]),
                    configured_architectures=list(cura_status["configured_architectures"]),
                    weights_available=bool(cura_status["weights_available"]),
                )
            ),
        )
