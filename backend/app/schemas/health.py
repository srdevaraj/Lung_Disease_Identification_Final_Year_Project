"""Pydantic response schemas for root application info and health checks."""

from __future__ import annotations

from pydantic import BaseModel


class RootInfoResponse(BaseModel):
    """Basic application metadata returned at the root endpoint."""

    app_name: str
    status: str
    api_version: str
    app_version: str
    docs_url: str
    health_url: str


class ExecutionConfigStatus(BaseModel):
    """Runtime compute execution configuration (CPU-only)."""

    device: str
    cuda_available: bool
    cpu_only: bool


class CuraModelStatus(BaseModel):
    """Lazy initialization status for the Cura chest X-ray ensemble."""

    loading_strategy: str
    initialized: bool
    loaded_architectures: list[str]
    configured_architectures: list[str]
    weights_available: bool


class AIModelsStatus(BaseModel):
    """Status summary for configured AI models."""

    cura: CuraModelStatus


class HealthResponse(BaseModel):
    """Structured health check response for `/api/v1/health`."""

    app_name: str
    status: str
    api_version: str
    app_version: str
    execution: ExecutionConfigStatus
    ai_models: AIModelsStatus
