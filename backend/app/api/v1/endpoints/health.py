"""Health check API endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.schemas.health import HealthResponse
from app.services.health_service import HealthService

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application Health Check",
    description=(
        "Returns application status, API version, CPU-only execution configuration, "
        "and lazy AI model initialization status without triggering weight loading."
    ),
)
def health_check() -> HealthResponse:
    """Return service health and lazy AI initialization status."""
    return HealthService().get_health_status()
