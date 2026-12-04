"""Chest X-ray upload, classification, Grad-CAM, and retrieval API endpoints."""

from __future__ import annotations

import uuid
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.repositories.xray_repository import XrayRepository
from app.schemas.xray import XrayAnalysisResponse
from app.services.xray_service import XrayService

router = APIRouter()


def get_xray_service(db: Session = Depends(get_db)) -> XrayService:
    """Dependency provider wiring XrayService with a request-scoped XrayRepository."""
    return XrayService(xray_repository=XrayRepository(db))


@router.post(
    "/analyze",
    response_model=XrayAnalysisResponse,
    summary="Analyze Chest X-Ray Image",
    description=(
        "Validates an uploaded PNG/JPG/JPEG chest X-ray image in memory, runs 14-class "
        "Cura ensemble classification on CPU, optionally generates a Grad-CAM attention "
        "explanation, and persists the analysis metadata and 14 disease predictions to PostgreSQL."
    ),
)
async def analyze_xray(
    file: UploadFile = File(
        ...,
        description="Chest X-ray image file (PNG, JPG, or JPEG; max 10 MB).",
    ),
    include_gradcam: bool = Form(
        default=True,
        description="Whether to generate Grad-CAM model attention heatmaps.",
    ),
    gradcam_architecture: Optional[
        Literal["ensemble", "densenet121", "densenet169", "convnext_tiny"]
    ] = Form(
        default="ensemble",
        description="Target model for Grad-CAM ('ensemble' or an individual model).",
    ),
    gradcam_disease: Optional[str] = Form(
        default=None,
        description=(
            "Optional disease name from the 14 Cura classes. When omitted, selects the "
            "highest-probability finding that crossed its threshold (if any)."
        ),
    ),
    xray_service: XrayService = Depends(get_xray_service),
) -> XrayAnalysisResponse:
    """Upload, analyze, and persist a chest X-ray analysis."""
    return await xray_service.analyze_xray(
        upload_file=file,
        include_gradcam=include_gradcam,
        gradcam_architecture=gradcam_architecture,
        gradcam_disease=gradcam_disease,
    )


@router.get(
    "/{analysis_id}",
    response_model=XrayAnalysisResponse,
    summary="Get Persisted Chest X-Ray Analysis",
    description=(
        "Retrieves a persisted chest X-ray analysis record, its 14 disease predictions, "
        "and Grad-CAM metadata by analysis UUID."
    ),
)
def get_xray_analysis(
    analysis_id: uuid.UUID,
    xray_service: XrayService = Depends(get_xray_service),
) -> XrayAnalysisResponse:
    """Retrieve a persisted chest X-ray analysis by ID."""
    return xray_service.get_analysis_by_id(analysis_id)
