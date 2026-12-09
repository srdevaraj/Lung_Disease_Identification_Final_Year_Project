"""Chest X-ray upload, classification, Grad-CAM, history, and retrieval API endpoints."""

from __future__ import annotations

import uuid
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.session import get_db
from app.models.user import User
from app.repositories.xray_repository import XrayRepository
from app.schemas.xray import XrayAnalysisResponse, XrayHistoryResponse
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
        "Authenticated endpoint that validates an uploaded PNG/JPG/JPEG chest X-ray "
        "in memory, runs 14-class Cura ensemble classification on CPU, optionally generates "
        "a Grad-CAM attention explanation, and persists the analysis for the current user."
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
    operating_profile: Optional[
        Literal["official_baseline", "validated_screening_v1"]
    ] = Form(
        default="official_baseline",
        description=(
            "Decision-threshold operating profile ('official_baseline' or "
            "'validated_screening_v1'). Official baseline preserves ensemble_thresholds.json."
        ),
    ),
    current_user: User = Depends(get_current_user),
    xray_service: XrayService = Depends(get_xray_service),
) -> XrayAnalysisResponse:
    """Upload, analyze, and persist a chest X-ray analysis for the authenticated user."""
    return await xray_service.analyze_xray(
        upload_file=file,
        user_id=current_user.id,
        include_gradcam=include_gradcam,
        gradcam_architecture=gradcam_architecture,
        gradcam_disease=gradcam_disease,
        operating_profile=operating_profile,
    )


@router.get(
    "/history",
    response_model=XrayHistoryResponse,
    summary="List Authenticated User's X-Ray Analysis History",
    description=(
        "Returns paginated chest X-ray analyses belonging to the authenticated user, "
        "sorted newest-first without image bytes or Base64 heatmaps."
    ),
)
def list_xray_history(
    page: int = Query(default=1, ge=1, description="1-based page number."),
    page_size: int = Query(
        default=10,
        ge=1,
        le=50,
        description="Number of records per page (1 to 50).",
    ),
    current_user: User = Depends(get_current_user),
    xray_service: XrayService = Depends(get_xray_service),
) -> XrayHistoryResponse:
    """Retrieve paginated analysis history for the authenticated user."""
    return xray_service.list_user_history(
        user_id=current_user.id,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/{analysis_id}",
    response_model=XrayAnalysisResponse,
    summary="Get Persisted Chest X-Ray Analysis",
    description=(
        "Retrieves a persisted chest X-ray analysis record, its 14 disease predictions, "
        "and Grad-CAM metadata by analysis UUID if owned by the authenticated user."
    ),
)
def get_xray_analysis(
    analysis_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    xray_service: XrayService = Depends(get_xray_service),
) -> XrayAnalysisResponse:
    """Retrieve a persisted chest X-ray analysis owned by the authenticated user."""
    return xray_service.get_analysis_by_id(
        analysis_id=analysis_id,
        user_id=current_user.id,
    )
