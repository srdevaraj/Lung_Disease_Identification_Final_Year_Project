"""Chest X-ray upload, classification, and Grad-CAM API endpoints."""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.schemas.xray import XrayAnalysisResponse
from app.services.xray_service import XrayService

router = APIRouter()


def get_xray_service() -> XrayService:
    """Dependency provider for XrayService."""
    return XrayService()


@router.post(
    "/analyze",
    response_model=XrayAnalysisResponse,
    summary="Analyze Chest X-Ray Image",
    description=(
        "Validates an uploaded PNG/JPG/JPEG chest X-ray image in memory, runs 14-class "
        "Cura ensemble classification on CPU, and optionally generates an individual or "
        "ensemble Grad-CAM attention explanation."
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
    """Upload and analyze a chest X-ray image."""
    return await xray_service.analyze_xray(
        upload_file=file,
        include_gradcam=include_gradcam,
        gradcam_architecture=gradcam_architecture,
        gradcam_disease=gradcam_disease,
    )
