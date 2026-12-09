"""Protected API endpoints for generating, retrieving, and exporting preliminary radiology draft reports."""

from __future__ import annotations

import uuid
from typing import Literal, Optional

from fastapi import APIRouter, Body, Depends, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.session import get_db
from app.models.user import User
from app.repositories.report_repository import ReportRepository
from app.repositories.xray_repository import XrayRepository
from app.schemas.report import (
    AnalysisReportsResponse,
    ReportGenerateRequest,
    ReportResponse,
)
from app.services.report_service import ReportService
from app.utils.report_export import export_report_pdf, export_report_text

router = APIRouter()


def get_report_service(db: Session = Depends(get_db)) -> ReportService:
    """Dependency provider wiring ReportService with request-scoped repositories."""
    return ReportService(
        report_repository=ReportRepository(db),
        xray_repository=XrayRepository(db),
    )


@router.post(
    "/generate/{analysis_id}",
    response_model=ReportResponse,
    summary="Generate Preliminary Radiology Draft Report",
    description=(
        "Authenticated endpoint that constructs deterministic clinical context from a "
        "user-owned Cura X-ray analysis, generates a constrained non-diagnostic draft via "
        "the local CPU LLM with structural grounding validation and deterministic fallback, "
        "and persists the report in PostgreSQL."
    ),
)
def generate_report(
    analysis_id: uuid.UUID,
    payload: Optional[ReportGenerateRequest] = Body(default=None),
    current_user: User = Depends(get_current_user),
    report_service: ReportService = Depends(get_report_service),
) -> ReportResponse:
    """Generate and persist a preliminary radiology draft report for `analysis_id`."""
    force_regenerate = payload.force_regenerate if payload is not None else True
    quality_warnings = payload.quality_warnings if payload is not None else []
    return report_service.generate_report(
        analysis_id=analysis_id,
        user_id=current_user.id,
        force_regenerate=force_regenerate,
        quality_warnings=quality_warnings,
    )


@router.get(
    "/analysis/{analysis_id}",
    response_model=ReportResponse,
    summary="Get Latest Report for X-Ray Analysis",
    description=(
        "Retrieve the most recently generated preliminary draft report for a user-owned "
        "X-ray analysis."
    ),
)
def get_latest_report_for_analysis(
    analysis_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    report_service: ReportService = Depends(get_report_service),
) -> ReportResponse:
    """Return the latest persisted report linked to `analysis_id` for the current user."""
    return report_service.get_latest_report_for_analysis(
        analysis_id=analysis_id,
        user_id=current_user.id,
    )


@router.get(
    "/analysis/{analysis_id}/history",
    response_model=AnalysisReportsResponse,
    summary="List Reports for X-Ray Analysis",
    description="List all persisted draft reports linked to a user-owned X-ray analysis.",
)
def list_reports_for_analysis(
    analysis_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    report_service: ReportService = Depends(get_report_service),
) -> AnalysisReportsResponse:
    """Return report metadata history for `analysis_id` belonging to the current user."""
    return report_service.list_reports_for_analysis(
        analysis_id=analysis_id,
        user_id=current_user.id,
    )


@router.get(
    "/{report_id}",
    response_model=ReportResponse,
    summary="Get Generated Report by ID",
    description="Retrieve a specific persisted radiology draft report owned by the authenticated user.",
)
def get_report_by_id(
    report_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    report_service: ReportService = Depends(get_report_service),
) -> ReportResponse:
    """Return a persisted report owned by `current_user`."""
    return report_service.get_report(
        report_id=report_id,
        user_id=current_user.id,
    )


@router.get(
    "/{report_id}/export",
    summary="Export Generated Report (PDF or TXT)",
    description=(
        "Download a user-owned preliminary radiology draft report formatted as PDF or plain text."
    ),
)
def export_report(
    report_id: uuid.UUID,
    format: Literal["pdf", "txt"] = Query(
        default="pdf",
        description="Export format ('pdf' or 'txt').",
    ),
    current_user: User = Depends(get_current_user),
    report_service: ReportService = Depends(get_report_service),
) -> Response:
    """Export a persisted report as a downloadable PDF or UTF-8 TXT file."""
    report = report_service.get_report(
        report_id=report_id,
        user_id=current_user.id,
    )
    if format == "txt":
        content = export_report_text(report)
        media_type = "text/plain; charset=utf-8"
        filename = f"radiology-draft-{report.report_id}.txt"
    else:
        content = export_report_pdf(report)
        media_type = "application/pdf"
        filename = f"radiology-draft-{report.report_id}.pdf"

    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )
