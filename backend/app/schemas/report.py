"""Pydantic v2 schemas for AI-assisted preliminary radiology draft reports."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.schemas.xray import DiseasePredictionSchema, FinalResultDetailsSchema


class ReportGenerateRequest(BaseModel):
    """Optional request parameters when generating a radiology draft report."""

    force_regenerate: bool = Field(
        default=True,
        description=(
            "When True, generates and stores a fresh draft report; when False, "
            "returns the latest existing draft for the analysis if present."
        ),
    )
    quality_warnings: list[str] = Field(
        default_factory=list,
        description=(
            "Optional upload preprocessing quality/polarity notices carried from live analysis "
            "so the generated report Conclusion matches the Analysis Results screen."
        ),
    )


class ReportResponse(BaseModel):
    """Complete persisted AI-assisted preliminary radiology draft report."""

    report_id: uuid.UUID
    analysis_id: uuid.UUID
    user_id: Optional[uuid.UUID] = None
    report_title: str
    report_status: Literal["generated", "fallback"]
    generation_mode: Literal["llm_assisted", "deterministic_fallback"]
    model_name: str
    clinical_context_summary: str
    findings_section: str
    impression_section: str
    positive_findings: list[str]
    predictions_snapshot: list[DiseasePredictionSchema]
    gradcam_summary: Optional[str] = None
    limitations_section: str
    disclaimer: str
    full_report_text: str
    validation_passed: bool
    validation_notes: list[str]
    generation_time_ms: float
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    created_at: datetime
    classification_status: str = "NO_THRESHOLD_CROSSED"
    operating_profile: str = "official_baseline"
    operating_profile_label: str = "Official Baseline Profile"
    borderline_findings: list[str] = Field(default_factory=list)
    final_result_summary: str = ""
    conclusion_section: str = ""
    final_result_details: Optional[FinalResultDetailsSchema] = None


class ReportListItemSchema(BaseModel):
    """Lightweight metadata entry for generated reports linked to an analysis."""

    report_id: uuid.UUID
    analysis_id: uuid.UUID
    report_status: str
    generation_mode: str
    model_name: str
    positive_findings: list[str]
    validation_passed: bool
    generation_time_ms: float
    created_at: datetime


class AnalysisReportsResponse(BaseModel):
    """List of generated draft reports for a specific user-owned analysis."""

    analysis_id: uuid.UUID
    total_reports: int
    reports: list[ReportListItemSchema]
