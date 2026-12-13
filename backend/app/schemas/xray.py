"""Pydantic request and response schemas for Chest X-ray analysis endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from app.schemas.prediction import GRADCAM_EXPLANATION_NOTE, NON_DIAGNOSTIC_DISCLAIMER


class ImageMetadataSchema(BaseModel):
    """Safe metadata describing the validated uploaded image."""

    filename: Optional[str] = None
    format: str
    width: int
    height: int
    size_bytes: int
    original_mode: Optional[str] = None
    bit_depth: Optional[int] = None
    resize_strategy: Optional[str] = None
    polarity_status: Optional[str] = None
    quality_warnings: list[str] = Field(default_factory=list)


class TopRankedFindingSchema(BaseModel):
    """Top-ranked probability summary with distance to operating threshold."""

    disease_name: str
    probability: float
    threshold: float
    distance_from_threshold: float
    predicted: bool
    near_threshold: bool = False


class DiseasePredictionSchema(BaseModel):
    """Single thoracic finding prediction with threshold evaluation."""

    disease_name: str
    probability: float
    threshold: float
    predicted: bool
    status: str
    near_threshold: bool = False
    distance_from_threshold: Optional[float] = None
    model_scores: Optional[dict[str, float]] = None


class FinalResultFindingItemSchema(BaseModel):
    """Single bullet item inside Final Result flagged or near-threshold subsections."""

    disease_name: str
    display_name: str
    ai_score_pct: float
    cutoff_pct: float


class GlossaryExplanationItemSchema(BaseModel):
    """Concise terminology definition inside Final Result."""

    term: str
    definition: str


class FinalResultDetailsSchema(BaseModel):
    """Structured simplified Final Result hierarchy shared across UI and PDF."""

    classification_status: str
    status_description: str
    operating_profile: str
    operating_profile_label: str
    operating_profile_explanation: str = ""
    flagged_count: int
    evaluated_count: int
    flagged_items: list[FinalResultFindingItemSchema] = Field(default_factory=list)
    near_threshold_items: list[FinalResultFindingItemSchema] = Field(default_factory=list)
    glossary_items: list[GlossaryExplanationItemSchema] = Field(default_factory=list)


class ClassificationResponseSchema(BaseModel):
    """14-class Cura ensemble classification result."""

    model_name: str
    ensemble_type: str
    architectures: list[str]
    device: str
    inference_time_ms: float
    diseases: list[str]
    predictions: list[DiseasePredictionSchema]
    positive_findings: list[str]
    any_threshold_crossed: bool
    summary_message: str
    classification_status: str = "NO_THRESHOLD_CROSSED"
    near_threshold_margin: float = 0.10
    borderline_findings: list[str] = Field(default_factory=list)
    top_ranked_findings: list[TopRankedFindingSchema] = Field(default_factory=list)
    operating_profile: str = "official_baseline"
    operating_profile_label: str = "Official Baseline Profile"
    individual_model_scores: Optional[dict[str, dict[str, float]]] = None
    final_result_summary: str = ""
    conclusion_text: str = ""
    final_result_details: Optional[FinalResultDetailsSchema] = None
    disclaimer: str = NON_DIAGNOSTIC_DISCLAIMER


class GradCAMResponseSchema(BaseModel):
    """Grad-CAM model attention explanation payload (Base64 PNG + metadata)."""

    requested: bool
    generated: bool
    reason: Optional[str] = None
    disease_name: Optional[str] = None
    disease_index: Optional[int] = None
    granularity: Optional[str] = None
    model_name: Optional[str] = None
    architectures_used: list[str] = Field(default_factory=list)
    target_layers: dict[str, str] = Field(default_factory=dict)
    colormap: Optional[str] = None
    original_size: Optional[list[int]] = None
    device: Optional[str] = None
    processing_time_ms: Optional[float] = None
    image_mime_type: str = "image/png"
    heatmap_png_base64: Optional[str] = None
    overlay_png_base64: Optional[str] = None
    explanation_note: str = GRADCAM_EXPLANATION_NOTE


class XrayAnalysisResponse(BaseModel):
    """Complete API response for persisted chest X-ray analysis."""

    analysis_id: uuid.UUID
    user_id: Optional[uuid.UUID] = None
    status: str = "completed"
    created_at: datetime
    image: ImageMetadataSchema
    classification: ClassificationResponseSchema
    gradcam: GradCAMResponseSchema


class XrayHistoryItemSchema(BaseModel):
    """Lightweight history entry excluding image bytes and Base64 heatmaps."""

    analysis_id: uuid.UUID
    created_at: datetime
    status: str
    filename: Optional[str] = None
    image_format: str
    device: str
    inference_time_ms: float
    any_threshold_crossed: bool
    positive_findings: list[str]
    summary_message: str
    predictions: list[DiseasePredictionSchema]
    gradcam_generated: bool
    gradcam_disease: Optional[str] = None
    disclaimer: str = NON_DIAGNOSTIC_DISCLAIMER


class XrayHistoryResponse(BaseModel):
    """Paginated chest X-ray analysis history for the authenticated user."""

    items: list[XrayHistoryItemSchema]
    page: int
    page_size: int
    total_items: int
    total_pages: int
