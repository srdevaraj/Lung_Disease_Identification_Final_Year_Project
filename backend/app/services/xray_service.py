"""Application service orchestrating X-ray validation, AI inference, and DB persistence."""

from __future__ import annotations

import base64
import uuid
from typing import Optional

from fastapi import UploadFile

from app.core.config import Settings, get_settings
from app.core.exceptions import AnalysisNotFoundError, DatabaseError, GradCAMError
from app.models.prediction import Prediction
from app.models.xray_analysis import XrayAnalysis
from app.repositories.xray_repository import XrayRepository
from app.schemas.prediction import (
    GRADCAM_EXPLANATION_NOTE,
    NON_DIAGNOSTIC_DISCLAIMER,
    CuraClassificationResult,
    GradCAMResult,
)
from app.schemas.xray import (
    ClassificationResponseSchema,
    DiseasePredictionSchema,
    GradCAMResponseSchema,
    ImageMetadataSchema,
    XrayAnalysisResponse,
)
from app.services.localization_service import LocalizationService
from app.services.prediction_service import PredictionService
from app.utils.file_validation import read_and_validate_xray_upload

VALID_GRADCAM_ARCHITECTURES = frozenset(
    {"ensemble", "densenet121", "densenet169", "convnext_tiny"}
)


def _encode_base64_png(png_bytes: Optional[bytes]) -> Optional[str]:
    """Encode PNG bytes into a clean ASCII Base64 string."""
    if not png_bytes:
        return None
    return base64.b64encode(png_bytes).decode("ascii")


def _to_classification_schema(
    result: CuraClassificationResult,
) -> ClassificationResponseSchema:
    """Map internal CuraClassificationResult dataclass to Pydantic schema."""
    return ClassificationResponseSchema(
        model_name=result.model_name,
        ensemble_type=result.ensemble_type,
        architectures=list(result.architectures),
        device=result.device,
        inference_time_ms=result.inference_time_ms,
        diseases=list(result.diseases),
        predictions=[
            DiseasePredictionSchema(
                disease_name=item.disease_name,
                probability=item.probability,
                threshold=item.threshold,
                predicted=item.predicted,
                status=item.status,
            )
            for item in result.predictions
        ],
        positive_findings=list(result.positive_findings),
        any_threshold_crossed=result.any_threshold_crossed,
        summary_message=result.summary_message,
        disclaimer=result.disclaimer,
    )


def _to_gradcam_schema(result: GradCAMResult) -> GradCAMResponseSchema:
    """Map internal GradCAMResult dataclass to Pydantic schema with Base64 PNGs."""
    return GradCAMResponseSchema(
        requested=True,
        generated=True,
        reason=None,
        disease_name=result.disease_name,
        disease_index=result.disease_index,
        granularity=result.granularity,
        model_name=result.model_name,
        architectures_used=list(result.architectures_used),
        target_layers=dict(result.target_layers),
        colormap=result.colormap,
        original_size=list(result.original_size),
        device=result.device,
        processing_time_ms=result.processing_time_ms,
        image_mime_type="image/png",
        heatmap_png_base64=_encode_base64_png(result.heatmap_png_bytes),
        overlay_png_base64=_encode_base64_png(result.overlay_png_bytes),
        explanation_note=result.explanation_note,
    )


def _orm_to_response(record: XrayAnalysis) -> XrayAnalysisResponse:
    """Map a persisted XrayAnalysis ORM record and its predictions into XrayAnalysisResponse."""
    diseases = [item.disease_name for item in record.predictions]
    predictions = [
        DiseasePredictionSchema(
            disease_name=item.disease_name,
            probability=item.prediction_score,
            threshold=item.threshold,
            predicted=item.predicted,
            status=item.status,
        )
        for item in record.predictions
    ]

    disease_index: Optional[int] = None
    if record.gradcam_disease and record.gradcam_disease in diseases:
        disease_index = diseases.index(record.gradcam_disease)

    gradcam_model_name: Optional[str] = None
    if record.gradcam_generated:
        if record.gradcam_granularity == "individual_model" and record.gradcam_architectures:
            gradcam_model_name = record.gradcam_architectures[0]
        else:
            gradcam_model_name = record.model_name

    return XrayAnalysisResponse(
        analysis_id=record.id,
        status=record.analysis_status,
        created_at=record.created_at,
        image=ImageMetadataSchema(
            filename=record.original_filename,
            format=record.image_format,
            width=record.image_width,
            height=record.image_height,
            size_bytes=record.image_size_bytes,
        ),
        classification=ClassificationResponseSchema(
            model_name=record.model_name,
            ensemble_type=record.ensemble_type,
            architectures=list(record.architectures),
            device=record.device,
            inference_time_ms=record.inference_time_ms,
            diseases=diseases,
            predictions=predictions,
            positive_findings=list(record.positive_findings),
            any_threshold_crossed=record.any_threshold_crossed,
            summary_message=record.summary_message,
            disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
        ),
        gradcam=GradCAMResponseSchema(
            requested=record.gradcam_requested,
            generated=record.gradcam_generated,
            reason=record.gradcam_reason,
            disease_name=record.gradcam_disease,
            disease_index=disease_index,
            granularity=record.gradcam_granularity,
            model_name=gradcam_model_name,
            architectures_used=list(record.gradcam_architectures or []),
            target_layers=dict(record.gradcam_target_layers or {}),
            colormap=record.gradcam_colormap,
            original_size=(
                [record.image_height, record.image_width]
                if record.gradcam_generated
                else None
            ),
            device=record.device if record.gradcam_generated else None,
            processing_time_ms=record.gradcam_processing_time_ms,
            image_mime_type="image/png",
            heatmap_png_base64=None,
            overlay_png_base64=None,
            explanation_note=GRADCAM_EXPLANATION_NOTE,
        ),
    )


class XrayService:
    """Coordinates upload validation, Cura classification, Grad-CAM, and persistence."""

    def __init__(
        self,
        xray_repository: XrayRepository | None = None,
        prediction_service: PredictionService | None = None,
        localization_service: LocalizationService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._xray_repository = xray_repository
        self._prediction_service = prediction_service or PredictionService(settings=self._settings)
        self._localization_service = localization_service or LocalizationService(
            settings=self._settings
        )

    async def analyze_xray(
        self,
        upload_file: UploadFile,
        include_gradcam: bool = True,
        gradcam_architecture: Optional[str] = "ensemble",
        gradcam_disease: Optional[str] = None,
    ) -> XrayAnalysisResponse:
        """Validate upload, run classification + optional Grad-CAM, and persist analysis."""
        if self._xray_repository is None:
            raise DatabaseError("Database repository is not configured.")

        validated = await read_and_validate_xray_upload(
            upload_file=upload_file,
            max_upload_size_mb=self._settings.max_upload_size_mb,
        )

        normalized_arch = (gradcam_architecture or "ensemble").strip().lower()
        if include_gradcam and normalized_arch not in VALID_GRADCAM_ARCHITECTURES:
            allowed = ", ".join(sorted(VALID_GRADCAM_ARCHITECTURES))
            raise GradCAMError(
                f"Unsupported gradcam_architecture '{gradcam_architecture}'. Allowed: {allowed}"
            )

        classification_result = self._prediction_service.classify_xray(validated.image)
        classification_schema = _to_classification_schema(classification_result)

        if not include_gradcam:
            gradcam_schema = GradCAMResponseSchema(
                requested=False,
                generated=False,
                reason="Grad-CAM generation was disabled via include_gradcam=false.",
                explanation_note=GRADCAM_EXPLANATION_NOTE,
            )
        else:
            selected_disease = (
                gradcam_disease.strip()
                if isinstance(gradcam_disease, str) and gradcam_disease.strip()
                else None
            )

            if selected_disease is not None:
                if selected_disease not in classification_result.diseases:
                    valid_diseases = ", ".join(classification_result.diseases)
                    raise GradCAMError(
                        f"Unsupported gradcam_disease '{selected_disease}'. "
                        f"Supported diseases: {valid_diseases}"
                    )
            else:
                crossed = [p for p in classification_result.predictions if p.predicted]
                if crossed:
                    selected_disease = max(crossed, key=lambda p: p.probability).disease_name

            if selected_disease is None:
                gradcam_schema = GradCAMResponseSchema(
                    requested=True,
                    generated=False,
                    reason=(
                        "No finding crossed its configured classification threshold and no "
                        "gradcam_disease was specified; Grad-CAM attention map was not generated."
                    ),
                    explanation_note=GRADCAM_EXPLANATION_NOTE,
                )
            else:
                if normalized_arch == "ensemble":
                    arch_arg = None
                    combine_arg = True
                else:
                    arch_arg = normalized_arch
                    combine_arg = False

                cam_result = self._localization_service.explain_finding(
                    image=validated.image,
                    disease_name=selected_disease,
                    architecture=arch_arg,
                    combine_ensemble=combine_arg,
                    return_arrays=False,
                    return_png_bytes=True,
                )
                gradcam_schema = _to_gradcam_schema(cam_result)

        analysis_id = uuid.uuid4()
        analysis_record = XrayAnalysis(
            id=analysis_id,
            original_filename=validated.filename,
            image_format=validated.image_format,
            image_width=validated.width,
            image_height=validated.height,
            image_size_bytes=validated.size_bytes,
            analysis_status="completed",
            model_name=classification_schema.model_name,
            ensemble_type=classification_schema.ensemble_type,
            architectures=list(classification_schema.architectures),
            device=classification_schema.device,
            inference_time_ms=classification_schema.inference_time_ms,
            any_threshold_crossed=classification_schema.any_threshold_crossed,
            positive_findings=list(classification_schema.positive_findings),
            summary_message=classification_schema.summary_message,
            gradcam_requested=gradcam_schema.requested,
            gradcam_generated=gradcam_schema.generated,
            gradcam_disease=gradcam_schema.disease_name,
            gradcam_granularity=gradcam_schema.granularity,
            gradcam_architectures=list(gradcam_schema.architectures_used),
            gradcam_target_layers=dict(gradcam_schema.target_layers),
            gradcam_colormap=gradcam_schema.colormap,
            gradcam_processing_time_ms=gradcam_schema.processing_time_ms,
            gradcam_reason=gradcam_schema.reason,
        )
        prediction_records = [
            Prediction(
                disease_name=item.disease_name,
                prediction_score=item.probability,
                threshold=item.threshold,
                predicted=item.predicted,
                status=item.status,
            )
            for item in classification_schema.predictions
        ]

        persisted = self._xray_repository.create_analysis(analysis_record, prediction_records)

        return XrayAnalysisResponse(
            analysis_id=persisted.id,
            status=persisted.analysis_status,
            created_at=persisted.created_at,
            image=ImageMetadataSchema(
                filename=validated.filename,
                format=validated.image_format,
                width=validated.width,
                height=validated.height,
                size_bytes=validated.size_bytes,
            ),
            classification=classification_schema,
            gradcam=gradcam_schema,
        )

    def get_analysis_by_id(self, analysis_id: uuid.UUID) -> XrayAnalysisResponse:
        """Retrieve a persisted chest X-ray analysis by its unique ID."""
        if self._xray_repository is None:
            raise DatabaseError("Database repository is not configured.")

        record = self._xray_repository.get_analysis_by_id(analysis_id)
        if record is None:
            raise AnalysisNotFoundError(f"X-ray analysis '{analysis_id}' was not found.")

        return _orm_to_response(record)
