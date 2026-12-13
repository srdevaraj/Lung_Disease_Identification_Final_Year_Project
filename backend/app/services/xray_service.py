"""Application service orchestrating X-ray validation, AI inference, and DB persistence."""

from __future__ import annotations

import base64
import inspect
import json
import math
import uuid
from typing import Optional

from fastapi import UploadFile

from app.core.config import Settings, get_settings
from app.core.exceptions import AnalysisNotFoundError, DatabaseError, GradCAMError
from app.core.logging import get_logger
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
    FinalResultDetailsSchema,
    GradCAMResponseSchema,
    ImageMetadataSchema,
    TopRankedFindingSchema,
    XrayAnalysisResponse,
    XrayHistoryItemSchema,
    XrayHistoryResponse,
)
from app.services.ai.cura_classifier import (
    OFFICIAL_PROFILE_ID,
    OFFICIAL_PROFILE_LABEL,
    SCREENING_PROFILE_ID,
    SCREENING_PROFILE_LABEL,
)
from app.services.localization_service import LocalizationService
from app.services.prediction_service import PredictionService
from app.services.report_grounding import build_final_result_and_conclusion
from app.utils.file_validation import read_and_validate_xray_upload
from app.utils.image_processing import inspect_and_prepare_image

logger = get_logger("app.services.xray")

VALID_GRADCAM_ARCHITECTURES = frozenset(
    {"ensemble", "densenet121", "densenet169", "convnext_tiny"}
)


def _encode_base64_png(png_bytes: Optional[bytes]) -> Optional[str]:
    """Encode PNG bytes into a clean ASCII Base64 string."""
    if not png_bytes:
        return None
    return base64.b64encode(png_bytes).decode("ascii")


def _derive_classification_insights(
    predictions: list[DiseasePredictionSchema],
    positive_findings: list[str],
    summary_message: str,
    margin: float,
) -> tuple[list[DiseasePredictionSchema], str, list[str], list[TopRankedFindingSchema], str]:
    """Compute consistent near-threshold, borderline, and top-ranked fields for API responses."""
    enriched: list[DiseasePredictionSchema] = []
    borderline_candidates: list[tuple[float, str]] = []

    for item in predictions:
        dist = round(float(item.probability) - float(item.threshold), 6)
        near = (not item.predicted) and (0.0 < (float(item.threshold) - float(item.probability)) <= margin)
        if near:
            borderline_candidates.append((float(item.probability), item.disease_name))
        enriched.append(
            DiseasePredictionSchema(
                disease_name=item.disease_name,
                probability=item.probability,
                threshold=item.threshold,
                predicted=item.predicted,
                status=item.status,
                near_threshold=near,
                distance_from_threshold=dist,
                model_scores=(
                    dict(item.model_scores) if item.model_scores is not None else None
                ),
            )
        )

    borderline_candidates.sort(key=lambda pair: pair[0], reverse=True)
    borderline_findings = [name for _, name in borderline_candidates]

    if positive_findings:
        classification_status = "DISEASE_PREDICTED"
        resolved_summary = summary_message
    elif borderline_findings:
        classification_status = "BORDERLINE"
        if "close to their configured thresholds" in summary_message.lower():
            resolved_summary = summary_message
        else:
            resolved_summary = (
                "No finding crossed the configured thresholds, though one or more probabilities "
                "are close to their configured thresholds and require careful review."
            )
    else:
        classification_status = "NO_THRESHOLD_CROSSED"
        resolved_summary = summary_message

    top_ranked = [
        TopRankedFindingSchema(
            disease_name=item.disease_name,
            probability=item.probability,
            threshold=item.threshold,
            distance_from_threshold=float(item.distance_from_threshold or 0.0),
            predicted=item.predicted,
            near_threshold=item.near_threshold,
        )
        for item in sorted(enriched, key=lambda p: p.probability, reverse=True)[:5]
    ]
    return enriched, classification_status, borderline_findings, top_ranked, resolved_summary


def _infer_profile_from_predictions(
    predictions: list[DiseasePredictionSchema],
    settings: Settings | None = None,
) -> tuple[str, str]:
    """Identify which threshold profile produced a persisted prediction list."""
    cfg = settings or get_settings()
    screening_path = cfg.cura_screening_profile_path
    thresh_by_disease = {p.disease_name: float(p.threshold) for p in predictions}
    if screening_path.is_file():
        try:
            payload = json.loads(screening_path.read_text(encoding="utf-8"))
            scr_thresh = payload.get("thresholds") or {}
            # Cardiomegaly (0.34 vs 0.55) & Atelectasis (0.46 vs 0.55) uniquely distinguish validated_screening_v1
            if (
                abs(thresh_by_disease.get("Cardiomegaly", -1.0) - float(scr_thresh.get("Cardiomegaly", -2.0))) < 1e-6
                and abs(thresh_by_disease.get("Atelectasis", -1.0) - float(scr_thresh.get("Atelectasis", -2.0))) < 1e-6
            ):
                return SCREENING_PROFILE_ID, str(payload.get("profile_name") or SCREENING_PROFILE_LABEL)
        except Exception:
            pass
    return OFFICIAL_PROFILE_ID, OFFICIAL_PROFILE_LABEL


def _to_classification_schema(
    result: CuraClassificationResult,
    margin: float | None = None,
    quality_warnings: list[str] | None = None,
) -> ClassificationResponseSchema:
    """Map internal CuraClassificationResult dataclass to Pydantic schema."""
    effective_margin = float(
        margin if margin is not None else getattr(result, "near_threshold_margin", 0.10)
    )
    raw_preds = [
        DiseasePredictionSchema(
            disease_name=item.disease_name,
            probability=item.probability,
            threshold=item.threshold,
            predicted=item.predicted,
            status=item.status,
            near_threshold=bool(getattr(item, "near_threshold", False)),
            distance_from_threshold=getattr(item, "distance_from_threshold", None),
            model_scores=(
                dict(item.model_scores)
                if getattr(item, "model_scores", None) is not None
                else None
            ),
        )
        for item in result.predictions
    ]
    enriched, cls_status, borderline, top_ranked, summary_msg = _derive_classification_insights(
        raw_preds,
        positive_findings=list(result.positive_findings),
        summary_message=result.summary_message,
        margin=effective_margin,
    )
    op_profile = getattr(result, "operating_profile", OFFICIAL_PROFILE_ID)
    op_label = getattr(result, "operating_profile_label", OFFICIAL_PROFILE_LABEL)
    unified = build_final_result_and_conclusion(
        predictions_snapshot=[p.model_dump() for p in enriched],
        operating_profile=op_profile,
        operating_profile_label=op_label,
        near_threshold_margin=effective_margin,
        quality_warnings=quality_warnings,
    )
    raw_ind = getattr(result, "individual_model_scores", None)
    individual_model_scores = (
        {arch: dict(scores) for arch, scores in raw_ind.items()}
        if isinstance(raw_ind, dict)
        else None
    )
    return ClassificationResponseSchema(
        model_name=result.model_name,
        ensemble_type=result.ensemble_type,
        architectures=list(result.architectures),
        device=result.device,
        inference_time_ms=result.inference_time_ms,
        diseases=list(result.diseases),
        predictions=enriched,
        positive_findings=list(result.positive_findings),
        any_threshold_crossed=result.any_threshold_crossed,
        summary_message=summary_msg,
        classification_status=cls_status,
        near_threshold_margin=effective_margin,
        borderline_findings=borderline,
        top_ranked_findings=top_ranked,
        operating_profile=op_profile,
        operating_profile_label=op_label,
        individual_model_scores=individual_model_scores,
        final_result_summary=unified.final_result_summary,
        conclusion_text=unified.conclusion_text,
        final_result_details=FinalResultDetailsSchema(
            classification_status=unified.classification_status,
            status_description=unified.status_description,
            operating_profile=unified.operating_profile,
            operating_profile_label=unified.operating_profile_label,
            operating_profile_explanation=unified.operating_profile_explanation,
            flagged_count=unified.flagged_count,
            evaluated_count=unified.evaluated_count,
            flagged_items=unified.flagged_items,
            near_threshold_items=unified.near_threshold_items,
            glossary_items=unified.glossary_items,
        ),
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


def _orm_predictions_to_schema(record: XrayAnalysis) -> list[DiseasePredictionSchema]:
    """Convert ORM Prediction rows into Pydantic DiseasePredictionSchema list."""
    return [
        DiseasePredictionSchema(
            disease_name=item.disease_name,
            probability=item.prediction_score,
            threshold=item.threshold,
            predicted=item.predicted,
            status=item.status,
            model_scores=(
                dict(item.model_scores)
                if getattr(item, "model_scores", None) is not None
                else None
            ),
        )
        for item in record.predictions
    ]


def _build_individual_model_scores_from_predictions(
    predictions: list[DiseasePredictionSchema],
    architectures: list[str],
) -> Optional[dict[str, dict[str, float]]]:
    """Reconstruct per-architecture score maps from persisted predictions when present."""
    if not any(item.model_scores for item in predictions):
        return None
    arch_order = list(architectures) if architectures else []
    for item in predictions:
        if item.model_scores:
            for arch in item.model_scores:
                if arch not in arch_order:
                    arch_order.append(arch)
    reconstructed: dict[str, dict[str, float]] = {arch: {} for arch in arch_order}
    for item in predictions:
        if not item.model_scores:
            continue
        for arch in arch_order:
            if arch in item.model_scores:
                reconstructed[arch][item.disease_name] = float(item.model_scores[arch])
    return reconstructed


def _orm_to_response(record: XrayAnalysis) -> XrayAnalysisResponse:
    """Map a persisted XrayAnalysis ORM record and its predictions into XrayAnalysisResponse."""
    diseases = [item.disease_name for item in record.predictions]
    raw_predictions = _orm_predictions_to_schema(record)
    cfg = get_settings()
    margin = float(cfg.near_threshold_margin)
    predictions, cls_status, borderline, top_ranked, summary_msg = _derive_classification_insights(
        raw_predictions,
        positive_findings=list(record.positive_findings),
        summary_message=record.summary_message,
        margin=margin,
    )
    profile_id, profile_label = _infer_profile_from_predictions(predictions, settings=cfg)
    individual_model_scores = _build_individual_model_scores_from_predictions(
        predictions=predictions,
        architectures=list(record.architectures or []),
    )
    unified = build_final_result_and_conclusion(
        predictions_snapshot=[p.model_dump() for p in predictions],
        operating_profile=profile_id,
        operating_profile_label=profile_label,
        near_threshold_margin=margin,
    )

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
        user_id=record.user_id,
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
            summary_message=summary_msg,
            classification_status=cls_status,
            near_threshold_margin=margin,
            borderline_findings=borderline,
            top_ranked_findings=top_ranked,
            operating_profile=profile_id,
            operating_profile_label=profile_label,
            individual_model_scores=individual_model_scores,
            final_result_summary=unified.final_result_summary,
            conclusion_text=unified.conclusion_text,
            final_result_details=FinalResultDetailsSchema(
                classification_status=unified.classification_status,
                status_description=unified.status_description,
                operating_profile=unified.operating_profile,
                operating_profile_label=unified.operating_profile_label,
                operating_profile_explanation=unified.operating_profile_explanation,
                flagged_count=unified.flagged_count,
                evaluated_count=unified.evaluated_count,
                flagged_items=unified.flagged_items,
                near_threshold_items=unified.near_threshold_items,
                glossary_items=unified.glossary_items,
            ),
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


def _orm_to_history_item(record: XrayAnalysis) -> XrayHistoryItemSchema:
    """Map an XrayAnalysis ORM record into a lightweight history entry (no image payloads)."""
    return XrayHistoryItemSchema(
        analysis_id=record.id,
        created_at=record.created_at,
        status=record.analysis_status,
        filename=record.original_filename,
        image_format=record.image_format,
        device=record.device,
        inference_time_ms=record.inference_time_ms,
        any_threshold_crossed=record.any_threshold_crossed,
        positive_findings=list(record.positive_findings),
        summary_message=record.summary_message,
        predictions=_orm_predictions_to_schema(record),
        gradcam_generated=record.gradcam_generated,
        gradcam_disease=record.gradcam_disease,
        disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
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
        user_id: uuid.UUID,
        include_gradcam: bool = True,
        gradcam_architecture: Optional[str] = "ensemble",
        gradcam_disease: Optional[str] = None,
        operating_profile: Optional[str] = None,
    ) -> XrayAnalysisResponse:
        """Validate upload, run classification + optional Grad-CAM, and persist analysis for user."""
        if self._xray_repository is None:
            raise DatabaseError("Database repository is not configured.")

        validated = await read_and_validate_xray_upload(
            upload_file=upload_file,
            max_upload_size_mb=self._settings.max_upload_size_mb,
        )
        prepared = inspect_and_prepare_image(validated.image)
        logger.info("Preprocessed chest X-ray upload | %s", prepared.as_log_metadata())

        normalized_arch = (gradcam_architecture or "ensemble").strip().lower()
        if include_gradcam and normalized_arch not in VALID_GRADCAM_ARCHITECTURES:
            allowed = ", ".join(sorted(VALID_GRADCAM_ARCHITECTURES))
            raise GradCAMError(
                f"Unsupported gradcam_architecture '{gradcam_architecture}'. Allowed: {allowed}"
            )

        classify_sig = inspect.signature(self._prediction_service.classify_xray)
        if "operating_profile" in classify_sig.parameters:
            classification_result = self._prediction_service.classify_xray(
                prepared.rgb_image,
                operating_profile=operating_profile,
            )
        else:
            classification_result = self._prediction_service.classify_xray(prepared.rgb_image)
        classification_schema = _to_classification_schema(
            classification_result,
            margin=self._settings.near_threshold_margin,
            quality_warnings=prepared.warnings,
        )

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
                    image=prepared.rgb_image,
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
            user_id=user_id,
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
                model_scores=item.model_scores,
            )
            for item in classification_schema.predictions
        ]

        persisted = self._xray_repository.create_analysis(analysis_record, prediction_records)

        return XrayAnalysisResponse(
            analysis_id=persisted.id,
            user_id=persisted.user_id,
            status=persisted.analysis_status,
            created_at=persisted.created_at,
            image=ImageMetadataSchema(
                filename=validated.filename,
                format=validated.image_format,
                width=validated.width,
                height=validated.height,
                size_bytes=validated.size_bytes,
                original_mode=prepared.original_mode,
                bit_depth=prepared.bit_depth,
                resize_strategy=prepared.resize_strategy,
                polarity_status=prepared.polarity_status,
                quality_warnings=list(prepared.warnings),
            ),
            classification=classification_schema,
            gradcam=gradcam_schema,
        )

    def get_analysis_by_id(
        self,
        analysis_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> XrayAnalysisResponse:
        """Retrieve a persisted chest X-ray analysis owned by `user_id`."""
        if self._xray_repository is None:
            raise DatabaseError("Database repository is not configured.")

        record = self._xray_repository.get_analysis_by_id(analysis_id, user_id=user_id)
        if record is None:
            raise AnalysisNotFoundError(f"X-ray analysis '{analysis_id}' was not found.")

        return _orm_to_response(record)

    def list_user_history(
        self,
        user_id: uuid.UUID,
        page: int = 1,
        page_size: int = 10,
    ) -> XrayHistoryResponse:
        """Return paginated analysis history owned by `user_id` sorted newest-first."""
        if self._xray_repository is None:
            raise DatabaseError("Database repository is not configured.")

        offset = (page - 1) * page_size
        records, total_items = self._xray_repository.list_analyses_for_user(
            user_id=user_id,
            limit=page_size,
            offset=offset,
        )
        total_pages = math.ceil(total_items / page_size) if total_items > 0 else 0

        return XrayHistoryResponse(
            items=[_orm_to_history_item(record) for record in records],
            page=page,
            page_size=page_size,
            total_items=total_items,
            total_pages=total_pages,
        )
