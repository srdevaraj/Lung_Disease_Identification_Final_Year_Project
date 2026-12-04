"""Application service orchestrating chest X-ray upload validation, classification, and Grad-CAM."""

from __future__ import annotations

import base64
from typing import Optional

from fastapi import UploadFile

from app.core.config import Settings, get_settings
from app.core.exceptions import GradCAMError
from app.schemas.prediction import (
    GRADCAM_EXPLANATION_NOTE,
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


class XrayService:
    """Coordinates image upload validation, Cura classification, and Grad-CAM."""

    def __init__(
        self,
        prediction_service: PredictionService | None = None,
        localization_service: LocalizationService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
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
        """Validate an uploaded X-ray and run Cura classification + optional Grad-CAM."""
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

        return XrayAnalysisResponse(
            status="completed",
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
