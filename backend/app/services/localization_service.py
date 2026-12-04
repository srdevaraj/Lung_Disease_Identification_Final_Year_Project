"""Localization service orchestrating Grad-CAM model attention explanations."""

from __future__ import annotations

from app.core.config import Settings
from app.schemas.prediction import GradCAMResult
from app.services.ai.gradcam_service import GradCAMService
from app.utils.image_processing import ImageInput


class LocalizationService:
    """Application service delegating visual attention heatmaps to GradCAMService."""

    def __init__(
        self,
        gradcam_service: GradCAMService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._gradcam_service = gradcam_service or GradCAMService(settings=settings)

    def explain_finding(
        self,
        image: ImageInput,
        disease_name: str,
        architecture: str | None = None,
        combine_ensemble: bool = True,
        return_arrays: bool = True,
        return_png_bytes: bool = True,
    ) -> GradCAMResult:
        """Generate a Grad-CAM attention explanation for a requested disease finding."""
        return self._gradcam_service.generate_heatmap(
            image=image,
            disease_name=disease_name,
            architecture=architecture,
            combine_ensemble=combine_ensemble,
            return_arrays=return_arrays,
            return_png_bytes=return_png_bytes,
        )
