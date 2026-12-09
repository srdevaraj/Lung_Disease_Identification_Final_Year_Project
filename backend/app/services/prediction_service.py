"""Prediction service orchestrating chest X-ray classification via Cura."""

from __future__ import annotations

from app.core.config import Settings
from app.schemas.prediction import CuraClassificationResult
from app.services.ai.cura_classifier import CuraClassifier
from app.utils.image_processing import ImageInput


class PredictionService:
    """Application service delegating chest X-ray classification to CuraClassifier."""

    def __init__(
        self,
        classifier: CuraClassifier | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._classifier = classifier or CuraClassifier(settings=settings)

    def classify_xray(
        self,
        image: ImageInput,
        operating_profile: str | None = None,
    ) -> CuraClassificationResult:
        """Classify a chest X-ray image using the Cura pre-trained ensemble."""
        return self._classifier.predict(image, operating_profile=operating_profile)
