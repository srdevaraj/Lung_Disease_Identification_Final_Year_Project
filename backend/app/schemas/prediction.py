"""Structured prediction response schemas for Cura multi-label classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass


NON_DIAGNOSTIC_DISCLAIMER = (
    "Decision-support output only. Model probabilities and threshold flags are not "
    "confirmed medical diagnoses and must be reviewed by a qualified clinician."
)


@dataclass(frozen=True)
class DiseasePrediction:
    """Classification output for a single thoracic finding."""

    disease_name: str
    probability: float
    threshold: float
    predicted: bool
    status: str

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class CuraClassificationResult:
    """Structured multi-label classification result from the Cura ensemble."""

    model_name: str
    ensemble_type: str
    architectures: list[str]
    device: str
    inference_time_ms: float
    diseases: list[str]
    predictions: list[DiseasePrediction]
    positive_findings: list[str]
    any_threshold_crossed: bool
    summary_message: str
    disclaimer: str = NON_DIAGNOSTIC_DISCLAIMER

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary representation."""
        return {
            "model_name": self.model_name,
            "ensemble_type": self.ensemble_type,
            "architectures": list(self.architectures),
            "device": self.device,
            "inference_time_ms": self.inference_time_ms,
            "diseases": list(self.diseases),
            "predictions": [item.to_dict() for item in self.predictions],
            "positive_findings": list(self.positive_findings),
            "any_threshold_crossed": self.any_threshold_crossed,
            "summary_message": self.summary_message,
            "disclaimer": self.disclaimer,
        }
