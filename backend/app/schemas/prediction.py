"""Structured prediction response schemas for Cura multi-label classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np


NON_DIAGNOSTIC_DISCLAIMER = (
    "Decision-support output only. Model probabilities and threshold flags are not "
    "confirmed medical diagnoses and must be reviewed by a qualified clinician."
)

GRADCAM_EXPLANATION_NOTE = (
    "Approximate model attention explanation (Grad-CAM) computed from raw class logits. "
    "Heatmaps indicate relative model attention regions, not exact disease segmentation "
    "masks or medically verified abnormality boundaries."
)


@dataclass(frozen=True)
class DiseasePrediction:
    """Classification output for a single thoracic finding."""

    disease_name: str
    probability: float
    threshold: float
    predicted: bool
    status: str
    near_threshold: bool = False
    distance_from_threshold: Optional[float] = None
    model_scores: Optional[dict[str, float]] = None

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
    classification_status: str = "NO_THRESHOLD_CROSSED"
    near_threshold_margin: float = 0.10
    borderline_findings: list[str] = field(default_factory=list)
    top_ranked_findings: list[dict] = field(default_factory=list)
    operating_profile: str = "official_baseline"
    operating_profile_label: str = "Official Baseline Profile"
    individual_model_scores: Optional[dict[str, dict[str, float]]] = None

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
            "classification_status": self.classification_status,
            "near_threshold_margin": self.near_threshold_margin,
            "borderline_findings": list(self.borderline_findings),
            "top_ranked_findings": list(self.top_ranked_findings),
            "operating_profile": self.operating_profile,
            "operating_profile_label": self.operating_profile_label,
            "individual_model_scores": (
                {k: dict(v) for k, v in self.individual_model_scores.items()}
                if self.individual_model_scores is not None
                else None
            ),
            "disclaimer": self.disclaimer,
        }


@dataclass(frozen=True)
class GradCAMResult:
    """Structured Grad-CAM model-attention explanation output."""

    disease_name: str
    disease_index: int
    granularity: str
    model_name: str
    architectures_used: list[str]
    target_layers: dict[str, str]
    colormap: str
    original_size: tuple[int, int]
    device: str
    processing_time_ms: float
    original_image: Optional[np.ndarray] = field(default=None, repr=False)
    grayscale_cam: Optional[np.ndarray] = field(default=None, repr=False)
    heatmap_image: Optional[np.ndarray] = field(default=None, repr=False)
    overlay_image: Optional[np.ndarray] = field(default=None, repr=False)
    heatmap_png_bytes: Optional[bytes] = field(default=None, repr=False)
    overlay_png_bytes: Optional[bytes] = field(default=None, repr=False)
    explanation_note: str = GRADCAM_EXPLANATION_NOTE

    def to_metadata_dict(self) -> dict:
        """Return JSON-serializable explanation metadata without binary image payloads."""
        return {
            "disease_name": self.disease_name,
            "disease_index": self.disease_index,
            "granularity": self.granularity,
            "model_name": self.model_name,
            "architectures_used": list(self.architectures_used),
            "target_layers": dict(self.target_layers),
            "colormap": self.colormap,
            "original_size": list(self.original_size),
            "device": self.device,
            "processing_time_ms": self.processing_time_ms,
            "explanation_note": self.explanation_note,
        }
