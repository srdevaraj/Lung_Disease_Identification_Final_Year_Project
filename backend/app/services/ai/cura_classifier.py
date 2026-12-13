"""Cura 14-class Chest X-ray ensemble classification service (CPU-only)."""

from __future__ import annotations

import json
import time
from typing import Dict

import torch

from app.core.config import Settings, get_settings
from app.core.exceptions import PredictionError
from app.schemas.prediction import CuraClassificationResult, DiseasePrediction
from app.services.ai.model_loader import CuraModelBundle, get_cura_model_bundle
from app.utils.image_processing import ImageInput, preprocess_xray_image

OFFICIAL_PROFILE_ID = "official_baseline"
OFFICIAL_PROFILE_LABEL = "Official Baseline Profile"
SCREENING_PROFILE_ID = "validated_screening_v1"
SCREENING_PROFILE_LABEL = "Validated Screening Profile (High Sensitivity)"


def load_operating_profile_thresholds(
    operating_profile: str | None,
    official_thresholds: dict[str, float],
    diseases: list[str],
    settings: Settings,
) -> tuple[str, str, dict[str, float]]:
    """Resolve active threshold mapping without ever altering the official baseline."""
    requested = (
        (operating_profile or settings.default_operating_profile or OFFICIAL_PROFILE_ID)
        .strip()
        .lower()
    )
    if requested == OFFICIAL_PROFILE_ID:
        return OFFICIAL_PROFILE_ID, OFFICIAL_PROFILE_LABEL, dict(official_thresholds)

    if requested == SCREENING_PROFILE_ID:
        profile_path = settings.cura_screening_profile_path
        if not profile_path.is_file():
            raise PredictionError(
                f"Configured screening profile file was not found at '{profile_path}'."
            )
        try:
            payload = json.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PredictionError(f"Failed to read screening profile configuration: {exc}") from exc
        raw_thresholds = payload.get("thresholds")
        if not isinstance(raw_thresholds, dict):
            raise PredictionError("Screening profile configuration is missing 'thresholds'.")
        resolved: dict[str, float] = {}
        for disease in diseases:
            if disease not in raw_thresholds:
                raise PredictionError(
                    f"Screening profile missing threshold for disease '{disease}'."
                )
            resolved[disease] = float(raw_thresholds[disease])
        label = str(payload.get("profile_name") or SCREENING_PROFILE_LABEL)
        return SCREENING_PROFILE_ID, label, resolved

    raise PredictionError(
        f"Unsupported operating_profile '{operating_profile}'. "
        f"Allowed: '{OFFICIAL_PROFILE_ID}', '{SCREENING_PROFILE_ID}'."
    )


class CuraClassifier:
    """Runs preprocessing and simple-average ensemble inference with Cura models."""

    def __init__(
        self,
        settings: Settings | None = None,
        bundle: CuraModelBundle | None = None,
    ) -> None:
        self._settings = settings
        self._bundle = bundle

    def get_bundle(self) -> CuraModelBundle:
        """Lazily resolve and cache the loaded Cura model bundle."""
        if self._bundle is None:
            self._bundle = get_cura_model_bundle(settings=self._settings)
        return self._bundle

    def preprocess(self, image: ImageInput) -> torch.Tensor:
        """Preprocess an image into a (1, 3, 224, 224) float32 CPU tensor."""
        bundle = self.get_bundle()
        return preprocess_xray_image(
            image_input=image,
            target_size=bundle.input_size,
            mean=bundle.normalization_mean,
            std=bundle.normalization_std,
        )

    def predict_with_details(
        self,
        image: ImageInput,
        operating_profile: str | None = None,
    ) -> tuple[CuraClassificationResult, Dict[str, torch.Tensor]]:
        """Run ensemble inference and also return per-model probability tensors."""
        settings = self._settings or get_settings()
        bundle = self.get_bundle()
        profile_id, profile_label, active_thresholds = load_operating_profile_thresholds(
            operating_profile=operating_profile,
            official_thresholds=bundle.thresholds,
            diseases=list(bundle.diseases),
            settings=settings,
        )
        margin = max(0.0, float(settings.near_threshold_margin))
        input_tensor = self.preprocess(image)

        expected_shape = (1, len(bundle.diseases))
        per_model_probs: Dict[str, torch.Tensor] = {}

        start_time = time.perf_counter()
        try:
            with torch.inference_mode():
                for arch in bundle.architectures:
                    model = bundle.models[arch]
                    logits = model(input_tensor)
                    if tuple(logits.shape) != expected_shape:
                        raise PredictionError(
                            f"Model '{arch}' returned logits shape {tuple(logits.shape)}, "
                            f"expected {expected_shape}."
                        )
                    probs = torch.sigmoid(logits)
                    per_model_probs[arch] = probs
        except PredictionError:
            raise
        except Exception as exc:
            raise PredictionError(f"Cura ensemble inference failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        ensemble_probs = torch.stack(list(per_model_probs.values()), dim=0).mean(dim=0).squeeze(0)
        prob_values = ensemble_probs.tolist()
        per_model_prob_lists: dict[str, list[float]] = {
            arch: per_model_probs[arch].squeeze(0).tolist() for arch in bundle.architectures
        }
        individual_model_scores: dict[str, dict[str, float]] = {
            arch: {} for arch in bundle.architectures
        }

        predictions: list[DiseasePrediction] = []
        positive_findings: list[str] = []
        borderline_candidates: list[tuple[float, str]] = []

        for idx, (disease, prob) in enumerate(zip(bundle.diseases, prob_values)):
            threshold = active_thresholds[disease]
            prob_val = round(float(prob), 6)
            crossed = prob_val >= threshold
            diff = round(prob_val - threshold, 6)
            near = (not crossed) and (0.0 < (threshold - prob_val) <= margin)
            disease_model_scores = {
                arch: round(float(per_model_prob_lists[arch][idx]), 6)
                for arch in bundle.architectures
            }
            for arch, arch_score in disease_model_scores.items():
                individual_model_scores[arch][disease] = arch_score

            if crossed:
                positive_findings.append(disease)
            elif near:
                borderline_candidates.append((prob_val, disease))
            predictions.append(
                DiseasePrediction(
                    disease_name=disease,
                    probability=prob_val,
                    threshold=threshold,
                    predicted=crossed,
                    status="above_threshold" if crossed else "below_threshold",
                    near_threshold=near,
                    distance_from_threshold=diff,
                    model_scores=disease_model_scores,
                )
            )

        borderline_candidates.sort(key=lambda item: item[0], reverse=True)
        borderline_findings = [name for _, name in borderline_candidates]

        if positive_findings:
            classification_status = "DISEASE_PREDICTED"
            summary_message = (
                f"{len(positive_findings)} finding(s) crossed the configured thresholds: "
                f"{', '.join(positive_findings)}."
            )
        elif borderline_findings:
            classification_status = "BORDERLINE"
            summary_message = (
                "No finding crossed the configured thresholds, though one or more probabilities "
                "are close to their configured thresholds and require careful review."
            )
        else:
            classification_status = "NO_THRESHOLD_CROSSED"
            summary_message = "No finding crossed the configured thresholds."

        top_ranked_findings = [
            {
                "disease_name": item.disease_name,
                "probability": item.probability,
                "threshold": item.threshold,
                "distance_from_threshold": float(item.distance_from_threshold or 0.0),
                "predicted": item.predicted,
                "near_threshold": item.near_threshold,
            }
            for item in sorted(predictions, key=lambda p: p.probability, reverse=True)[:5]
        ]

        result = CuraClassificationResult(
            model_name=bundle.model_name,
            ensemble_type=bundle.ensemble_type,
            architectures=list(bundle.architectures),
            device=bundle.device,
            inference_time_ms=round(elapsed_ms, 2),
            diseases=list(bundle.diseases),
            predictions=predictions,
            positive_findings=positive_findings,
            any_threshold_crossed=bool(positive_findings),
            summary_message=summary_message,
            classification_status=classification_status,
            near_threshold_margin=margin,
            borderline_findings=borderline_findings,
            top_ranked_findings=top_ranked_findings,
            operating_profile=profile_id,
            operating_profile_label=profile_label,
            individual_model_scores=individual_model_scores,
        )
        return result, per_model_probs

    def predict(
        self,
        image: ImageInput,
        operating_profile: str | None = None,
    ) -> CuraClassificationResult:
        """Run end-to-end preprocessing and Cura ensemble classification on CPU."""
        result, _ = self.predict_with_details(image, operating_profile=operating_profile)
        return result
