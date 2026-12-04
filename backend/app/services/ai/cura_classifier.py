"""Cura 14-class Chest X-ray ensemble classification service (CPU-only)."""

from __future__ import annotations

import time
from typing import Dict

import torch

from app.core.config import Settings
from app.core.exceptions import PredictionError
from app.schemas.prediction import CuraClassificationResult, DiseasePrediction
from app.services.ai.model_loader import CuraModelBundle, get_cura_model_bundle
from app.utils.image_processing import ImageInput, preprocess_xray_image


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
        self, image: ImageInput
    ) -> tuple[CuraClassificationResult, Dict[str, torch.Tensor]]:
        """Run ensemble inference and also return per-model probability tensors."""
        bundle = self.get_bundle()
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

        predictions: list[DiseasePrediction] = []
        positive_findings: list[str] = []

        for disease, prob in zip(bundle.diseases, prob_values):
            threshold = bundle.thresholds[disease]
            crossed = float(prob) >= threshold
            if crossed:
                positive_findings.append(disease)
            predictions.append(
                DiseasePrediction(
                    disease_name=disease,
                    probability=round(float(prob), 6),
                    threshold=threshold,
                    predicted=crossed,
                    status="above_threshold" if crossed else "below_threshold",
                )
            )

        if positive_findings:
            summary_message = (
                f"{len(positive_findings)} finding(s) crossed the configured thresholds: "
                f"{', '.join(positive_findings)}."
            )
        else:
            summary_message = "No finding crossed the configured thresholds."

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
        )
        return result, per_model_probs

    def predict(self, image: ImageInput) -> CuraClassificationResult:
        """Run end-to-end preprocessing and Cura ensemble classification on CPU."""
        result, _ = self.predict_with_details(image)
        return result
