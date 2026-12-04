"""Cura ensemble model loader with strict checkpoint verification and singleton caching."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torchvision.models as models
from safetensors.torch import load_file

from app.core.config import Settings, get_settings
from app.core.exceptions import ModelLoadError

CHECKPOINT_FILENAMES: dict[str, str] = {
    "densenet121": "densenet121_best.safetensors",
    "densenet169": "densenet169_best.safetensors",
    "convnext_tiny": "convnext_tiny_best.safetensors",
}


def _build_densenet(
    factory: Callable[..., nn.Module],
    num_classes: int,
    dropout_p: float,
) -> nn.Module:
    """Construct a Torchvision DenseNet backbone with Cura's classification head."""
    model = factory(weights=None)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(in_features, num_classes),
    )
    return model


def _build_convnext_tiny(num_classes: int, dropout_p: float) -> nn.Module:
    """Construct a Torchvision ConvNeXt-Tiny backbone with Cura's classification head."""
    model = models.convnext_tiny(weights=None)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(in_features, num_classes),
    )
    return model


ARCHITECTURE_BUILDERS: dict[str, Callable[[int, float], nn.Module]] = {
    "densenet121": lambda num_classes, dropout_p: _build_densenet(
        models.densenet121, num_classes, dropout_p
    ),
    "densenet169": lambda num_classes, dropout_p: _build_densenet(
        models.densenet169, num_classes, dropout_p
    ),
    "convnext_tiny": _build_convnext_tiny,
}


@dataclass(frozen=True)
class CuraModelBundle:
    """Loaded Cura ensemble models, official configuration, and thresholds."""

    model_name: str
    ensemble_type: str
    architectures: tuple[str, ...]
    models: dict[str, nn.Module]
    diseases: tuple[str, ...]
    thresholds: dict[str, float]
    input_size: tuple[int, int]
    normalization_mean: tuple[float, float, float]
    normalization_std: tuple[float, float, float]
    dropout_p: float
    device: str


def _load_json_file(path: Path, description: str) -> dict:
    """Read and parse a JSON configuration file with explicit error reporting."""
    if not path.is_file():
        raise ModelLoadError(f"Missing Cura {description} file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelLoadError(f"Invalid Cura {description} JSON at '{path}': {exc}") from exc
    if not isinstance(data, dict):
        raise ModelLoadError(f"Expected JSON object in '{path}', got {type(data).__name__}")
    return data


def _build_and_load_model(
    architecture: str,
    checkpoint_path: Path,
    num_classes: int,
    dropout_p: float,
    device: torch.device,
) -> nn.Module:
    """Instantiate an architecture without pretrained weights and load its checkpoint strictly."""
    if architecture not in ARCHITECTURE_BUILDERS:
        raise ModelLoadError(f"Unsupported Cura architecture: '{architecture}'")
    if not checkpoint_path.is_file():
        raise ModelLoadError(f"Missing checkpoint file for '{architecture}': {checkpoint_path}")

    model = ARCHITECTURE_BUILDERS[architecture](num_classes, dropout_p)

    try:
        state_dict = load_file(str(checkpoint_path), device="cpu")
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to read safetensors checkpoint '{checkpoint_path}': {exc}"
        ) from exc

    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise ModelLoadError(
            f"Strict state_dict loading failed for '{architecture}' ({checkpoint_path}): {exc}"
        ) from exc

    model.to(device)
    model.eval()
    return model


class CuraModelLoader:
    """Thread-safe lazy singleton loader for the Cura Chest X-ray ensemble."""

    _lock = threading.Lock()
    _cache: dict[tuple[Path, Path, Path, str], CuraModelBundle] = {}

    @classmethod
    def load(cls, settings: Settings | None = None) -> CuraModelBundle:
        """Return a cached CuraModelBundle, loading weights once per configuration."""
        active_settings = settings or get_settings()

        if active_settings.device != "cpu":
            raise ModelLoadError(
                f"Only CPU execution is supported in this phase; got device='{active_settings.device}'."
            )

        cache_key = (
            active_settings.cura_model_dir.resolve(),
            active_settings.cura_config_path.resolve(),
            active_settings.cura_thresholds_path.resolve(),
            active_settings.device,
        )

        with cls._lock:
            cached = cls._cache.get(cache_key)
            if cached is not None:
                return cached

            bundle = cls._load_bundle(active_settings)
            cls._cache[cache_key] = bundle
            return bundle

    @classmethod
    def clear_cache(cls) -> None:
        """Clear cached model bundles (primarily for isolated tests)."""
        with cls._lock:
            cls._cache.clear()

    @classmethod
    def get_status(cls, settings: Settings | None = None) -> dict[str, object]:
        """Report lazy Cura initialization status without loading weights or exposing paths."""
        active_settings = settings or get_settings()
        cache_key = (
            active_settings.cura_model_dir.resolve(),
            active_settings.cura_config_path.resolve(),
            active_settings.cura_thresholds_path.resolve(),
            active_settings.device,
        )

        with cls._lock:
            cached = cls._cache.get(cache_key)

        required_files = [
            active_settings.cura_config_path,
            active_settings.cura_thresholds_path,
            *(active_settings.cura_model_dir / name for name in CHECKPOINT_FILENAMES.values()),
        ]
        weights_available = all(path.is_file() for path in required_files)

        return {
            "loading_strategy": "lazy",
            "initialized": cached is not None,
            "loaded_architectures": list(cached.architectures) if cached is not None else [],
            "configured_architectures": list(CHECKPOINT_FILENAMES.keys()),
            "weights_available": weights_available,
        }

    @staticmethod
    def _load_bundle(active_settings: Settings) -> CuraModelBundle:
        """Validate config/thresholds and load all three Cura checkpoints on CPU."""
        config = _load_json_file(active_settings.cura_config_path, "config")
        raw_thresholds = _load_json_file(active_settings.cura_thresholds_path, "thresholds")

        try:
            architectures = tuple(config["architectures"])
            ensemble_type = str(config["ensemble_type"])
            num_classes = int(config["num_classes"])
            diseases = tuple(config["diseases"])
            input_size = (int(config["input_size"][0]), int(config["input_size"][1]))
            norm = config["normalization"]
            mean = (float(norm["mean"][0]), float(norm["mean"][1]), float(norm["mean"][2]))
            std = (float(norm["std"][0]), float(norm["std"][1]), float(norm["std"][2]))
            dropout_p = float(config.get("dropout_p", 0.2))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ModelLoadError(
                f"Malformed Cura configuration in '{active_settings.cura_config_path}': {exc}"
            ) from exc

        if len(diseases) != num_classes:
            raise ModelLoadError(
                f"Disease count ({len(diseases)}) does not match num_classes ({num_classes})."
            )
        if ensemble_type != "simple_average":
            raise ModelLoadError(f"Unsupported ensemble_type: '{ensemble_type}'")

        thresholds: dict[str, float] = {}
        missing_thresholds = [d for d in diseases if d not in raw_thresholds]
        if missing_thresholds:
            raise ModelLoadError(
                f"Missing thresholds for diseases: {', '.join(missing_thresholds)}"
            )
        for disease in diseases:
            try:
                thresholds[disease] = float(raw_thresholds[disease])
            except (TypeError, ValueError) as exc:
                raise ModelLoadError(
                    f"Invalid threshold value for '{disease}': {raw_thresholds[disease]!r}"
                ) from exc

        cpu_device = torch.device("cpu")
        loaded_models: dict[str, nn.Module] = {}

        for arch in architectures:
            filename = CHECKPOINT_FILENAMES.get(arch)
            if filename is None:
                raise ModelLoadError(f"No checkpoint mapping defined for architecture '{arch}'")
            checkpoint_path = active_settings.cura_model_dir / filename
            loaded_models[arch] = _build_and_load_model(
                architecture=arch,
                checkpoint_path=checkpoint_path,
                num_classes=num_classes,
                dropout_p=dropout_p,
                device=cpu_device,
            )

        return CuraModelBundle(
            model_name="Cura Chest X-ray Ensemble (DenseNet121 + DenseNet169 + ConvNeXt-Tiny)",
            ensemble_type=ensemble_type,
            architectures=architectures,
            models=loaded_models,
            diseases=diseases,
            thresholds=thresholds,
            input_size=input_size,
            normalization_mean=mean,
            normalization_std=std,
            dropout_p=dropout_p,
            device="cpu",
        )


def get_cura_model_bundle(settings: Settings | None = None) -> CuraModelBundle:
    """Convenience accessor for the lazily loaded Cura ensemble."""
    return CuraModelLoader.load(settings=settings)
