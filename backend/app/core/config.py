"""Application configuration for Phase 2 AI inference and paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
ENV_FILE = BACKEND_DIR / ".env"

if ENV_FILE.is_file():
    load_dotenv(dotenv_path=ENV_FILE, override=False)


def _resolve_backend_path(raw_path: str) -> Path:
    """Resolve a path relative to the backend root directory when not absolute."""
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (BACKEND_DIR / path).resolve()


@dataclass(frozen=True)
class Settings:
    """Typed runtime settings loaded from environment variables."""

    device: str
    cura_model_dir: Path
    cura_config_path: Path
    cura_thresholds_path: Path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache application settings from environment / `.env`."""
    device = os.getenv("DEVICE", "cpu").strip().lower() or "cpu"
    cura_model_dir = _resolve_backend_path(os.getenv("CURA_MODEL_DIR", "models/cura"))

    raw_config_path = os.getenv("CURA_CONFIG_PATH")
    cura_config_path = (
        _resolve_backend_path(raw_config_path)
        if raw_config_path
        else cura_model_dir / "config.json"
    )

    raw_thresholds_path = os.getenv("CURA_THRESHOLDS_PATH")
    cura_thresholds_path = (
        _resolve_backend_path(raw_thresholds_path)
        if raw_thresholds_path
        else cura_model_dir / "ensemble_thresholds.json"
    )

    return Settings(
        device=device,
        cura_model_dir=cura_model_dir,
        cura_config_path=cura_config_path,
        cura_thresholds_path=cura_thresholds_path,
    )


settings = get_settings()
