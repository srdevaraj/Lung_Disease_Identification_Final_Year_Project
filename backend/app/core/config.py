"""Application configuration loaded from `.env` and environment variables."""

from __future__ import annotations

import json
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


def _parse_bool(raw_value: str | None, default: bool = False) -> bool:
    """Parse common boolean environment string values."""
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_cors_origins(raw_value: str | None) -> tuple[str, ...]:
    """Parse CORS origins from a JSON array string or comma-separated list."""
    default = ("http://localhost:5173", "http://127.0.0.1:5173")
    if not raw_value or not raw_value.strip():
        return default
    text = raw_value.strip()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return tuple(str(item).strip() for item in parsed if str(item).strip())
        except ValueError:
            pass
    return tuple(item.strip() for item in text.split(",") if item.strip()) or default


@dataclass(frozen=True)
class Settings:
    """Typed runtime settings loaded from environment variables."""

    device: str
    cura_model_dir: Path
    cura_config_path: Path
    cura_thresholds_path: Path
    app_name: str = "Chest X-Ray GenAI System"
    app_env: str = "development"
    debug: bool = True
    app_version: str = "0.1.0"
    api_version: str = "v1"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    max_upload_size_mb: int = 10
    database_url: str = ""
    jwt_secret_key: str = ""
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    report_model_path: Path = BACKEND_DIR / "models" / "llm" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    report_model_name: str = "Qwen2.5-1.5B-Instruct (Q4_K_M)"
    report_llm_ctx: int = 1024
    report_llm_max_tokens: int = 240
    report_llm_threads: int = 4
    report_llm_temperature: float = 0.1
    report_llm_unload_after_generation: bool = True
    cura_screening_profile_path: Path = (
        BACKEND_DIR / "models" / "cura" / "screening_profile_v1.json"
    )
    near_threshold_margin: float = 0.10
    default_operating_profile: str = "official_baseline"


def _parse_positive_int(raw_value: str | None, default: int) -> int:
    """Parse a positive integer environment value with safe fallback."""
    if raw_value is None or not raw_value.strip():
        return default
    try:
        parsed = int(raw_value.strip())
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def _parse_non_negative_float(raw_value: str | None, default: float) -> float:
    """Parse a non-negative float environment value with safe fallback."""
    if raw_value is None or not raw_value.strip():
        return default
    try:
        parsed = float(raw_value.strip())
        return parsed if parsed >= 0.0 else default
    except ValueError:
        return default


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

    api_v1_prefix = os.getenv("API_V1_PREFIX", "/api/v1").strip() or "/api/v1"
    if not api_v1_prefix.startswith("/"):
        api_v1_prefix = f"/{api_v1_prefix}"

    return Settings(
        device=device,
        cura_model_dir=cura_model_dir,
        cura_config_path=cura_config_path,
        cura_thresholds_path=cura_thresholds_path,
        app_name=os.getenv("APP_NAME", "Chest X-Ray GenAI System").strip()
        or "Chest X-Ray GenAI System",
        app_env=os.getenv("APP_ENV", "development").strip() or "development",
        debug=_parse_bool(os.getenv("DEBUG"), default=True),
        app_version=os.getenv("APP_VERSION", "0.1.0").strip() or "0.1.0",
        api_version="v1",
        api_v1_prefix=api_v1_prefix.rstrip("/"),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        cors_origins=_parse_cors_origins(os.getenv("CORS_ORIGINS")),
        max_upload_size_mb=_parse_positive_int(os.getenv("MAX_UPLOAD_SIZE_MB"), default=10),
        database_url=os.getenv("DATABASE_URL", "").strip(),
        jwt_secret_key=(
            os.getenv("JWT_SECRET_KEY") or os.getenv("SECRET_KEY") or ""
        ).strip(),
        jwt_algorithm=(
            os.getenv("JWT_ALGORITHM") or os.getenv("ALGORITHM") or "HS256"
        ).strip()
        or "HS256",
        access_token_expire_minutes=_parse_positive_int(
            os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES"), default=60
        ),
        report_model_path=_resolve_backend_path(
            os.getenv(
                "REPORT_LLM_MODEL_PATH",
                "models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            )
        ),
        report_model_name=os.getenv(
            "REPORT_LLM_MODEL_NAME",
            "Qwen2.5-1.5B-Instruct (Q4_K_M)",
        ).strip()
        or "Qwen2.5-1.5B-Instruct (Q4_K_M)",
        report_llm_ctx=_parse_positive_int(os.getenv("REPORT_LLM_CTX"), default=1024),
        report_llm_max_tokens=_parse_positive_int(
            os.getenv("REPORT_LLM_MAX_TOKENS"), default=240
        ),
        report_llm_threads=_parse_positive_int(
            os.getenv("REPORT_LLM_THREADS"), default=4
        ),
        report_llm_temperature=_parse_non_negative_float(
            os.getenv("REPORT_LLM_TEMPERATURE"), default=0.1
        ),
        report_llm_unload_after_generation=_parse_bool(
            os.getenv("REPORT_LLM_UNLOAD_AFTER_GENERATION"), default=True
        ),
        cura_screening_profile_path=(
            _resolve_backend_path(os.getenv("CURA_SCREENING_PROFILE_PATH"))
            if os.getenv("CURA_SCREENING_PROFILE_PATH")
            else cura_model_dir / "screening_profile_v1.json"
        ),
        near_threshold_margin=min(
            0.50,
            _parse_non_negative_float(os.getenv("NEAR_THRESHOLD_MARGIN"), default=0.10),
        ),
        default_operating_profile=(
            os.getenv("DEFAULT_OPERATING_PROFILE", "official_baseline").strip()
            or "official_baseline"
        ),
    )


settings = get_settings()
