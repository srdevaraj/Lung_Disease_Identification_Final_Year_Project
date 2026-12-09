"""Lazy CPU-only llama-cpp-python service for local Qwen2.5-1.5B-Instruct inference."""

from __future__ import annotations

import gc
import json
import threading
import time
from typing import TYPE_CHECKING, Any

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.services.ai.base_report_generator import NarrativeGenerationResult

if TYPE_CHECKING:
    from llama_cpp import Llama

logger = get_logger("app.services.ai.local_llm")

REPORT_SYSTEM_PROMPT = """You summarize automated chest X-ray screening flags into concise non-diagnostic decision-support text.
Return ONLY a JSON object with two string keys: "findings_narrative" and "impression_narrative".

Instructions:
- Write 1 to 2 neutral screening sentences for each key.
- Explicitly name the exact category string(s) from "positive_findings" inside BOTH "findings_narrative" and "impression_narrative".
- If "positive_findings" is empty and "borderline_findings" is non-empty, note that no category crossed threshold while stating that the "borderline_findings" category(s) were near threshold and require careful review (never call them confirmed or above threshold).
- If both "positive_findings" and "borderline_findings" are empty, state that all evaluated screening categories were below decision threshold.
- State that independent review by a qualified clinician is required.
- Omit any spatial anatomy, body side, numeric values, patient details, clinical history, or next steps."""


def _parse_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object strictly from LLM output, stripping optional code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
    except ValueError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except ValueError:
            return None

    return parsed if isinstance(parsed, dict) else None


class LocalLLMReportService:
    """Manages lazy loading, CPU inference, and explicit unloading of the local GGUF LLM."""

    _lock = threading.Lock()
    _llm: Llama | None = None
    _loaded_path: str | None = None

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    @classmethod
    def is_loaded(cls) -> bool:
        """Return True if a Llama model instance is currently cached in memory."""
        with cls._lock:
            return cls._llm is not None

    @classmethod
    def unload_model(cls) -> None:
        """Close and release any cached Llama instance to free CPU RAM."""
        with cls._lock:
            if cls._llm is not None:
                try:
                    cls._llm.close()
                except Exception:
                    pass
                cls._llm = None
                cls._loaded_path = None
                gc.collect()
                logger.info("Unloaded local LLM report generator from memory.")

    def _get_or_load_model_locked(self) -> Llama:
        """Load the GGUF model lazily on CPU. Caller must hold `self._lock`."""
        model_path = self._settings.report_model_path
        resolved_str = str(model_path)

        if (
            LocalLLMReportService._llm is not None
            and LocalLLMReportService._loaded_path == resolved_str
        ):
            return LocalLLMReportService._llm

        if LocalLLMReportService._llm is not None:
            try:
                LocalLLMReportService._llm.close()
            except Exception:
                pass
            LocalLLMReportService._llm = None
            LocalLLMReportService._loaded_path = None
            gc.collect()

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Local report LLM model file not found: {model_path}"
            )

        from llama_cpp import Llama

        logger.info(
            "Lazy-loading local report LLM on CPU (model=%s, n_ctx=%d, n_threads=%d)",
            self._settings.report_model_name,
            self._settings.report_llm_ctx,
            self._settings.report_llm_threads,
        )
        LocalLLMReportService._llm = Llama(
            model_path=resolved_str,
            n_ctx=self._settings.report_llm_ctx,
            n_threads=self._settings.report_llm_threads,
            n_gpu_layers=0,
            use_mmap=True,
            verbose=False,
        )
        LocalLLMReportService._loaded_path = resolved_str
        return LocalLLMReportService._llm

    def load_model(self) -> Llama:
        """Explicitly trigger lazy model loading into memory."""
        with self._lock:
            return self._get_or_load_model_locked()

    def generate_narrative(
        self, structured_context: dict[str, Any]
    ) -> NarrativeGenerationResult:
        """Run constrained JSON generation on CPU from deterministic structured context."""
        started = time.perf_counter()
        raw_text = ""
        prompt_tokens: int | None = None
        completion_tokens: int | None = None

        try:
            with self._lock:
                llm = self._get_or_load_model_locked()
                try:
                    response = llm.create_chat_completion(
                        messages=[
                            {"role": "system", "content": REPORT_SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": (
                                    "Draft JSON findings_narrative and impression_narrative strictly "
                                    "from this verified screening summary:\n"
                                    + json.dumps(structured_context, separators=(",", ":"))
                                ),
                            },
                        ],
                        max_tokens=self._settings.report_llm_max_tokens,
                        temperature=self._settings.report_llm_temperature,
                        response_format={"type": "json_object"},
                    )
                finally:
                    if self._settings.report_llm_unload_after_generation:
                        try:
                            llm.close()
                        except Exception:
                            pass
                        LocalLLMReportService._llm = None
                        LocalLLMReportService._loaded_path = None
                        gc.collect()

            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            choices = response.get("choices") or []
            if choices:
                raw_text = str(choices[0].get("message", {}).get("content", "") or "")
            usage = response.get("usage") or {}
            if isinstance(usage.get("prompt_tokens"), int):
                prompt_tokens = usage["prompt_tokens"]
            if isinstance(usage.get("completion_tokens"), int):
                completion_tokens = usage["completion_tokens"]

            parsed = _parse_json_object(raw_text)
            return NarrativeGenerationResult(
                model_name=self._settings.report_model_name,
                raw_text=raw_text,
                parsed_json=parsed,
                generation_time_ms=elapsed_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                error_reason=None if parsed is not None else "LLM output was not valid JSON.",
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning(
                "Local LLM report generation failed (%s): %s",
                type(exc).__name__,
                exc,
            )
            return NarrativeGenerationResult(
                model_name=self._settings.report_model_name,
                raw_text=raw_text,
                parsed_json=None,
                generation_time_ms=elapsed_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                error_reason=f"{type(exc).__name__}: {exc}",
            )
