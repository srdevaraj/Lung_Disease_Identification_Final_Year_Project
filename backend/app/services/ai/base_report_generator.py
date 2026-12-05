"""Abstract interface for local or future radiology report narrative generators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class NarrativeGenerationResult:
    """Raw structured narrative output returned by a report generator implementation."""

    model_name: str
    raw_text: str
    parsed_json: dict[str, Any] | None = None
    generation_time_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error_reason: str | None = None
    notes: list[str] = field(default_factory=list)


class BaseReportGenerator(Protocol):
    """Protocol implemented by local LLM and future report generator backends."""

    def is_loaded(self) -> bool:
        """Return whether the underlying model runtime is currently resident in memory."""
        ...

    def unload_model(self) -> None:
        """Release the underlying model runtime and reclaim RAM."""
        ...

    def generate_narrative(
        self, structured_context: dict[str, Any]
    ) -> NarrativeGenerationResult:
        """Generate a raw JSON narrative payload constrained to `structured_context`."""
        ...
