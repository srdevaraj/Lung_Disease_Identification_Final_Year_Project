"""Application service coordinating context building, local LLM inference, grounding validation, fallback, and persistence."""

from __future__ import annotations

import time
import uuid

from app.core.config import get_settings
from app.core.exceptions import AnalysisNotFoundError, ReportNotFoundError
from app.core.logging import get_logger
from app.models.generated_report import GeneratedReport
from app.repositories.report_repository import ReportRepository
from app.repositories.xray_repository import XrayRepository
from app.schemas.report import (
    AnalysisReportsResponse,
    ReportListItemSchema,
    ReportResponse,
)
from app.schemas.xray import DiseasePredictionSchema, FinalResultDetailsSchema
from app.services.ai.base_report_generator import BaseReportGenerator
from app.services.ai.local_llm_service import LocalLLMReportService
from app.services.report_grounding import (
    REPORT_TITLE,
    assemble_full_report_text,
    build_deterministic_fallback_narrative,
    build_deterministic_report_context,
    build_final_result_and_conclusion,
    validate_llm_narrative,
)

logger = get_logger("app.services.report")


def _extract_full_text_section(full_text: str, heading: str, next_heading: str) -> str:
    """Extract an optional section stored inside `full_report_text` cleanly."""
    if not full_text:
        return ""
    marker = f"\n{heading}\n{'-' * len(heading)}\n"
    idx = full_text.find(marker)
    if idx == -1:
        return ""
    start = idx + len(marker)
    end_marker = f"\n\n{next_heading}\n{'-' * len(next_heading)}\n"
    end_idx = full_text.find(end_marker, start)
    if end_idx == -1:
        return full_text[start:].strip()
    return full_text[start:end_idx].strip()


def _to_report_response(record: GeneratedReport) -> ReportResponse:
    """Map a persisted GeneratedReport ORM row into the API response schema."""
    margin = float(get_settings().near_threshold_margin)
    raw_snapshot = list(record.predictions_snapshot or [])
    predictions = [
        DiseasePredictionSchema(
            disease_name=str(item["disease_name"]),
            probability=float(item["probability"]),
            threshold=float(item["threshold"]),
            predicted=bool(item["predicted"]),
            status=str(item["status"]),
            near_threshold=(
                bool(item.get("near_threshold", False))
                or (
                    not bool(item["predicted"])
                    and 0.0 < (float(item["threshold"]) - float(item["probability"])) <= margin
                )
            ),
            distance_from_threshold=round(
                float(item["probability"]) - float(item["threshold"]), 6
            ),
        )
        for item in raw_snapshot
    ]
    unified = build_final_result_and_conclusion(
        predictions_snapshot=[p.model_dump() for p in predictions],
        near_threshold_margin=margin,
    )
    persisted_final = _extract_full_text_section(
        record.full_report_text or "", "FINAL RESULT", "CONCLUSION"
    )
    persisted_conclusion = _extract_full_text_section(
        record.full_report_text or "", "CONCLUSION", "LIMITATIONS"
    )
    return ReportResponse(
        report_id=record.id,
        analysis_id=record.analysis_id,
        user_id=record.user_id,
        report_title=record.report_title,
        report_status="generated" if record.report_status == "generated" else "fallback",
        generation_mode=(
            "llm_assisted"
            if record.generation_mode == "llm_assisted"
            else "deterministic_fallback"
        ),
        model_name=record.model_name,
        clinical_context_summary=record.clinical_context_summary,
        findings_section=record.findings_section,
        impression_section=record.impression_section,
        positive_findings=list(record.positive_findings or []),
        predictions_snapshot=predictions,
        gradcam_summary=record.gradcam_summary,
        limitations_section=record.limitations_section,
        disclaimer=record.disclaimer,
        full_report_text=record.full_report_text,
        validation_passed=bool(record.validation_passed),
        validation_notes=list(record.validation_notes or []),
        generation_time_ms=float(record.generation_time_ms),
        prompt_tokens=record.prompt_tokens,
        completion_tokens=record.completion_tokens,
        created_at=record.created_at,
        classification_status=unified.classification_status,
        operating_profile=unified.operating_profile,
        operating_profile_label=unified.operating_profile_label,
        borderline_findings=unified.borderline_findings,
        final_result_summary=persisted_final or unified.final_result_summary,
        conclusion_section=persisted_conclusion or unified.conclusion_text,
        final_result_details=FinalResultDetailsSchema(
            classification_status=unified.classification_status,
            status_description=unified.status_description,
            operating_profile=unified.operating_profile,
            operating_profile_label=unified.operating_profile_label,
            operating_profile_explanation=unified.operating_profile_explanation,
            flagged_count=unified.flagged_count,
            evaluated_count=unified.evaluated_count,
            flagged_items=unified.flagged_items,
            near_threshold_items=unified.near_threshold_items,
            glossary_items=unified.glossary_items,
        ),
    )


class ReportService:
    """Generates, validates, persists, and retrieves preliminary radiology draft reports."""

    def __init__(
        self,
        report_repository: ReportRepository,
        xray_repository: XrayRepository,
        generator: BaseReportGenerator | None = None,
    ) -> None:
        self._report_repository = report_repository
        self._xray_repository = xray_repository
        self._generator = generator or LocalLLMReportService()

    def generate_report(
        self,
        analysis_id: uuid.UUID,
        user_id: uuid.UUID,
        force_regenerate: bool = True,
        quality_warnings: list[str] | None = None,
    ) -> ReportResponse:
        """Generate (or return cached) preliminary draft report for a user-owned analysis."""
        analysis = self._xray_repository.get_analysis_by_id(
            analysis_id=analysis_id,
            user_id=user_id,
        )
        if analysis is None:
            raise AnalysisNotFoundError(
                f"X-ray analysis '{analysis_id}' was not found for this account."
            )

        if not force_regenerate:
            existing = self._report_repository.get_latest_for_analysis(
                analysis_id=analysis_id,
                user_id=user_id,
            )
            if existing is not None:
                return _to_report_response(existing)

        started = time.perf_counter()
        context = build_deterministic_report_context(
            analysis,
            quality_warnings=quality_warnings,
        )
        llm_result = self._generator.generate_narrative(context.llm_input_payload)

        validation = (
            validate_llm_narrative(llm_result.parsed_json, context)
            if llm_result.error_reason is None
            else None
        )

        if validation is not None and validation.passed:
            generation_mode = "llm_assisted"
            report_status = "generated"
            model_name = llm_result.model_name
            findings_narrative = validation.findings_narrative
            impression_narrative = validation.impression_narrative
            validation_passed = True
            validation_notes = list(validation.notes)
        else:
            generation_mode = "deterministic_fallback"
            report_status = "fallback"
            model_name = f"deterministic-template (fallback from {llm_result.model_name})"
            findings_narrative, impression_narrative = build_deterministic_fallback_narrative(
                context
            )
            validation_passed = False
            validation_notes = []
            if llm_result.error_reason:
                validation_notes.append(llm_result.error_reason)
            if validation is not None:
                validation_notes.extend(validation.notes)
            if not validation_notes:
                validation_notes.append("Used deterministic template fallback.")
            logger.warning(
                "Report generation fell back to deterministic template for analysis %s: %s",
                analysis_id,
                "; ".join(validation_notes),
            )

        full_report_text = assemble_full_report_text(
            context=context,
            findings_narrative=findings_narrative,
            impression_narrative=impression_narrative,
            generation_mode=generation_mode,
            model_name=model_name,
        )
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)

        record = GeneratedReport(
            analysis_id=analysis.id,
            user_id=user_id,
            report_title=REPORT_TITLE,
            report_status=report_status,
            generation_mode=generation_mode,
            model_name=model_name,
            clinical_context_summary=context.clinical_context_summary,
            findings_section=findings_narrative,
            impression_section=impression_narrative,
            positive_findings=context.positive_findings,
            predictions_snapshot=context.predictions_snapshot,
            gradcam_summary=context.gradcam_summary,
            limitations_section=context.limitations_section,
            disclaimer=context.disclaimer,
            full_report_text=full_report_text,
            validation_passed=validation_passed,
            validation_notes=validation_notes,
            generation_time_ms=max(total_ms, llm_result.generation_time_ms),
            prompt_tokens=llm_result.prompt_tokens,
            completion_tokens=llm_result.completion_tokens,
        )
        persisted = self._report_repository.create_report(record)
        return _to_report_response(persisted)

    def get_report(
        self,
        report_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> ReportResponse:
        """Retrieve a generated report belonging to `user_id`."""
        record = self._report_repository.get_report_by_id(
            report_id=report_id,
            user_id=user_id,
        )
        if record is None:
            raise ReportNotFoundError(
                f"Generated report '{report_id}' was not found for this account."
            )
        return _to_report_response(record)

    def get_latest_report_for_analysis(
        self,
        analysis_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> ReportResponse:
        """Retrieve the latest generated report for a user-owned analysis."""
        analysis = self._xray_repository.get_analysis_by_id(
            analysis_id=analysis_id,
            user_id=user_id,
        )
        if analysis is None:
            raise AnalysisNotFoundError(
                f"X-ray analysis '{analysis_id}' was not found for this account."
            )

        record = self._report_repository.get_latest_for_analysis(
            analysis_id=analysis_id,
            user_id=user_id,
        )
        if record is None:
            raise ReportNotFoundError(
                f"No generated report exists yet for analysis '{analysis_id}'."
            )
        return _to_report_response(record)

    def list_reports_for_analysis(
        self,
        analysis_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> AnalysisReportsResponse:
        """List all generated draft reports for a user-owned analysis."""
        analysis = self._xray_repository.get_analysis_by_id(
            analysis_id=analysis_id,
            user_id=user_id,
        )
        if analysis is None:
            raise AnalysisNotFoundError(
                f"X-ray analysis '{analysis_id}' was not found for this account."
            )

        records = self._report_repository.list_for_analysis(
            analysis_id=analysis_id,
            user_id=user_id,
        )
        items = [
            ReportListItemSchema(
                report_id=rec.id,
                analysis_id=rec.analysis_id,
                report_status=rec.report_status,
                generation_mode=rec.generation_mode,
                model_name=rec.model_name,
                positive_findings=list(rec.positive_findings or []),
                validation_passed=bool(rec.validation_passed),
                generation_time_ms=float(rec.generation_time_ms),
                created_at=rec.created_at,
            )
            for rec in records
        ]
        return AnalysisReportsResponse(
            analysis_id=analysis_id,
            total_reports=len(items),
            reports=items,
        )
