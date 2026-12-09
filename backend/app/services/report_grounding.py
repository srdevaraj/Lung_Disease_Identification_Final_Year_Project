"""Deterministic context building, grounding validation, and template fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.core.config import get_settings
from app.models.xray_analysis import XrayAnalysis

REPORT_TITLE = "AI-Assisted Chest X-Ray Preliminary Draft Report"

REPORT_NON_DIAGNOSTIC_DISCLAIMER = (
    "NON-DIAGNOSTIC AI-ASSISTED PRELIMINARY DRAFT: This report was generated automatically "
    "from neural classification probabilities and threshold rules for decision-support and "
    "research purposes only. It is NOT a confirmed medical diagnosis, clinical interpretation, "
    "or substitute for evaluation by a qualified radiologist or physician."
)

# Canonical Cura 14 thoracic labels and lowercased surface/clinical variants.
# Used both to resolve mentions accurately and to catch ungrounded pathology claims.
CANONICAL_DISEASE_TERMS: dict[str, tuple[str, ...]] = {
    "Atelectasis": ("atelectasis", "atelectatic"),
    "Cardiomegaly": ("cardiomegaly", "enlarged heart", "cardiac enlargement", "enlarged cardiac"),
    "Consolidation": ("consolidation", "consolidative", "airspace opacity"),
    "Edema": ("edema", "pulmonary edema"),
    "Effusion": ("effusion", "pleural effusion", "pleural fluid"),
    "Emphysema": ("emphysema", "emphysematous"),
    "Fibrosis": ("fibrosis", "fibrotic", "interstitial scarring"),
    "Hernia": ("hernia", "hiatal hernia"),
    "Infiltration": ("infiltration", "infiltrate", "infiltrates"),
    "Mass": ("mass", "pulmonary mass", "lung mass"),
    "Nodule": ("nodule", "nodules", "pulmonary nodule", "lung nodule"),
    "Pleural_Thickening": ("pleural thickening", "pleural_thickening"),
    "Pneumonia": ("pneumonia", "pneumonic"),
    "Pneumothorax": ("pneumothorax",),
}

# Thoracic pathologies outside Cura's 14 labels that an LLM must never hallucinate.
UNSUPPORTED_PATHOLOGY_TERMS: tuple[str, ...] = (
    "fracture",
    "rib fracture",
    "clavicle fracture",
    "calcification",
    "cavitation",
    "tuberculosis",
    "malignancy",
    "carcinoma",
    "cancer",
    "metastasis",
    "metastases",
    "aortic dissection",
    "pericardial effusion",
    "bronchiectasis",
    "hyperinflation",
    "scoliosis",
    "kyphosis",
)

# Anatomical laterality/lobe claims that Cura global classification cannot substantiate.
UNGROUNDED_ANATOMY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bleft\b", re.IGNORECASE),
    re.compile(r"\bright\b", re.IGNORECASE),
    re.compile(r"\bbilateral(?:ly)?\b", re.IGNORECASE),
    re.compile(r"\bunilateral(?:ly)?\b", re.IGNORECASE),
    re.compile(r"\bapical\b", re.IGNORECASE),
    re.compile(r"\bbasilar\b", re.IGNORECASE),
    re.compile(r"\bretrocardiac\b", re.IGNORECASE),
    re.compile(r"\bcostophrenic\b", re.IGNORECASE),
    re.compile(r"\bupper\s+(?:lobe|zone)\b", re.IGNORECASE),
    re.compile(r"\bmiddle\s+(?:lobe|zone)\b", re.IGNORECASE),
    re.compile(r"\blower\s+(?:lobe|zone)\b", re.IGNORECASE),
    re.compile(r"\bmediastinal\s+shift\b", re.IGNORECASE),
    re.compile(r"\btracheal\s+deviation\b", re.IGNORECASE),
)

# Fabricated patient/temporal/clinical/prescriptive assertions.
UNGROUNDED_CLINICAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("invented patient demographics", re.compile(r"\b(?:\d+[- ]year[- ]old|male|female|pediatric|elderly|dob|mrn)\b", re.IGNORECASE)),
    ("invented prior comparison", re.compile(r"\b(?:prior\s+(?:exam|study|radiograph|xray|x-ray|image)|previous\s+(?:exam|study|radiograph)|compared\s+(?:with|to)|interval\s+(?:change|increase|decrease)|unchanged\s+since|worsened|improved)\b", re.IGNORECASE)),
    ("invented clinical symptoms/history", re.compile(r"\b(?:fever|cough|dyspnea|shortness\s+of\s+breath|chest\s+pain|trauma|post[- ]?op|postoperative|intubated|tube|catheter|pacemaker)\b", re.IGNORECASE)),
    ("definitive diagnostic claim", re.compile(r"\b(?:confirmed\s+diagnosis|definitive(?:ly)?\s+(?:shows?|diagnos|indicates?)|diagnostic\s+of|proves?|establishes?)\b", re.IGNORECASE)),
    ("invented clinical recommendation/treatment", re.compile(r"\b(?:recommend(?:ed|s|ing)?\s+(?:ct|biopsy|antibiotics|therapy|surgery|admission|follow[- ]?up)|prescribe|initiate\s+treatment)\b", re.IGNORECASE)),
)

# Numbers/measurements/percentages belong exclusively in deterministic structured fields.
NUMERIC_OR_MEASUREMENT_PATTERN = re.compile(
    r"(?:\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?\s*(?:cm|mm|ml|prob|threshold)\b|\b0\.\d+\b)",
    re.IGNORECASE,
)

# Unqualified normal-exam claims disallowed when any threshold was crossed.
FALSE_NORMAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bnormal\s+chest\b", re.IGNORECASE),
    re.compile(r"\bno\s+acute\s+(?:cardiopulmonary|pulmonary|thoracic)\b", re.IGNORECASE),
    re.compile(r"\bunremarkable\s+(?:chest|radiograph|lungs?)\b", re.IGNORECASE),
    re.compile(r"\bclear\s+lungs\b", re.IGNORECASE),
    re.compile(r"\bno\s+abnormalities\s+(?:detected|identified|seen|found)\b", re.IGNORECASE),
    re.compile(r"\bno\s+significant\s+(?:findings|abnormalit(?:y|ies))\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class DeterministicReportContext:
    """Code-computed clinical, quantitative, and limitation context for an analysis."""

    analysis_id: str
    positive_findings: list[str]
    predictions_snapshot: list[dict[str, Any]]
    clinical_context_summary: str
    gradcam_summary: str
    limitations_section: str
    disclaimer: str
    llm_input_payload: dict[str, Any]
    borderline_findings: list[str] = field(default_factory=list)
    classification_status: str = "NO_THRESHOLD_CROSSED"
    near_threshold_margin: float = 0.10


@dataclass(frozen=True)
class ValidationOutcome:
    """Result of multi-layer grounding validation on generated LLM JSON."""

    passed: bool
    findings_narrative: str
    impression_narrative: str
    notes: list[str]


def format_disease_label(disease_name: str) -> str:
    """Format canonical underscore disease names cleanly for prose."""
    return disease_name.replace("_", " ")


def _resolve_canonical_mentions(text: str) -> set[str]:
    """Return canonical Cura disease names explicitly referenced in `text`."""
    mentioned: set[str] = set()
    lowered = text.lower()
    for canonical, variants in CANONICAL_DISEASE_TERMS.items():
        for variant in variants:
            pattern = re.compile(rf"\b{re.escape(variant)}\b", re.IGNORECASE)
            if pattern.search(lowered):
                mentioned.add(canonical)
                break
    return mentioned


def _is_negated_only(text: str, disease_name: str) -> bool:
    """Return True if all mentions of `disease_name` in `text` appear inside a negation clause."""
    variants = CANONICAL_DISEASE_TERMS.get(disease_name, (disease_name.lower(),))
    negation_prefix = r"(?:no|not|without|absence of|negative for|none of|below threshold for|did not cross(?:\s+threshold)?(?:\s+for)?)\b[^.]{0,40}"
    saw_any = False
    for variant in variants:
        for match in re.finditer(rf"\b{re.escape(variant)}\b", text, re.IGNORECASE):
            saw_any = True
            window_start = max(0, match.start() - 55)
            prefix_slice = text[window_start : match.start()]
            if not re.search(negation_prefix, prefix_slice, re.IGNORECASE):
                return False
    return saw_any


def build_deterministic_report_context(analysis: XrayAnalysis) -> DeterministicReportContext:
    """Construct code-verified context, probabilities snapshot, Grad-CAM note, and limitations."""
    settings = get_settings()
    margin = float(settings.near_threshold_margin)
    sorted_predictions = sorted(
        analysis.predictions,
        key=lambda item: float(item.prediction_score),
        reverse=True,
    )

    predictions_snapshot: list[dict[str, Any]] = []
    positive_findings: list[str] = []
    borderline_findings: list[str] = []
    for pred in sorted_predictions:
        score = round(float(pred.prediction_score), 6)
        thresh = round(float(pred.threshold), 6)
        is_positive = bool(pred.predicted)
        dist = round(score - thresh, 6)
        is_near = (not is_positive) and (0.0 < (thresh - score) <= margin)
        if is_positive:
            positive_findings.append(pred.disease_name)
        elif is_near:
            borderline_findings.append(pred.disease_name)
        predictions_snapshot.append(
            {
                "disease_name": pred.disease_name,
                "probability": score,
                "threshold": thresh,
                "predicted": is_positive,
                "status": pred.status,
                "near_threshold": is_near,
                "distance_from_threshold": dist,
            }
        )

    total_evaluated = len(predictions_snapshot)
    pos_count = len(positive_findings)
    borderline_count = len(borderline_findings)
    neg_count = max(0, total_evaluated - pos_count)

    positive_display = [format_disease_label(item) for item in positive_findings]
    borderline_display = [format_disease_label(item) for item in borderline_findings]
    architectures_text = ", ".join(analysis.architectures) if analysis.architectures else "Cura ensemble"

    if pos_count > 0:
        classification_status = "DISEASE_PREDICTED"
        findings_clause = (
            f"{pos_count} of {total_evaluated} evaluated thoracic categories crossed model-specific "
            f"decision thresholds ({', '.join(positive_display)})."
        )
    elif borderline_count > 0:
        classification_status = "BORDERLINE"
        findings_clause = (
            f"0 of {total_evaluated} evaluated thoracic categories crossed their configured thresholds, "
            f"but {borderline_count} category(s) fell within the near-threshold borderline margin "
            f"({', '.join(borderline_display)})."
        )
    else:
        classification_status = "NO_THRESHOLD_CROSSED"
        findings_clause = (
            f"0 of {total_evaluated} evaluated thoracic categories crossed model-specific "
            "decision thresholds."
        )

    clinical_context_summary = (
        f"Automated chest radiograph input ({analysis.image_format}, "
        f"{analysis.image_width}x{analysis.image_height} px) evaluated by {analysis.model_name} "
        f"({architectures_text}) on {analysis.device.upper()} in {analysis.inference_time_ms:.1f} ms. "
        f"Result state: {classification_status}. {findings_clause} Remaining {neg_count} categories were below threshold."
    )

    if analysis.gradcam_generated and analysis.gradcam_disease:
        cam_arch = ", ".join(analysis.gradcam_architectures) if analysis.gradcam_architectures else "ensemble"
        gradcam_summary = (
            f"Grad-CAM attention visualization was generated for "
            f"{format_disease_label(analysis.gradcam_disease)} "
            f"({analysis.gradcam_granularity or 'ensemble'} via {cam_arch}). "
            "Heatmaps highlight relative class-logit spatial attention only and do not represent "
            "medically verified lesion segmentation or exact anatomic localization."
        )
    elif analysis.gradcam_requested and analysis.gradcam_reason:
        gradcam_summary = f"Grad-CAM was requested but not generated: {analysis.gradcam_reason}"
    else:
        gradcam_summary = "Grad-CAM attention visualization was not generated for this analysis."

    limitations_section = (
        "Technical and Clinical Limitations: "
        "(1) Automated predictions reflect learned dataset probabilities across 14 thoracic labels "
        "and are NOT confirmed diagnoses; (2) No patient age, sex, clinical symptoms, laboratory data, "
        "or prior imaging comparisons were available to the model; (3) Global multi-label outputs do not "
        "specify laterality (left/right), anatomic lobe, severity grading, or pathologies outside the "
        "14 evaluated categories; (4) Threshold crossings indicate screening priority only and require "
        "confirmation by a qualified clinician reviewing the full diagnostic radiograph."
    )

    llm_input_payload: dict[str, Any] = {
        "classification_status": classification_status,
        "any_threshold_crossed": pos_count > 0,
        "positive_findings": positive_display,
        "borderline_findings": borderline_display,
        "evaluated_category_count": total_evaluated,
        "below_threshold_count": neg_count,
        "gradcam_available": bool(analysis.gradcam_generated),
        "gradcam_target_disease": (
            format_disease_label(analysis.gradcam_disease)
            if analysis.gradcam_generated and analysis.gradcam_disease
            else None
        ),
    }

    return DeterministicReportContext(
        analysis_id=str(analysis.id),
        positive_findings=positive_findings,
        predictions_snapshot=predictions_snapshot,
        clinical_context_summary=clinical_context_summary,
        gradcam_summary=gradcam_summary,
        limitations_section=limitations_section,
        disclaimer=REPORT_NON_DIAGNOSTIC_DISCLAIMER,
        llm_input_payload=llm_input_payload,
        borderline_findings=borderline_findings,
        classification_status=classification_status,
        near_threshold_margin=margin,
    )


def validate_llm_narrative(
    parsed_json: dict[str, Any] | None,
    context: DeterministicReportContext,
) -> ValidationOutcome:
    """Perform strict structural, entity-grounding, and safety checks on LLM JSON output."""
    if not isinstance(parsed_json, dict):
        return ValidationOutcome(
            passed=False,
            findings_narrative="",
            impression_narrative="",
            notes=["Rejected LLM output: response was not a valid JSON object."],
        )

    findings = parsed_json.get("findings_narrative")
    impression = parsed_json.get("impression_narrative")
    if not isinstance(findings, str) or not isinstance(impression, str):
        return ValidationOutcome(
            passed=False,
            findings_narrative="",
            impression_narrative="",
            notes=["Rejected LLM output: missing string keys 'findings_narrative' or 'impression_narrative'."],
        )

    findings = " ".join(findings.strip().split())
    impression = " ".join(impression.strip().split())
    combined = f"{findings} {impression}".strip()
    reasons: list[str] = []

    if len(findings) < 20 or len(findings) > 900:
        reasons.append(f"findings_narrative length out of bounds ({len(findings)} chars).")
    if len(impression) < 20 or len(impression) > 900:
        reasons.append(f"impression_narrative length out of bounds ({len(impression)} chars).")

    if any(token in combined.lower() for token in ("todo", "<patient", "[insert", "```")):
        reasons.append("Output contained unfilled template or markdown fence artifacts.")

    if NUMERIC_OR_MEASUREMENT_PATTERN.search(combined):
        reasons.append("LLM emitted numeric percentages/measurements/probabilities outside code-generated block.")

    for pattern in UNGROUNDED_ANATOMY_PATTERNS:
        if pattern.search(combined):
            reasons.append(f"LLM introduced ungrounded anatomic/laterality claim matching '{pattern.pattern}'.")
            break

    for label, pattern in UNGROUNDED_CLINICAL_PATTERNS:
        if pattern.search(combined):
            reasons.append(f"LLM introduced {label}.")

    for term in UNSUPPORTED_PATHOLOGY_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", combined, re.IGNORECASE):
            reasons.append(f"LLM mentioned unsupported pathology outside Cura's 14 classes ('{term}').")
            break

    positive_set = set(context.positive_findings)
    borderline_set = set(context.borderline_findings)
    mentioned = _resolve_canonical_mentions(combined)

    for pattern in FALSE_NORMAL_PATTERNS:
        if pattern.search(combined):
            reasons.append(
                "LLM claimed normal or absence of abnormalities, which automated screening cannot establish."
            )
            break

    if positive_set:
        mentioned_in_findings = _resolve_canonical_mentions(findings)
        for extra in sorted(mentioned - positive_set - borderline_set):
            if not _is_negated_only(combined, extra):
                reasons.append(
                    f"LLM affirmed '{extra}' which did not cross threshold in Cura results."
                )

        missing_from_findings = sorted(positive_set - mentioned_in_findings)
        if missing_from_findings:
            reasons.append(
                f"LLM omitted threshold-crossed finding(s) from findings_narrative: {', '.join(missing_from_findings)}."
            )
    elif borderline_set:
        for extra in sorted(mentioned - borderline_set):
            if not _is_negated_only(combined, extra):
                reasons.append(
                    f"LLM positively mentioned '{extra}' even though it neither crossed threshold nor fell near threshold."
                )
        for b_item in sorted(borderline_set):
            variants = "|".join(re.escape(v) for v in CANONICAL_DISEASE_TERMS.get(b_item, (b_item.lower(),)))
            if re.search(rf"(?:crossed\s+(?:the\s+)?threshold|above\s+threshold|positive\s+for)\s+[^.]*(?:{variants})", combined, re.IGNORECASE):
                reasons.append(
                    f"LLM overstated borderline finding '{b_item}' as threshold-crossed."
                )
    else:
        for extra in sorted(mentioned):
            if not _is_negated_only(combined, extra):
                reasons.append(
                    f"LLM positively mentioned '{extra}' even though 0 findings crossed threshold."
                )

    if reasons:
        return ValidationOutcome(
            passed=False,
            findings_narrative="",
            impression_narrative="",
            notes=reasons,
        )

    return ValidationOutcome(
        passed=True,
        findings_narrative=findings,
        impression_narrative=impression,
        notes=["Passed structural JSON schema, entity-reconciliation, and clinical grounding validation."],
    )


def build_deterministic_fallback_narrative(
    context: DeterministicReportContext,
) -> tuple[str, str]:
    """Generate a guaranteed-grounded preliminary findings and impression narrative without LLM."""
    total_evaluated = len(context.predictions_snapshot)
    if context.positive_findings:
        labels = [format_disease_label(item) for item in context.positive_findings]
        joined = ", ".join(labels)
        below_count = max(0, total_evaluated - len(labels))
        findings_text = (
            f"Automated multi-label chest X-ray screening flagged {len(labels)} category(s) "
            f"above their model-specific decision thresholds: {joined}. "
            f"The remaining {below_count} evaluated thoracic categories remained below their "
            "respective operating thresholds as listed in the structured prediction summary below."
        )
        impression_text = (
            f"Non-diagnostic preliminary AI-assisted draft: elevated screening probability observed for "
            f"{joined}. Qualified clinician review of the original radiograph and clinical context is "
            "required before any diagnostic or management conclusion."
        )
    elif context.borderline_findings:
        borderline_labels = [format_disease_label(item) for item in context.borderline_findings]
        joined = ", ".join(borderline_labels)
        findings_text = (
            f"No disease probability crossed the configured operating thresholds across the {total_evaluated} "
            f"evaluated thoracic categories; however, near-threshold probability scores within the "
            f"borderline review margin were observed for {joined}."
        )
        impression_text = (
            f"Non-diagnostic preliminary borderline screening draft: some predicted probabilities ({joined}) "
            "are close to their configured thresholds without crossing them. Careful review by a qualified "
            "clinician of the original radiograph and clinical context is required."
        )
    else:
        findings_text = (
            "None of the 14 evaluated thoracic screening categories crossed their respective "
            "model-specific decision thresholds or fell within the near-threshold borderline margin "
            "in the automated Cura ensemble assessment. All category probabilities are reported in the structured summary."
        )
        impression_text = (
            "Non-diagnostic preliminary AI-assisted draft: no evaluated thoracic category crossed "
            "the automated screening threshold. Because automated below-threshold scores do not "
            "exclude pathology, independent review by a qualified clinician remains required."
        )

    return findings_text, impression_text


def assemble_full_report_text(
    context: DeterministicReportContext,
    findings_narrative: str,
    impression_narrative: str,
    generation_mode: str,
    model_name: str,
) -> str:
    """Assemble the complete, deterministic, non-diagnostic plain-text radiology draft report."""
    lines: list[str] = [
        REPORT_TITLE,
        "=" * len(REPORT_TITLE),
        f"Analysis ID     : {context.analysis_id}",
        f"Generation Mode : {generation_mode}",
        f"Generator Model : {model_name}",
        "",
        "DISCLAIMER",
        "----------",
        context.disclaimer,
        "",
        "AUTOMATED SCREENING CONTEXT",
        "---------------------------",
        context.clinical_context_summary,
        "",
        "PRELIMINARY FINDINGS SUMMARY",
        "----------------------------",
        findings_narrative,
        "",
        "STRUCTURED CURA PREDICTIONS (CODE-GENERATED)",
        "--------------------------------------------",
    ]

    for pred in context.predictions_snapshot:
        if pred["predicted"]:
            flag = "ABOVE THRESHOLD"
        elif pred.get("near_threshold"):
            flag = "Near threshold (borderline)"
        else:
            flag = "Below threshold"
        pct = pred["probability"] * 100.0
        lines.append(
            f"- {format_disease_label(pred['disease_name']):<20} | "
            f"prob={pred['probability']:.4f} ({pct:5.2f}%) | "
            f"thresh={pred['threshold']:.4f} | {flag}"
        )

    lines.extend(
        [
            "",
            "GRAD-CAM ATTENTION SUMMARY",
            "--------------------------",
            context.gradcam_summary,
            "",
            "PRELIMINARY IMPRESSION (NON-DIAGNOSTIC)",
            "---------------------------------------",
            impression_narrative,
            "",
            "LIMITATIONS",
            "-----------",
            context.limitations_section,
        ]
    )
    return "\n".join(lines)
