"""PDF (ReportLab) and plain-text export utilities for preliminary radiology draft reports."""

from __future__ import annotations

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.schemas.report import ReportResponse
from app.services.report_grounding import format_disease_label


def export_report_text(report: ReportResponse) -> bytes:
    """Export the full deterministic preliminary draft report as UTF-8 plain text."""
    lines = [
        report.full_report_text,
        "",
        f"Report ID       : {report.report_id}",
        f"Generated At    : {report.created_at.isoformat()}",
        f"Report Status   : {report.report_status}",
        f"Validation Pass : {report.validation_passed}",
    ]
    return "\n".join(lines).encode("utf-8")


def export_report_pdf(report: ReportResponse) -> bytes:
    """Render a compact, readable single-page A4 non-diagnostic preliminary draft PDF."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.42 * inch,
        rightMargin=0.42 * inch,
        topMargin=0.38 * inch,
        bottomMargin=0.38 * inch,
        title=report.report_title,
        author="ChestXray GenAI",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#14283B"),
        spaceAfter=2,
    )
    meta_style = ParagraphStyle(
        "MetaText",
        parent=styles["BodyText"],
        fontSize=7.8,
        leading=10.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=5,
    )
    disclaimer_style = ParagraphStyle(
        "DisclaimerBox",
        parent=styles["BodyText"],
        fontSize=7.8,
        leading=10.2,
        textColor=colors.HexColor("#7C4A0A"),
        backColor=colors.HexColor("#FDF5E7"),
        borderColor=colors.HexColor("#F0D7A8"),
        borderWidth=0.75,
        borderPadding=4.5,
        spaceAfter=4,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=9.5,
        leading=11.5,
        textColor=colors.HexColor("#14283B"),
        spaceBefore=5.5,
        spaceAfter=2,
    )
    body_style = ParagraphStyle(
        "BodyTextClean",
        parent=styles["BodyText"],
        fontSize=8.3,
        leading=10.8,
        textColor=colors.HexColor("#192B3A"),
        spaceAfter=1,
    )
    limitations_style = ParagraphStyle(
        "LimitationsCompact",
        parent=styles["BodyText"],
        fontSize=8.0,
        leading=10.2,
        textColor=colors.HexColor("#334155"),
        spaceAfter=0,
    )

    story = [
        Paragraph(escape(report.report_title), title_style),
        Paragraph(
            f"Report ID: {escape(str(report.report_id))} | "
            f"Analysis ID: {escape(str(report.analysis_id))}<br/>"
            f"Mode: {escape(report.generation_mode)} | "
            f"Model: {escape(report.model_name)} | "
            f"Generated: {escape(report.created_at.isoformat())}",
            meta_style,
        ),
        Paragraph(escape(report.disclaimer), disclaimer_style),
        Paragraph("1. Automated Screening Context", heading_style),
        Paragraph(escape(report.clinical_context_summary), body_style),
        Paragraph("2. Preliminary Findings Summary", heading_style),
        Paragraph(escape(report.findings_section), body_style),
        Paragraph("3. Structured Cura Predictions (Code-Generated)", heading_style),
    ]

    table_rows = [["Thoracic Category", "Probability", "Threshold", "Status"]]
    table_style_commands = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14283B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.0),
        ("FONTSIZE", (0, 1), (-1, -1), 7.8),
        ("LEADING", (0, 0), (-1, -1), 9.5),
        ("ALIGN", (1, 0), (2, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ALIGN", (3, 0), (3, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        (
            "ROWBACKGROUNDS",
            (0, 1),
            (-1, -1),
            [colors.white, colors.HexColor("#F8FAFC")],
        ),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]

    for idx, item in enumerate(report.predictions_snapshot, start=1):
        status_label = "ABOVE THRESHOLD" if item.predicted else "Below threshold"
        table_rows.append(
            [
                format_disease_label(item.disease_name),
                f"{item.probability:.4f} ({item.probability * 100:.2f}%)",
                f"{item.threshold:.4f}",
                status_label,
            ]
        )
        if item.predicted:
            table_style_commands.extend(
                [
                    ("FONTNAME", (0, idx), (-1, idx), "Helvetica-Bold"),
                    ("TEXTCOLOR", (3, idx), (3, idx), colors.HexColor("#B36B12")),
                ]
            )

    # Usable A4 width at 0.42 in horizontal margins is ~7.43 in (535 pt); keep 7.30 in cleanly inside bounds.
    pred_table = Table(
        table_rows,
        colWidths=[2.25 * inch, 1.85 * inch, 1.05 * inch, 2.15 * inch],
        repeatRows=1,
    )
    pred_table.setStyle(TableStyle(table_style_commands))
    story.append(Spacer(1, 2))
    story.append(pred_table)

    if report.gradcam_summary:
        story.append(Paragraph("4. Grad-CAM Attention Summary", heading_style))
        story.append(Paragraph(escape(report.gradcam_summary), body_style))

    impression_idx = "5." if report.gradcam_summary else "4."
    limitations_idx = "6." if report.gradcam_summary else "5."

    story.extend(
        [
            Paragraph(
                f"{impression_idx} Preliminary Impression (Non-Diagnostic)",
                heading_style,
            ),
            Paragraph(escape(report.impression_section), body_style),
            Paragraph(
                f"{limitations_idx} Technical and Clinical Limitations",
                heading_style,
            ),
            Paragraph(escape(report.limitations_section), limitations_style),
        ]
    )

    doc.build(story)
    return buffer.getvalue()
