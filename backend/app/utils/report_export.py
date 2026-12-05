"""PDF (ReportLab) and plain-text export utilities for preliminary radiology draft reports."""

from __future__ import annotations

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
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
    """Render a clean, non-diagnostic preliminary radiology draft PDF using ReportLab."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=report.report_title,
        author="Chest X-Ray GenAI System",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyTextClean",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1E293B"),
    )
    disclaimer_style = ParagraphStyle(
        "DisclaimerBox",
        parent=styles["BodyText"],
        fontSize=8.8,
        leading=12.5,
        textColor=colors.HexColor("#7F1D1D"),
        backColor=colors.HexColor("#FEF2F2"),
        borderColor=colors.HexColor("#FCA5A5"),
        borderWidth=0.75,
        borderPadding=6,
    )
    meta_style = ParagraphStyle(
        "MetaText",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#475569"),
    )

    story = [
        Paragraph(escape(report.report_title), title_style),
        Paragraph(
            escape(
                f"Report ID: {report.report_id} | Analysis ID: {report.analysis_id} | "
                f"Mode: {report.generation_mode} | Generated: {report.created_at.isoformat()}"
            ),
            meta_style,
        ),
        Spacer(1, 8),
        Paragraph(escape(report.disclaimer), disclaimer_style),
        Paragraph("Automated Screening Context", heading_style),
        Paragraph(escape(report.clinical_context_summary), body_style),
        Paragraph("Preliminary Findings Summary", heading_style),
        Paragraph(escape(report.findings_section), body_style),
        Paragraph("Structured Cura Predictions (Code-Generated)", heading_style),
    ]

    table_rows = [["Thoracic Category", "Probability", "Threshold", "Status"]]
    for item in report.predictions_snapshot:
        status_label = "ABOVE THRESHOLD" if item.predicted else "Below threshold"
        table_rows.append(
            [
                format_disease_label(item.disease_name),
                f"{item.probability:.4f} ({item.probability * 100:.2f}%)",
                f"{item.threshold:.4f}",
                status_label,
            ]
        )

    pred_table = Table(
        table_rows,
        colWidths=[2.15 * inch, 1.8 * inch, 1.15 * inch, 1.9 * inch],
        repeatRows=1,
    )
    pred_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (1, 1), (-1, -1), "LEFT"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#F8FAFC")],
                ),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(pred_table)

    if report.gradcam_summary:
        story.append(Paragraph("Grad-CAM Attention Summary", heading_style))
        story.append(Paragraph(escape(report.gradcam_summary), body_style))

    story.extend(
        [
            Paragraph("Preliminary Impression (Non-Diagnostic)", heading_style),
            Paragraph(escape(report.impression_section), body_style),
            Paragraph("Technical and Clinical Limitations", heading_style),
            Paragraph(escape(report.limitations_section), body_style),
        ]
    )

    doc.build(story)
    return buffer.getvalue()
