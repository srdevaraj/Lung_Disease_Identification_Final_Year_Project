"""PDF (ReportLab) and plain-text export utilities for preliminary radiology draft reports."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.schemas.report import ReportResponse
from app.services.report_grounding import format_disease_label


@dataclass(frozen=True)
class _PdfLayoutPreset:
    """Typography, margin, and spacing preset used to maximize A4 single-page fill."""

    name: str
    margin_x_in: float
    margin_top_in: float
    margin_bottom_in: float
    title_size: float
    title_leading: float
    title_space_after: float
    meta_size: float
    meta_leading: float
    meta_space_after: float
    disclaimer_size: float
    disclaimer_leading: float
    disclaimer_padding: float
    disclaimer_space_after: float
    heading_size: float
    heading_leading: float
    heading_space_before: float
    heading_space_after: float
    body_size: float
    body_leading: float
    body_space_after: float
    limitations_size: float
    limitations_leading: float
    table_header_size: float
    table_body_size: float
    table_leading: float
    table_pad_y: float
    table_spacer_before: float


# Ordered from largest/most spacious to most compact; export_report_pdf selects
# the first preset that renders cleanly onto a single A4 page.
_PDF_LAYOUT_PRESETS: tuple[_PdfLayoutPreset, ...] = (
    _PdfLayoutPreset(
        name="spacious",
        margin_x_in=0.45,
        margin_top_in=0.36,
        margin_bottom_in=0.30,
        title_size=16.0,
        title_leading=19.5,
        title_space_after=4.5,
        meta_size=9.0,
        meta_leading=12.4,
        meta_space_after=7.5,
        disclaimer_size=9.0,
        disclaimer_leading=12.4,
        disclaimer_padding=7.0,
        disclaimer_space_after=6.5,
        heading_size=11.4,
        heading_leading=14.0,
        heading_space_before=11.0,
        heading_space_after=3.5,
        body_size=9.8,
        body_leading=13.8,
        body_space_after=3.0,
        limitations_size=9.2,
        limitations_leading=12.8,
        table_header_size=9.4,
        table_body_size=9.1,
        table_leading=11.6,
        table_pad_y=5.8,
        table_spacer_before=4.0,
    ),
    _PdfLayoutPreset(
        name="expanded",
        margin_x_in=0.45,
        margin_top_in=0.36,
        margin_bottom_in=0.30,
        title_size=15.5,
        title_leading=19.0,
        title_space_after=4.0,
        meta_size=8.9,
        meta_leading=12.2,
        meta_space_after=7.0,
        disclaimer_size=8.9,
        disclaimer_leading=12.2,
        disclaimer_padding=6.5,
        disclaimer_space_after=6.0,
        heading_size=11.0,
        heading_leading=13.8,
        heading_space_before=10.0,
        heading_space_after=3.0,
        body_size=9.6,
        body_leading=13.4,
        body_space_after=2.5,
        limitations_size=9.1,
        limitations_leading=12.6,
        table_header_size=9.3,
        table_body_size=9.0,
        table_leading=11.4,
        table_pad_y=5.5,
        table_spacer_before=3.5,
    ),
    _PdfLayoutPreset(
        name="standard",
        margin_x_in=0.45,
        margin_top_in=0.38,
        margin_bottom_in=0.34,
        title_size=15.0,
        title_leading=18.5,
        title_space_after=4.0,
        meta_size=8.8,
        meta_leading=12.0,
        meta_space_after=6.5,
        disclaimer_size=8.8,
        disclaimer_leading=12.0,
        disclaimer_padding=6.5,
        disclaimer_space_after=6.0,
        heading_size=10.8,
        heading_leading=13.5,
        heading_space_before=8.5,
        heading_space_after=3.0,
        body_size=9.5,
        body_leading=13.0,
        body_space_after=2.5,
        limitations_size=9.0,
        limitations_leading=12.4,
        table_header_size=9.2,
        table_body_size=8.9,
        table_leading=11.2,
        table_pad_y=4.8,
        table_spacer_before=3.5,
    ),
    _PdfLayoutPreset(
        name="balanced",
        margin_x_in=0.43,
        margin_top_in=0.36,
        margin_bottom_in=0.34,
        title_size=14.0,
        title_leading=17.0,
        title_space_after=3.0,
        meta_size=8.4,
        meta_leading=11.2,
        meta_space_after=5.5,
        disclaimer_size=8.4,
        disclaimer_leading=11.2,
        disclaimer_padding=5.5,
        disclaimer_space_after=5.0,
        heading_size=10.2,
        heading_leading=12.6,
        heading_space_before=7.0,
        heading_space_after=2.5,
        body_size=8.9,
        body_leading=11.8,
        body_space_after=2.0,
        limitations_size=8.5,
        limitations_leading=11.2,
        table_header_size=8.6,
        table_body_size=8.4,
        table_leading=10.4,
        table_pad_y=3.6,
        table_spacer_before=2.5,
    ),
    _PdfLayoutPreset(
        name="compact",
        margin_x_in=0.42,
        margin_top_in=0.36,
        margin_bottom_in=0.34,
        title_size=13.0,
        title_leading=16.0,
        title_space_after=2.0,
        meta_size=7.8,
        meta_leading=10.5,
        meta_space_after=5.0,
        disclaimer_size=7.8,
        disclaimer_leading=10.2,
        disclaimer_padding=4.5,
        disclaimer_space_after=4.0,
        heading_size=9.5,
        heading_leading=11.5,
        heading_space_before=5.5,
        heading_space_after=2.0,
        body_size=8.3,
        body_leading=10.8,
        body_space_after=1.0,
        limitations_size=8.0,
        limitations_leading=10.2,
        table_header_size=8.0,
        table_body_size=7.8,
        table_leading=9.5,
        table_pad_y=2.2,
        table_spacer_before=2.0,
    ),
)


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


def _render_pdf_with_preset(
    report: ReportResponse,
    preset: _PdfLayoutPreset,
) -> tuple[bytes, int]:
    """Render PDF bytes with `preset` and return `(pdf_bytes, page_count)`."""
    buffer = BytesIO()
    page_tracker = {"count": 0}

    def _track_page(canvas, _doc) -> None:
        page_tracker["count"] = max(page_tracker["count"], int(canvas.getPageNumber()))

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=preset.margin_x_in * inch,
        rightMargin=preset.margin_x_in * inch,
        topMargin=preset.margin_top_in * inch,
        bottomMargin=preset.margin_bottom_in * inch,
        title=report.report_title,
        author="ChestXray GenAI",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        f"ReportTitle_{preset.name}",
        parent=styles["Heading1"],
        fontSize=preset.title_size,
        leading=preset.title_leading,
        textColor=colors.HexColor("#14283B"),
        spaceAfter=preset.title_space_after,
    )
    meta_style = ParagraphStyle(
        f"MetaText_{preset.name}",
        parent=styles["BodyText"],
        fontSize=preset.meta_size,
        leading=preset.meta_leading,
        textColor=colors.HexColor("#475569"),
        spaceAfter=preset.meta_space_after,
    )
    disclaimer_style = ParagraphStyle(
        f"DisclaimerBox_{preset.name}",
        parent=styles["BodyText"],
        fontSize=preset.disclaimer_size,
        leading=preset.disclaimer_leading,
        textColor=colors.HexColor("#7C4A0A"),
        backColor=colors.HexColor("#FDF5E7"),
        borderColor=colors.HexColor("#F0D7A8"),
        borderWidth=0.75,
        borderPadding=preset.disclaimer_padding,
        spaceAfter=preset.disclaimer_space_after,
    )
    heading_style = ParagraphStyle(
        f"SectionHeading_{preset.name}",
        parent=styles["Heading2"],
        fontSize=preset.heading_size,
        leading=preset.heading_leading,
        textColor=colors.HexColor("#14283B"),
        spaceBefore=preset.heading_space_before,
        spaceAfter=preset.heading_space_after,
    )
    body_style = ParagraphStyle(
        f"BodyTextClean_{preset.name}",
        parent=styles["BodyText"],
        fontSize=preset.body_size,
        leading=preset.body_leading,
        textColor=colors.HexColor("#192B3A"),
        spaceAfter=preset.body_space_after,
    )
    limitations_style = ParagraphStyle(
        f"LimitationsCompact_{preset.name}",
        parent=styles["BodyText"],
        fontSize=preset.limitations_size,
        leading=preset.limitations_leading,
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
        ("FONTSIZE", (0, 0), (-1, 0), preset.table_header_size),
        ("FONTSIZE", (0, 1), (-1, -1), preset.table_body_size),
        ("LEADING", (0, 0), (-1, -1), preset.table_leading),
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
        ("TOPPADDING", (0, 0), (-1, -1), preset.table_pad_y),
        ("BOTTOMPADDING", (0, 0), (-1, -1), preset.table_pad_y),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]

    for idx, item in enumerate(report.predictions_snapshot, start=1):
        is_near = bool(getattr(item, "near_threshold", False)) or (
            not item.predicted and 0.0 < (float(item.threshold) - float(item.probability)) <= 0.10
        )
        if item.predicted:
            status_label = "ABOVE THRESHOLD"
        elif is_near:
            status_label = "Near threshold"
        else:
            status_label = "Below threshold"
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
        elif is_near:
            table_style_commands.extend(
                [
                    ("FONTNAME", (0, idx), (-1, idx), "Helvetica-Bold"),
                    ("TEXTCOLOR", (3, idx), (3, idx), colors.HexColor("#168C86")),
                ]
            )

    usable_width = A4[0] - (2.0 * preset.margin_x_in * inch) - 4.0
    col_widths = [
        usable_width * 0.31,
        usable_width * 0.26,
        usable_width * 0.14,
        usable_width * 0.29,
    ]
    pred_table = Table(
        table_rows,
        colWidths=col_widths,
        repeatRows=1,
    )
    pred_table.setStyle(TableStyle(table_style_commands))
    story.append(Spacer(1, preset.table_spacer_before))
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

    doc.build(story, onFirstPage=_track_page, onLaterPages=_track_page)
    return buffer.getvalue(), page_tracker["count"]


def export_report_pdf(report: ReportResponse) -> bytes:
    """Render a full-page A4 preliminary radiology draft PDF on one page whenever possible."""
    fallback_bytes = b""
    for preset in _PDF_LAYOUT_PRESETS:
        pdf_bytes, page_count = _render_pdf_with_preset(report, preset)
        fallback_bytes = pdf_bytes
        if page_count <= 1:
            return pdf_bytes
    return fallback_bytes
