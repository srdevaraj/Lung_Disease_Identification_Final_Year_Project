"""PDF (ReportLab) and plain-text export utilities for preliminary radiology draft reports."""

from __future__ import annotations

from dataclasses import dataclass, replace
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.schemas.report import ReportResponse
from app.services.report_grounding import (
    build_final_result_and_conclusion,
    format_disease_label,
)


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
    box_padding: float
    limitations_size: float
    limitations_leading: float
    table_header_size: float
    table_body_size: float
    table_leading: float
    table_pad_y: float
    table_spacer_before: float


# Ordered from largest/most spacious to compact; selection picks the largest preset
# fitting on 1 A4 page and then tunes vertical padding toward ~98% frame utilization.
_PDF_LAYOUT_PRESETS: tuple[_PdfLayoutPreset, ...] = (
    _PdfLayoutPreset(
        name="spacious",
        margin_x_in=0.42,
        margin_top_in=0.30,
        margin_bottom_in=0.26,
        title_size=14.6,
        title_leading=17.8,
        title_space_after=2.5,
        meta_size=8.4,
        meta_leading=11.0,
        meta_space_after=5.0,
        disclaimer_size=8.4,
        disclaimer_leading=11.2,
        disclaimer_padding=5.5,
        disclaimer_space_after=4.5,
        heading_size=10.2,
        heading_leading=12.6,
        heading_space_before=7.0,
        heading_space_after=2.2,
        body_size=8.9,
        body_leading=12.0,
        body_space_after=2.0,
        box_padding=5.5,
        limitations_size=8.2,
        limitations_leading=10.8,
        table_header_size=8.6,
        table_body_size=8.3,
        table_leading=10.2,
        table_pad_y=3.4,
        table_spacer_before=2.5,
    ),
    _PdfLayoutPreset(
        name="standard",
        margin_x_in=0.40,
        margin_top_in=0.28,
        margin_bottom_in=0.25,
        title_size=13.8,
        title_leading=16.8,
        title_space_after=2.0,
        meta_size=8.1,
        meta_leading=10.6,
        meta_space_after=4.5,
        disclaimer_size=8.1,
        disclaimer_leading=10.6,
        disclaimer_padding=5.0,
        disclaimer_space_after=4.0,
        heading_size=9.8,
        heading_leading=12.0,
        heading_space_before=5.8,
        heading_space_after=2.0,
        body_size=8.5,
        body_leading=11.3,
        body_space_after=1.8,
        box_padding=5.0,
        limitations_size=7.9,
        limitations_leading=10.3,
        table_header_size=8.3,
        table_body_size=8.0,
        table_leading=9.8,
        table_pad_y=2.8,
        table_spacer_before=2.0,
    ),
    _PdfLayoutPreset(
        name="balanced",
        margin_x_in=0.38,
        margin_top_in=0.26,
        margin_bottom_in=0.24,
        title_size=13.0,
        title_leading=15.8,
        title_space_after=1.8,
        meta_size=7.8,
        meta_leading=10.2,
        meta_space_after=4.0,
        disclaimer_size=7.8,
        disclaimer_leading=10.1,
        disclaimer_padding=4.5,
        disclaimer_space_after=3.5,
        heading_size=9.4,
        heading_leading=11.4,
        heading_space_before=4.8,
        heading_space_after=1.6,
        body_size=8.1,
        body_leading=10.7,
        body_space_after=1.4,
        box_padding=4.5,
        limitations_size=7.6,
        limitations_leading=9.8,
        table_header_size=8.0,
        table_body_size=7.7,
        table_leading=9.4,
        table_pad_y=2.2,
        table_spacer_before=1.8,
    ),
    _PdfLayoutPreset(
        name="compact",
        margin_x_in=0.36,
        margin_top_in=0.24,
        margin_bottom_in=0.22,
        title_size=12.2,
        title_leading=14.8,
        title_space_after=1.5,
        meta_size=7.5,
        meta_leading=9.6,
        meta_space_after=3.5,
        disclaimer_size=7.5,
        disclaimer_leading=9.5,
        disclaimer_padding=4.0,
        disclaimer_space_after=3.0,
        heading_size=8.9,
        heading_leading=10.8,
        heading_space_before=3.8,
        heading_space_after=1.2,
        body_size=7.7,
        body_leading=10.0,
        body_space_after=1.0,
        box_padding=4.0,
        limitations_size=7.2,
        limitations_leading=9.2,
        table_header_size=7.6,
        table_body_size=7.4,
        table_leading=8.9,
        table_pad_y=1.7,
        table_spacer_before=1.5,
    ),
    _PdfLayoutPreset(
        name="dense_fit",
        margin_x_in=0.34,
        margin_top_in=0.22,
        margin_bottom_in=0.20,
        title_size=11.5,
        title_leading=14.0,
        title_space_after=1.2,
        meta_size=7.2,
        meta_leading=9.0,
        meta_space_after=2.8,
        disclaimer_size=7.2,
        disclaimer_leading=8.9,
        disclaimer_padding=3.4,
        disclaimer_space_after=2.4,
        heading_size=8.4,
        heading_leading=10.0,
        heading_space_before=2.8,
        heading_space_after=1.0,
        body_size=7.3,
        body_leading=9.4,
        body_space_after=0.8,
        box_padding=3.4,
        limitations_size=6.9,
        limitations_leading=8.6,
        table_header_size=7.3,
        table_body_size=7.1,
        table_leading=8.4,
        table_pad_y=1.2,
        table_spacer_before=1.2,
    ),
    _PdfLayoutPreset(
        name="ultra_compact",
        margin_x_in=0.32,
        margin_top_in=0.20,
        margin_bottom_in=0.18,
        title_size=11.0,
        title_leading=13.0,
        title_space_after=1.0,
        meta_size=6.9,
        meta_leading=8.5,
        meta_space_after=2.2,
        disclaimer_size=6.9,
        disclaimer_leading=8.5,
        disclaimer_padding=3.0,
        disclaimer_space_after=2.0,
        heading_size=8.0,
        heading_leading=9.4,
        heading_space_before=2.2,
        heading_space_after=0.8,
        body_size=6.9,
        body_leading=8.6,
        body_space_after=0.6,
        box_padding=2.8,
        limitations_size=6.6,
        limitations_leading=8.1,
        table_header_size=7.0,
        table_body_size=6.8,
        table_leading=8.0,
        table_pad_y=0.9,
        table_spacer_before=1.0,
    ),
)


class _MeasuringDocTemplate(SimpleDocTemplate):
    """SimpleDocTemplate subclass that captures exact last flowable Y coordinate on page 1."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.max_page = 0
        self.page1_lowest_y: float | None = None

    def afterFlowable(self, flowable) -> None:
        self.max_page = max(self.max_page, int(self.page))
        if int(self.page) == 1 and getattr(self, "frame", None) is not None:
            self.page1_lowest_y = float(self.frame._y)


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
) -> tuple[bytes, int, float]:
    """Render PDF bytes with `preset` and return `(pdf_bytes, page_count, utilization_ratio)`."""
    buffer = BytesIO()
    page_tracker = {"count": 0}

    def _track_page(canvas, _doc) -> None:
        page_tracker["count"] = max(page_tracker["count"], int(canvas.getPageNumber()))

    top_margin_pt = preset.margin_top_in * inch
    bottom_margin_pt = preset.margin_bottom_in * inch
    left_margin_pt = preset.margin_x_in * inch
    right_margin_pt = preset.margin_x_in * inch

    doc = _MeasuringDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=left_margin_pt,
        rightMargin=right_margin_pt,
        topMargin=top_margin_pt,
        bottomMargin=bottom_margin_pt,
        title=report.report_title,
        author="ChestXray GenAI",
    )

    unified = build_final_result_and_conclusion(
        predictions_snapshot=[p.model_dump() for p in report.predictions_snapshot],
        operating_profile=getattr(report, "operating_profile", None) or None,
        operating_profile_label=getattr(report, "operating_profile_label", None) or None,
    )
    details = getattr(report, "final_result_details", None)
    conclusion_text = (getattr(report, "conclusion_section", "") or "").strip() or unified.conclusion_text
    cls_status = getattr(report, "classification_status", "") or (
        details.classification_status if details is not None else unified.classification_status
    )
    profile_label = getattr(report, "operating_profile_label", "") or (
        details.operating_profile_label if details is not None else unified.operating_profile_label
    )
    status_description = details.status_description if details is not None else unified.status_description
    profile_explanation = (
        details.operating_profile_explanation if details is not None else unified.operating_profile_explanation
    )
    flagged_count = details.flagged_count if details is not None else unified.flagged_count
    evaluated_count = details.evaluated_count if details is not None else unified.evaluated_count
    flagged_items = (
        [i.model_dump() for i in details.flagged_items]
        if details is not None
        else unified.flagged_items
    )
    near_items = (
        [i.model_dump() for i in details.near_threshold_items]
        if details is not None
        else unified.near_threshold_items
    )
    glossary_items = (
        [i.model_dump() for i in details.glossary_items]
        if details is not None
        else unified.glossary_items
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

    if cls_status == "DISEASE_PREDICTED":
        fr_bg = "#FFF8EB"
        fr_border = "#E2A952"
    elif cls_status == "BORDERLINE":
        fr_bg = "#EDF7F6"
        fr_border = "#168C86"
    else:
        fr_bg = "#F1F5F9"
        fr_border = "#94A3B8"

    fr_sub_style = ParagraphStyle(
        f"FrSubheading_{preset.name}",
        parent=styles["BodyText"],
        fontSize=preset.body_size,
        leading=preset.body_leading,
        textColor=colors.HexColor("#14283B"),
        spaceBefore=max(1.5, preset.body_space_after * 1.4),
        spaceAfter=max(0.5, preset.body_space_after * 0.4),
    )
    fr_text_style = ParagraphStyle(
        f"FrText_{preset.name}",
        parent=styles["BodyText"],
        fontSize=max(6.8, preset.body_size - 0.2),
        leading=max(8.4, preset.body_leading - 0.4),
        textColor=colors.HexColor("#192B3A"),
        spaceAfter=max(0.5, preset.body_space_after * 0.5),
    )
    fr_bullet_flagged_style = ParagraphStyle(
        f"FrBulletFlagged_{preset.name}",
        parent=fr_text_style,
        leftIndent=11,
        bulletIndent=2,
        bulletFontName="Helvetica-Bold",
        bulletColor=colors.HexColor("#B36B12"),
        spaceAfter=max(0.4, preset.body_space_after * 0.4),
    )
    fr_bullet_near_style = ParagraphStyle(
        f"FrBulletNear_{preset.name}",
        parent=fr_text_style,
        leftIndent=11,
        bulletIndent=2,
        bulletFontName="Helvetica-Bold",
        bulletColor=colors.HexColor("#168C86"),
        spaceAfter=max(0.4, preset.body_space_after * 0.4),
    )
    fr_bullet_neutral_style = ParagraphStyle(
        f"FrBulletNeutral_{preset.name}",
        parent=fr_text_style,
        leftIndent=11,
        bulletIndent=2,
        bulletFontName="Helvetica-Bold",
        bulletColor=colors.HexColor("#475569"),
        spaceAfter=max(0.4, preset.body_space_after * 0.4),
    )

    conclusion_box_style = ParagraphStyle(
        f"ConclusionBox_{preset.name}",
        parent=styles["BodyText"],
        fontSize=preset.body_size,
        leading=preset.body_leading,
        textColor=colors.HexColor("#192B3A"),
        backColor=colors.HexColor("#F8FAFC"),
        borderColor=colors.HexColor("#CBD5E1"),
        borderWidth=0.75,
        borderPadding=preset.box_padding,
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

    gradcam_text = (
        report.gradcam_summary
        or "Grad-CAM attention visualization was not requested or generated for this analysis."
    )

    story = [
        Paragraph(escape(report.report_title), title_style),
        Paragraph(
            f"Report ID: {escape(str(report.report_id))} | "
            f"Analysis ID: {escape(str(report.analysis_id))} | "
            f"Profile: {escape(profile_label)}<br/>"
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

    table_rows = [["Thoracic Category", "Probability", "Threshold", "Margin", "Status"]]
    table_style_commands = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14283B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, 0), preset.table_header_size),
        ("FONTSIZE", (0, 1), (-1, -1), preset.table_body_size),
        ("LEADING", (0, 0), (-1, -1), preset.table_leading),
        ("ALIGN", (1, 0), (3, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ALIGN", (4, 0), (4, -1), "LEFT"),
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
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]

    for idx, item in enumerate(report.predictions_snapshot, start=1):
        diff_pp = (float(item.probability) - float(item.threshold)) * 100.0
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
                f"{item.probability * 100:.1f}%",
                f"{item.threshold * 100:.0f}%",
                f"{diff_pp:+.1f} pp",
                status_label,
            ]
        )
        if item.predicted:
            table_style_commands.extend(
                [
                    ("FONTNAME", (0, idx), (-1, idx), "Helvetica-Bold"),
                    ("TEXTCOLOR", (4, idx), (4, idx), colors.HexColor("#B36B12")),
                ]
            )
        elif is_near:
            table_style_commands.extend(
                [
                    ("FONTNAME", (0, idx), (-1, idx), "Helvetica-Bold"),
                    ("TEXTCOLOR", (4, idx), (4, idx), colors.HexColor("#168C86")),
                ]
            )

    usable_width = A4[0] - left_margin_pt - right_margin_pt - 2.0
    col_widths = [
        usable_width * 0.30,
        usable_width * 0.16,
        usable_width * 0.14,
        usable_width * 0.15,
        usable_width * 0.25,
    ]
    pred_table = Table(
        table_rows,
        colWidths=col_widths,
        repeatRows=1,
    )
    pred_table.setStyle(TableStyle(table_style_commands))
    story.append(Spacer(1, preset.table_spacer_before))
    story.append(pred_table)

    fr_flowables: list = [
        Paragraph(
            f"<b>Classification Status:</b> <b>{escape(cls_status)}</b> — {escape(status_description)}",
            fr_text_style,
        ),
        Paragraph("<b>Operating profile:</b>", fr_sub_style),
        Paragraph(
            f"<b>{escape(profile_label)}</b> — {escape(profile_explanation)}",
            fr_text_style,
        ),
        Paragraph(
            f"<b>Flagged above threshold ({flagged_count} of {evaluated_count}):</b>",
            fr_sub_style,
        ),
    ]
    if flagged_items:
        for item in flagged_items:
            fr_flowables.append(
                Paragraph(
                    f"<b>{escape(str(item['display_name']))}</b> — "
                    f"AI score: <b>{float(item['ai_score_pct']):.1f}%</b> | "
                    f"Cutoff: <b>{float(item['cutoff_pct']):.0f}%</b>",
                    fr_bullet_flagged_style,
                    bulletText="\u2022",
                )
            )
    else:
        fr_flowables.append(Paragraph("None", fr_bullet_neutral_style, bulletText="\u2022"))

    fr_flowables.append(Paragraph("<b>Near threshold (not flagged):</b>", fr_sub_style))
    if near_items:
        for item in near_items:
            fr_flowables.append(
                Paragraph(
                    f"<b>{escape(str(item['display_name']))}</b> — "
                    f"AI score: <b>{float(item['ai_score_pct']):.1f}%</b> | "
                    f"Cutoff: <b>{float(item['cutoff_pct']):.0f}%</b>",
                    fr_bullet_near_style,
                    bulletText="\u2022",
                )
            )
    else:
        fr_flowables.append(Paragraph("None", fr_bullet_neutral_style, bulletText="\u2022"))

    fr_flowables.append(Paragraph("<b>What these numbers mean:</b>", fr_sub_style))
    for entry in glossary_items:
        fr_flowables.append(
            Paragraph(
                f"<b>{escape(str(entry['term']))}:</b> {escape(str(entry['definition']))}",
                fr_bullet_neutral_style,
                bulletText="\u2022",
            )
        )

    final_result_card = Table(
        [[fr_flowables]],
        colWidths=[usable_width],
    )
    final_result_card.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(fr_bg)),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor(fr_border)),
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, colors.HexColor(fr_border)),
                ("TOPPADDING", (0, 0), (-1, -1), preset.box_padding),
                ("BOTTOMPADDING", (0, 0), (-1, -1), preset.box_padding),
                ("LEFTPADDING", (0, 0), (-1, -1), max(7, preset.box_padding + 3)),
                ("RIGHTPADDING", (0, 0), (-1, -1), max(6, preset.box_padding + 2)),
            ]
        )
    )

    story.extend(
        [
            Paragraph("4. Grad-CAM Attention Summary", heading_style),
            Paragraph(escape(gradcam_text), body_style),
            Paragraph("5. Preliminary Impression (Non-Diagnostic)", heading_style),
            Paragraph(escape(report.impression_section), body_style),
            Paragraph("6. Final Result", heading_style),
            final_result_card,
            Paragraph("7. Conclusion", heading_style),
            Paragraph(
                f"<b>Conclusion:</b> {escape(conclusion_text)}",
                conclusion_box_style,
            ),
            Paragraph("8. Technical and Clinical Limitations", heading_style),
            Paragraph(escape(report.limitations_section), limitations_style),
        ]
    )

    doc.build(story, onFirstPage=_track_page, onLaterPages=_track_page)
    page_count = max(page_tracker["count"], doc.max_page)
    frame_height = A4[1] - top_margin_pt - bottom_margin_pt
    if page_count == 1 and doc.page1_lowest_y is not None and frame_height > 0:
        # doc._topMargin is top coordinate; top_y = A4[1] - top_margin_pt
        top_y = A4[1] - top_margin_pt
        used_height = max(0.0, top_y - doc.page1_lowest_y)
        utilization = min(1.0, used_height / frame_height)
    else:
        utilization = 1.0 if page_count > 1 else 0.85

    return buffer.getvalue(), page_count, utilization


def measure_pdf_page_layout(report: ReportResponse) -> tuple[bytes, int, float]:
    """Render report onto strictly 1 A4 page targeting ~98% usable page height."""
    best_bytes = b""
    best_count = 99
    best_util = 0.0
    chosen_preset: _PdfLayoutPreset | None = None

    for preset in _PDF_LAYOUT_PRESETS:
        pdf_bytes, page_count, utilization = _render_pdf_with_preset(report, preset)
        best_bytes, best_count, best_util = pdf_bytes, page_count, utilization
        if page_count <= 1:
            chosen_preset = preset
            break

    if chosen_preset is None or best_count > 1:
        return best_bytes, best_count, best_util

    # Smoothly expand vertical rhythm (table row padding & section spacing) toward ~98% fill
    # without shrinking text or risking a second page.
    target_util = 0.980
    frame_height = A4[1] - (chosen_preset.margin_top_in + chosen_preset.margin_bottom_in) * inch
    current_preset = chosen_preset
    for _ in range(5):
        if best_util >= 0.968:
            break
        deficit_pt = max(0.0, (target_util - best_util) * frame_height)
        if deficit_pt < 2.5:
            break
        # 15 table rows contribute 30 top+bottom paddings, plus ~9 headings and 6 boxes/spacers
        add_pad_y = (deficit_pt * 0.50) / 30.0
        add_heading_before = (deficit_pt * 0.30) / 8.0
        add_body_after = (deficit_pt * 0.20) / 6.0
        candidate = replace(
            current_preset,
            table_pad_y=round(current_preset.table_pad_y + add_pad_y, 2),
            heading_space_before=round(current_preset.heading_space_before + add_heading_before, 2),
            body_space_after=round(current_preset.body_space_after + add_body_after, 2),
            box_padding=round(current_preset.box_padding + add_body_after * 0.5, 2),
            disclaimer_padding=round(current_preset.disclaimer_padding + add_body_after * 0.4, 2),
        )
        cand_bytes, cand_count, cand_util = _render_pdf_with_preset(report, candidate)
        if cand_count == 1 and cand_util <= 0.992:
            best_bytes, best_count, best_util = cand_bytes, cand_count, cand_util
            current_preset = candidate
        else:
            # Binary backoff once if an expansion step overshot into page 2
            half = replace(
                current_preset,
                table_pad_y=round(current_preset.table_pad_y + add_pad_y * 0.45, 2),
                heading_space_before=round(current_preset.heading_space_before + add_heading_before * 0.45, 2),
                body_space_after=round(current_preset.body_space_after + add_body_after * 0.45, 2),
            )
            half_bytes, half_count, half_util = _render_pdf_with_preset(report, half)
            if half_count == 1 and half_util <= 0.992:
                best_bytes, best_count, best_util = half_bytes, half_count, half_util
                current_preset = half
            break

    return best_bytes, best_count, best_util


def export_report_pdf(report: ReportResponse) -> bytes:
    """Render a full-page A4 preliminary radiology draft PDF on strictly one A4 page."""
    pdf_bytes, _, _ = measure_pdf_page_layout(report)
    return pdf_bytes
