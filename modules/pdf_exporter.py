"""Professional executive PDF export engine built on ReportLab Platypus."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config.settings import LOGO_PATH, OUTPUT_REPORTS_DIR
from modules.report_layout import ReportDocumentData, split_risks_and_opportunities

NAVY = colors.HexColor("#0F2942")
BLUE = colors.HexColor("#1E5B94")
TEAL = colors.HexColor("#0D9488")
LIGHT_BG = colors.HexColor("#F1F5F9")
ALT_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#1E293B")
TEXT_MUTED = colors.HexColor("#64748B")
AMBER_BG = colors.HexColor("#FEF3C7")
AMBER_TEXT = colors.HexColor("#92400E")


def _safe_xml(text: Any) -> str:
    """Escape text for ReportLab Paragraph XML markup."""
    if text is None:
        return ""
    return escape(str(text)).replace("\n", "<br/>")


def _build_styles() -> dict[str, ParagraphStyle]:
    """Create consistent corporate typography styles."""
    base = getSampleStyleSheet()
    return {
        "CoverTitle": ParagraphStyle(
            "CoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=30,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=10,
        ),
        "CoverSubtitle": ParagraphStyle(
            "CoverSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12.5,
            leading=18,
            textColor=BLUE,
            alignment=TA_LEFT,
            spaceAfter=16,
        ),
        "SectionHeading": ParagraphStyle(
            "SectionHeading",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=20,
            textColor=NAVY,
            spaceBefore=6,
            spaceAfter=8,
        ),
        "SubHeading": ParagraphStyle(
            "SubHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=BLUE,
            spaceBefore=8,
            spaceAfter=4,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=15,
            textColor=TEXT_DARK,
            spaceAfter=6,
        ),
        "Muted": ParagraphStyle(
            "Muted",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.8,
            leading=12,
            textColor=TEXT_MUTED,
            spaceAfter=4,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=colors.white,
        ),
        "TableCell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11,
            textColor=TEXT_DARK,
        ),
        "Badge": ParagraphStyle(
            "Badge",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=TEAL,
            spaceAfter=6,
        ),
    }


def _styled_table(data: List[List[Any]], col_widths: Optional[List[float]] = None) -> Table:
    """Create a polished enterprise table with alternating row shading."""
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 7),
                ("TOPPADDING", (0, 0), (-1, 0), 7),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 1), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
            ]
        )
    )
    return tbl


def export_report_to_pdf(
    report: ReportDocumentData,
    output_dir: Path = OUTPUT_REPORTS_DIR,
    logo_path: Path = LOGO_PATH,
) -> Path:
    """Render a multi-page executive A4 PDF report and return its saved file path."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"report_{report.report_id}.pdf"

    styles = _build_styles()
    page_width, page_height = A4
    margin_x = 1.8 * cm
    usable_width = page_width - 2 * margin_x

    def _draw_header_footer(canvas, doc) -> None:
        canvas.saveState()
        page_num = canvas.getPageNumber()

        # Header bar on pages 2+
        if page_num > 1:
            canvas.setStrokeColor(BORDER)
            canvas.setLineWidth(0.6)
            canvas.line(margin_x, page_height - 1.3 * cm, page_width - margin_x, page_height - 1.3 * cm)
            canvas.setFont("Helvetica-Bold", 8)
            canvas.setFillColor(NAVY)
            canvas.drawString(margin_x, page_height - 1.1 * cm, "AI Business Report Generation Agent")
            canvas.setFont("Helvetica", 8)
            canvas.setFillColor(TEXT_MUTED)
            canvas.drawRightString(
                page_width - margin_x,
                page_height - 1.1 * cm,
                f"Dataset: {report.dataset_name[:38]} | ID: {report.report_id}",
            )
        else:
            # Top accent bar on cover page
            canvas.setFillColor(NAVY)
            canvas.rect(0, page_height - 10 * mm, page_width, 10 * mm, stroke=0, fill=1)
            canvas.setFillColor(TEAL)
            canvas.rect(0, page_height - 11.5 * mm, page_width, 1.5 * mm, stroke=0, fill=1)

        # Footer on all pages
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(margin_x, 1.35 * cm, page_width - margin_x, 1.35 * cm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(TEXT_MUTED)
        canvas.drawString(
            margin_x,
            0.95 * cm,
            f"Generated {report.generated_date} | Confidential Business Analytics",
        )
        canvas.drawRightString(page_width - margin_x, 0.95 * cm, f"Page {page_num}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=report.title,
        author=report.generated_by,
    )

    story: List[Any] = []

    # ==================== PAGE 1: COVER & EXECUTIVE SUMMARY ====================
    if logo_path and Path(logo_path).exists():
        try:
            logo_img = Image(str(logo_path), width=2.8 * cm, height=2.8 * cm)
            logo_img.hAlign = "LEFT"
            story.append(logo_img)
            story.append(Spacer(1, 0.3 * cm))
        except Exception:
            pass

    mode_label = (
        f"GENERATIVE AI NARRATIVE ({report.model_name.upper()})"
        if report.narrative_mode == "openai"
        else "STATISTICAL FALLBACK MODE (RULE-BASED SUMMARY)"
    )
    story.append(Paragraph(_safe_xml(mode_label), styles["Badge"]))
    story.append(Paragraph(_safe_xml(report.title), styles["CoverTitle"]))
    story.append(Paragraph(_safe_xml(report.subtitle), styles["CoverSubtitle"]))

    meta_rows = [
        [
            Paragraph("<b>Report ID</b>", styles["TableCell"]),
            Paragraph(_safe_xml(report.report_id), styles["TableCell"]),
            Paragraph("<b>Generated Date</b>", styles["TableCell"]),
            Paragraph(_safe_xml(report.generated_date), styles["TableCell"]),
        ],
        [
            Paragraph("<b>Dataset</b>", styles["TableCell"]),
            Paragraph(_safe_xml(report.dataset_name), styles["TableCell"]),
            Paragraph("<b>Prepared By</b>", styles["TableCell"]),
            Paragraph(_safe_xml(f"{report.generated_by} ({report.user_role})"), styles["TableCell"]),
        ],
    ]
    meta_tbl = Table(meta_rows, colWidths=[usable_width * 0.16, usable_width * 0.34, usable_width * 0.18, usable_width * 0.32])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 0.6 * cm))

    story.append(Paragraph("Executive Summary", styles["SectionHeading"]))
    for para in (report.executive_summary or "Executive summary unavailable.").split("\n\n"):
        if para.strip():
            story.append(Paragraph(_safe_xml(para.strip()), styles["Body"]))

    story.append(PageBreak())

    # ==================== PAGE 2: DATASET OVERVIEW, METRICS & DATA QUALITY ====================
    story.append(Paragraph("Dataset Overview & Data Quality Profile", styles["SectionHeading"]))
    prof = report.profile or {}
    overview_data = [
        [
            Paragraph("Total Rows", styles["TableHeader"]),
            Paragraph("Total Columns", styles["TableHeader"]),
            Paragraph("Duplicate Rows", styles["TableHeader"]),
            Paragraph("Raw Missing Values", styles["TableHeader"]),
            Paragraph("Raw Missing %", styles["TableHeader"]),
        ],
        [
            Paragraph(f"{prof.get('total_rows', 0):,}", styles["TableCell"]),
            Paragraph(f"{prof.get('total_columns', 0)}", styles["TableCell"]),
            Paragraph(f"{prof.get('duplicate_rows', 0):,}", styles["TableCell"]),
            Paragraph(f"{prof.get('missing_values', 0):,}", styles["TableCell"]),
            Paragraph(f"{prof.get('missing_percentage', 0.0):.2f}%", styles["TableCell"]),
        ],
    ]
    story.append(_styled_table(overview_data, col_widths=[usable_width / 5.0] * 5))
    story.append(Spacer(1, 0.45 * cm))

    story.append(Paragraph("Key Business Metrics Summary", styles["SubHeading"]))
    num_metrics = report.metrics.get("numerical_metrics", {})
    if num_metrics:
        metric_rows = [
            [
                Paragraph("Metric", styles["TableHeader"]),
                Paragraph("Total", styles["TableHeader"]),
                Paragraph("Average", styles["TableHeader"]),
                Paragraph("Median", styles["TableHeader"]),
                Paragraph("Min / Max", styles["TableHeader"]),
                Paragraph("Growth %", styles["TableHeader"]),
                Paragraph("Trend", styles["TableHeader"]),
            ]
        ]
        for col, m in num_metrics.items():
            g_str = f"{m['growth_rate']:+.2f}%" if m.get("growth_rate") is not None else "N/A"
            metric_rows.append(
                [
                    Paragraph(_safe_xml(col), styles["TableCell"]),
                    Paragraph(f"{m['total']:,.2f}", styles["TableCell"]),
                    Paragraph(f"{m['average']:,.2f}", styles["TableCell"]),
                    Paragraph(f"{m['median']:,.2f}", styles["TableCell"]),
                    Paragraph(f"{m['min']:,.1f} / {m['max']:,.1f}", styles["TableCell"]),
                    Paragraph(g_str, styles["TableCell"]),
                    Paragraph(_safe_xml(m.get("trend_direction", "N/A")), styles["TableCell"]),
                ]
            )
        widths = [
            usable_width * 0.19,
            usable_width * 0.14,
            usable_width * 0.13,
            usable_width * 0.12,
            usable_width * 0.19,
            usable_width * 0.11,
            usable_width * 0.12,
        ]
        story.append(_styled_table(metric_rows, col_widths=widths))
    else:
        story.append(Paragraph("No numerical metrics available.", styles["Body"]))

    story.append(Spacer(1, 0.45 * cm))
    story.append(Paragraph("Column Schema & Quality Audit", styles["SubHeading"]))
    col_profiles = prof.get("column_profiles", [])
    if col_profiles:
        cp_rows = [
            [
                Paragraph("Column", styles["TableHeader"]),
                Paragraph("Type", styles["TableHeader"]),
                Paragraph("Unique", styles["TableHeader"]),
                Paragraph("Raw Missing", styles["TableHeader"]),
                Paragraph("Missing %", styles["TableHeader"]),
            ]
        ]
        for cp in col_profiles[:15]:
            cp_rows.append(
                [
                    Paragraph(_safe_xml(cp["Column"]), styles["TableCell"]),
                    Paragraph(_safe_xml(cp["Type"]), styles["TableCell"]),
                    Paragraph(str(cp["Unique Values"]), styles["TableCell"]),
                    Paragraph(str(cp["Missing Values (Raw)"]), styles["TableCell"]),
                    Paragraph(f"{cp['Missing % (Raw)']:.2f}%", styles["TableCell"]),
                ]
            )
        story.append(
            _styled_table(
                cp_rows,
                col_widths=[usable_width * 0.30, usable_width * 0.18, usable_width * 0.16, usable_width * 0.18, usable_width * 0.18],
            )
        )

    story.append(PageBreak())

    # ==================== PAGE 3: VISUAL ANALYTICS & CHARTS ====================
    story.append(Paragraph("Visual Performance & Trend Analysis", styles["SectionHeading"]))
    valid_images = [
        img for img in report.chart_image_paths if img.get("path") and Path(img["path"]).exists()
    ]
    if valid_images:
        for idx, item in enumerate(valid_images[:4]):
            story.append(Paragraph(_safe_xml(item.get("title", f"Chart {idx + 1}")), styles["SubHeading"]))
            try:
                rl_img = Image(str(item["path"]), width=usable_width, height=usable_width * 0.48)
                story.append(rl_img)
                if item.get("description"):
                    story.append(Paragraph(_safe_xml(item["description"]), styles["Muted"]))
                story.append(Spacer(1, 0.25 * cm))
            except Exception:
                story.append(Paragraph("Chart image could not be embedded.", styles["Muted"]))
            if idx == 1 and len(valid_images) > 2:
                story.append(PageBreak())
    else:
        story.append(
            Paragraph(
                "Chart images were unavailable during export. Quantitative tables on Page 2 contain all underlying figures.",
                styles["Body"],
            )
        )

    story.append(PageBreak())

    # ==================== PAGE 4: KEY INSIGHTS, RISKS & OPPORTUNITIES ====================
    story.append(Paragraph("Key Business Insights", styles["SectionHeading"]))
    if report.insights:
        for idx, ins in enumerate(report.insights, start=1):
            clean_ins = str(ins).replace("**", "")
            story.append(Paragraph(f"<b>{idx}.</b> {_safe_xml(clean_ins)}", styles["Body"]))
    else:
        story.append(Paragraph("No verified insights generated for this dataset.", styles["Body"]))

    story.append(Spacer(1, 0.45 * cm))
    ro = split_risks_and_opportunities(report.metrics, report.insights)
    story.append(Paragraph("Risks & Opportunities Assessment", styles["SectionHeading"]))

    ro_rows = [
        [
            Paragraph("Identified Business Risks", styles["TableHeader"]),
            Paragraph("Growth Opportunities", styles["TableHeader"]),
        ]
    ]
    max_len = max(len(ro["risks"]), len(ro["opportunities"]), 1)
    for i in range(max_len):
        r_text = f"• {ro['risks'][i]}" if i < len(ro["risks"]) else ""
        o_text = f"• {ro['opportunities'][i]}" if i < len(ro["opportunities"]) else ""
        ro_rows.append(
            [
                Paragraph(_safe_xml(r_text), styles["TableCell"]),
                Paragraph(_safe_xml(o_text), styles["TableCell"]),
            ]
        )
    story.append(_styled_table(ro_rows, col_widths=[usable_width * 0.5, usable_width * 0.5]))

    story.append(PageBreak())

    # ==================== PAGE 5: STRATEGIC RECOMMENDATIONS & CONCLUSION ====================
    story.append(Paragraph("Strategic Business Recommendations", styles["SectionHeading"]))
    if report.recommendations:
        for idx, rec in enumerate(report.recommendations, start=1):
            story.append(
                Paragraph(
                    f"<b>Recommendation {idx}: {_safe_xml(rec.get('title', 'Strategic Action'))}</b>",
                    styles["SubHeading"],
                )
            )
            rec_tbl_data = [
                [
                    Paragraph("<b>Objective</b>", styles["TableCell"]),
                    Paragraph(_safe_xml(rec.get("objective", "")), styles["TableCell"]),
                ],
                [
                    Paragraph("<b>Recommended Action</b>", styles["TableCell"]),
                    Paragraph(_safe_xml(rec.get("action", "")), styles["TableCell"]),
                ],
                [
                    Paragraph("<b>Expected Benefit</b>", styles["TableCell"]),
                    Paragraph(_safe_xml(rec.get("expected_benefit", "")), styles["TableCell"]),
                ],
            ]
            rec_tbl = Table(rec_tbl_data, colWidths=[usable_width * 0.24, usable_width * 0.76])
            rec_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
                        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 7),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.append(rec_tbl)
            story.append(Spacer(1, 0.3 * cm))
    else:
        story.append(Paragraph("No recommendations generated.", styles["Body"]))

    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("Conclusion", styles["SectionHeading"]))
    story.append(Paragraph(_safe_xml(report.conclusion or "Report complete."), styles["Body"]))

    doc.build(story, onFirstPage=_draw_header_footer, onLaterPages=_draw_header_footer)
    return pdf_path
