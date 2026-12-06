"""Structured report layout definitions shared by Report Preview and PDF Exporter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ReportDocumentData:
    """Normalized 5-page executive report payload."""

    report_id: str
    dataset_name: str
    generated_date: str
    generated_by: str
    user_role: str
    title: str
    subtitle: str
    executive_summary: str
    narrative_mode: str  # "openai" or "fallback"
    model_name: str
    profile: Dict[str, Any]
    metrics: Dict[str, Any]
    insights: List[str]
    recommendations: List[Dict[str, str]]
    chart_specs: List[Dict[str, Any]] = field(default_factory=list)
    chart_image_paths: List[Dict[str, str]] = field(default_factory=list)
    conclusion: str = ""


def build_conclusion_text(
    dataset_name: str,
    metrics: Dict[str, Any],
    recommendations: List[Dict[str, str]],
    narrative_mode: str,
) -> str:
    """Create a grounded closing conclusion summarizing scope and next steps."""
    num_cols = metrics.get("numerical_columns", [])
    upward = [
        c.replace("_", " ").title()
        for c, m in metrics.get("numerical_metrics", {}).items()
        if m.get("trend_direction") == "Upward"
    ]
    downward = [
        c.replace("_", " ").title()
        for c, m in metrics.get("numerical_metrics", {}).items()
        if m.get("trend_direction") == "Downward"
    ]

    parts = [
        f"This report synthesized {metrics.get('row_count', 0):,} validated records from '{dataset_name}' "
        f"across {len(num_cols)} quantitative metric(s)."
    ]
    if upward:
        parts.append(f"Positive momentum was observed in {', '.join(upward)}.")
    if downward:
        parts.append(f"Focused corrective attention is advised for {', '.join(downward)}.")
    if recommendations:
        rec_titles = "; ".join(r.get("title", "") for r in recommendations if r.get("title"))
        parts.append(f"Prioritized strategic actions include: {rec_titles}.")
    if narrative_mode == "fallback":
        parts.append(
            "Note: Narrative sections in this edition were compiled via deterministic statistical rules "
            "(OpenAI API unavailable during generation)."
        )
    return " ".join(parts)


def split_risks_and_opportunities(
    metrics: Dict[str, Any],
    insights: List[str],
) -> Dict[str, List[str]]:
    """Separate computed trends and anomalies into Business Risks vs. Opportunities."""
    risks: List[str] = []
    opportunities: List[str] = []

    for col, m in metrics.get("numerical_metrics", {}).items():
        label = col.replace("_", " ").title()
        g = m.get("growth_rate")
        trend = m.get("trend_direction")
        if trend == "Upward" and g is not None:
            opportunities.append(f"{label} shows upward momentum ({g:+.2f}% growth), supporting expansion or scaling.")
        elif trend == "Downward" and g is not None:
            risks.append(f"{label} shows downward contraction ({g:+.2f}% growth), requiring diagnostic review.")

    for anom in metrics.get("anomalies", []):
        desc = anom.get("description", "")
        if anom.get("type") in {"Negative Value Alert", "Statistical Outlier"}:
            risks.append(desc)
        elif "surge" in desc.lower():
            opportunities.append(desc)
        else:
            risks.append(desc)

    if not opportunities and insights:
        opportunities.append(insights[0])
    if not risks:
        risks.append("Monitor period-over-period variance and data completeness across upcoming reporting cycles.")

    return {
        "risks": risks[:4],
        "opportunities": opportunities[:4],
    }
