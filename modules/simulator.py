"""What-If Financial & Operational Scenario Simulator."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go

from config.settings import DEFAULT_CHART_PALETTE


def project_value(current_value: float, change_pct: float) -> float:
    """Compute projected metric: Projected Value = Current Value * (1 + Change% / 100)."""
    return round(float(current_value) * (1.0 + float(change_pct) / 100.0), 2)


def run_what_if_simulation(
    current_primary: float,
    current_expense: float,
    current_budget: float,
    primary_growth_pct: float,
    expense_reduction_pct: float,
    budget_change_pct: float,
    primary_label: str = "Primary Revenue / Output",
    expense_label: str = "Operating Expenses / Spend",
    budget_label: str = "Allocated Budget",
    current_profit: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute projected metrics, differences, and percentage changes clearly marked as projections."""
    projected_primary = project_value(current_primary, primary_growth_pct)
    # Expense reduction decreases expense by expense_reduction_pct
    projected_expense = project_value(current_expense, -abs(expense_reduction_pct))
    projected_budget = project_value(current_budget, budget_change_pct)

    rows: List[Dict[str, Any]] = []

    def _add_row(metric_name: str, current_v: float, projected_v: float) -> None:
        diff = round(projected_v - current_v, 2)
        pct_change = round((diff / abs(current_v)) * 100.0, 2) if current_v != 0 else 0.0
        rows.append(
            {
                "Metric": metric_name,
                "Current Performance": round(current_v, 2),
                "Projected (Simulated)": round(projected_v, 2),
                "Difference": diff,
                "Percentage Change (%)": pct_change,
            }
        )

    _add_row(primary_label, current_primary, projected_primary)
    _add_row(expense_label, current_expense, projected_expense)
    _add_row(budget_label, current_budget, projected_budget)

    if current_profit is not None:
        # Projected profit adjusts for primary upside and expense savings
        delta_primary = projected_primary - current_primary
        delta_expense_saved = current_expense - projected_expense
        projected_profit = round(current_profit + delta_primary + delta_expense_saved, 2)
        _add_row("Projected Net Profit (Simulated)", current_profit, projected_profit)

    return {
        "is_projection": True,
        "disclaimer": "Simulated projections based on user assumptions — NOT actual historical or guaranteed results.",
        "comparison_table": pd.DataFrame(rows),
        "rows": rows,
    }


def build_simulation_comparison_chart(
    comparison_df: pd.DataFrame,
    palette: Optional[List[str]] = None,
) -> go.Figure:
    """Create a grouped Plotly bar chart comparing Current vs. Projected (Simulated) metrics."""
    colors = palette or DEFAULT_CHART_PALETTE
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Current Performance (Actual)",
            x=comparison_df["Metric"],
            y=comparison_df["Current Performance"],
            marker_color=colors[0],
            text=comparison_df["Current Performance"].apply(lambda v: f"{v:,.0f}"),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Projected Performance (Simulated)",
            x=comparison_df["Metric"],
            y=comparison_df["Projected (Simulated)"],
            marker_color=colors[2] if len(colors) > 2 else "#0D9488",
            text=comparison_df["Projected (Simulated)"].apply(lambda v: f"{v:,.0f}"),
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Current vs. Projected (Simulated) Business Performance",
        barmode="group",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, Arial, sans-serif", size=12, color="#0F2942"),
        margin=dict(l=50, r=30, t=60, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0")
    return fig
