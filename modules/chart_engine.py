"""Dynamic Plotly chart selection, interactive rendering, and Kaleido PNG export."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config.settings import DEFAULT_CHART_PALETTE
from modules.data_loader import detect_column_types, parse_period_series
from modules.metrics_engine import find_matching_column


def select_chart_type(
    date_cols: List[str],
    num_cols: List[str],
    cat_cols: List[str],
    intent: str = "auto",
) -> str:
    """Select an appropriate chart type deterministically based on dataset column types.

    Rules:
    - Date + numerical column -> 'line' (Trend Line Chart)
    - Categorical + numerical column -> 'bar'
    - Single numerical column only -> 'histogram'
    - Category distribution -> 'donut' (Pie/Donut Chart)
    - Multiple numerical columns (without date/category focus) -> 'comparative_bar'
    """
    if intent == "distribution" and cat_cols:
        return "donut"
    if intent == "comparative" and len(num_cols) >= 2:
        return "comparative_bar"
    if date_cols and num_cols:
        return "line"
    if cat_cols and num_cols:
        return "bar"
    if len(num_cols) == 1 and not date_cols and not cat_cols:
        return "histogram"
    if len(num_cols) >= 2 and not cat_cols:
        return "comparative_bar"
    if cat_cols and not num_cols:
        return "donut"
    return "bar"


def _apply_enterprise_layout(
    fig: go.Figure,
    title: str,
    x_title: str = "",
    y_title: str = "",
) -> go.Figure:
    """Apply consistent typography, margins, gridlines, and hover tooltips."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#0F2942", family="Inter, Arial, sans-serif"), x=0.02),
        xaxis_title=x_title,
        yaxis_title=y_title,
        font=dict(family="Inter, Arial, sans-serif", size=12, color="#334155"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=50, r=25, t=55, b=50),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.8)",
        ),
        hovermode="x unified" if x_title else "closest",
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1", tickfont=dict(color="#475569"))
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", linecolor="#CBD5E1", tickfont=dict(color="#475569"))
    return fig


def _prepare_chronological_df(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Return a copy sorted chronologically by date_col while preserving original label."""
    out = df.copy()
    parsed, ok = parse_period_series(out[date_col])
    if ok:
        out["_sort_dt"] = parsed
        out = out.sort_values("_sort_dt")
    return out


def build_trend_line_chart(
    df: pd.DataFrame,
    date_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    palette: Optional[List[str]] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Build an interactive time-series trend line chart."""
    colors = palette or DEFAULT_CHART_PALETTE
    sorted_df = _prepare_chronological_df(df, date_col)
    period_order = sorted_df[date_col].astype(str).drop_duplicates().tolist()

    if color_col and color_col in sorted_df.columns and sorted_df[color_col].nunique() <= 8:
        grouped = (
            sorted_df.groupby([date_col, color_col], sort=False)[y_col]
            .sum()
            .reset_index()
        )
        fig = px.line(
            grouped,
            x=date_col,
            y=y_col,
            color=color_col,
            markers=True,
            color_discrete_sequence=colors,
            category_orders={date_col: period_order},
        )
    else:
        grouped = sorted_df.groupby(date_col, sort=False)[y_col].sum().reset_index()
        fig = px.line(
            grouped,
            x=date_col,
            y=y_col,
            markers=True,
            color_discrete_sequence=colors,
            category_orders={date_col: period_order},
        )
        fig.update_traces(line=dict(width=3), marker=dict(size=7))

    chart_title = title or f"{y_col.replace('_', ' ').title()} Trend Over {date_col.replace('_', ' ').title()}"
    return _apply_enterprise_layout(
        fig,
        title=chart_title,
        x_title=date_col.replace("_", " ").title(),
        y_title=y_col.replace("_", " ").title(),
    )


def build_category_bar_chart(
    df: pd.DataFrame,
    cat_col: str,
    y_col: str,
    agg_func: str = "sum",
    palette: Optional[List[str]] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Build an aggregated bar chart comparing categories across a numerical metric."""
    colors = palette or DEFAULT_CHART_PALETTE
    grouped = (
        df.groupby(cat_col, as_index=False)[y_col]
        .agg(agg_func)
        .sort_values(y_col, ascending=False)
        .head(12)
    )
    fig = px.bar(
        grouped,
        x=cat_col,
        y=y_col,
        color=cat_col,
        text_auto=".2s",
        color_discrete_sequence=colors,
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    chart_title = title or f"{y_col.replace('_', ' ').title()} by {cat_col.replace('_', ' ').title()} ({agg_func.title()})"
    fig = _apply_enterprise_layout(
        fig,
        title=chart_title,
        x_title=cat_col.replace("_", " ").title(),
        y_title=y_col.replace("_", " ").title(),
    )
    fig.update_layout(showlegend=False)
    return fig


def build_comparative_bar_chart(
    df: pd.DataFrame,
    num_cols: List[str],
    group_col: Optional[str] = None,
    palette: Optional[List[str]] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Build a comparative grouped bar chart across multiple numerical columns."""
    colors = palette or DEFAULT_CHART_PALETTE
    selected_cols = num_cols[:4]

    if group_col and group_col in df.columns:
        grouped = df.groupby(group_col, as_index=False)[selected_cols].sum().head(10)
        melted = grouped.melt(id_vars=[group_col], value_vars=selected_cols, var_name="Metric", value_name="Value")
        fig = px.bar(
            melted,
            x=group_col,
            y="Value",
            color="Metric",
            barmode="group",
            color_discrete_sequence=colors,
        )
        x_label = group_col.replace("_", " ").title()
    else:
        totals = pd.DataFrame(
            {"Metric": selected_cols, "Value": [float(df[c].sum()) for c in selected_cols]}
        )
        fig = px.bar(
            totals,
            x="Metric",
            y="Value",
            color="Metric",
            text_auto=".2s",
            color_discrete_sequence=colors,
        )
        x_label = "Metric"

    chart_title = title or f"Comparative Performance: {', '.join(c.replace('_', ' ').title() for c in selected_cols)}"
    return _apply_enterprise_layout(fig, title=chart_title, x_title=x_label, y_title="Total Value")


def build_donut_chart(
    df: pd.DataFrame,
    cat_col: str,
    value_col: Optional[str] = None,
    palette: Optional[List[str]] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Build a donut chart showing category share by value or record count."""
    colors = palette or DEFAULT_CHART_PALETTE
    if value_col and value_col in df.columns:
        # Use absolute sums for pie proportions if negatives exist
        grouped = df.groupby(cat_col, as_index=False)[value_col].sum()
        grouped["_abs_val"] = grouped[value_col].abs()
        grouped = grouped.sort_values("_abs_val", ascending=False).head(8)
        fig = px.pie(
            grouped,
            names=cat_col,
            values="_abs_val",
            hole=0.48,
            color_discrete_sequence=colors,
        )
        chart_title = title or f"{value_col.replace('_', ' ').title()} Share by {cat_col.replace('_', ' ').title()}"
    else:
        vc = df[cat_col].astype(str).value_counts().head(8).reset_index()
        vc.columns = [cat_col, "Count"]
        fig = px.pie(
            vc,
            names=cat_col,
            values="Count",
            hole=0.48,
            color_discrete_sequence=colors,
        )
        chart_title = title or f"Distribution of {cat_col.replace('_', ' ').title()}"

    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _apply_enterprise_layout(fig, title=chart_title)


def build_histogram_chart(
    df: pd.DataFrame,
    num_col: str,
    palette: Optional[List[str]] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Build a distribution histogram for a single numerical column."""
    colors = palette or DEFAULT_CHART_PALETTE
    fig = px.histogram(
        df,
        x=num_col,
        nbins=min(25, max(8, len(df) // 3)),
        color_discrete_sequence=[colors[0]],
    )
    chart_title = title or f"Distribution of {num_col.replace('_', ' ').title()}"
    return _apply_enterprise_layout(
        fig,
        title=chart_title,
        x_title=num_col.replace("_", " ").title(),
        y_title="Frequency",
    )


def generate_auto_charts(
    df: pd.DataFrame,
    date_cols: Optional[List[str]] = None,
    num_cols: Optional[List[str]] = None,
    cat_cols: Optional[List[str]] = None,
    palette: Optional[List[str]] = None,
    max_charts: int = 6,
) -> List[Dict[str, Any]]:
    """Automatically generate a curated suite of interactive charts for the dataset."""
    if df is None or df.empty:
        return []

    if date_cols is None or num_cols is None or cat_cols is None:
        date_cols, num_cols, cat_cols = detect_column_types(df)

    colors = palette or DEFAULT_CHART_PALETTE
    charts: List[Dict[str, Any]] = []

    rev_col = find_matching_column(num_cols, ("revenue", "sales", "budget", "spend")) or (num_cols[0] if num_cols else None)
    profit_col = find_matching_column(num_cols, ("profit", "conversions", "variance", "cac"))
    if not profit_col and len(num_cols) > 1:
        profit_col = num_cols[1]

    exp_col = find_matching_column(num_cols, ("actual_spend", "spend", "expense", "cost", "cac"))
    region_col = find_matching_column(cat_cols, ("region", "department", "channel", "country", "segment")) or (cat_cols[0] if cat_cols else None)
    product_col = find_matching_column(cat_cols, ("product", "category", "campaign", "item"))
    if not product_col and len(cat_cols) > 1:
        product_col = cat_cols[1]

    primary_date = date_cols[0] if date_cols else None

    # 1. Primary Trend Line (Date + Primary Metric)
    if primary_date and rev_col:
        ctype = select_chart_type([primary_date], [rev_col], cat_cols, intent="auto")
        fig = build_trend_line_chart(df, primary_date, rev_col, palette=colors)
        charts.append(
            {
                "id": "primary_trend",
                "title": fig.layout.title.text,
                "chart_type": ctype,
                "figure": fig,
                "description": f"Chronological progression of {rev_col} across {primary_date}.",
            }
        )

    # 2. Secondary Trend Line (Date + Profit / Secondary Metric, grouped if helpful)
    if primary_date and profit_col and profit_col != rev_col:
        color_dim = region_col if (region_col and df[region_col].nunique() <= 6) else None
        fig = build_trend_line_chart(
            df,
            primary_date,
            profit_col,
            color_col=color_dim,
            palette=colors,
            title=f"{profit_col.replace('_', ' ').title()} Trend" + (f" by {color_dim.title()}" if color_dim else ""),
        )
        charts.append(
            {
                "id": "secondary_trend",
                "title": fig.layout.title.text,
                "chart_type": "line",
                "figure": fig,
                "description": f"Time-series view of {profit_col}.",
            }
        )

    # 3. Category Bar Comparison (Region / Department / Channel)
    if region_col and rev_col:
        ctype = select_chart_type([], [rev_col], [region_col], intent="auto")
        fig = build_category_bar_chart(df, region_col, rev_col, palette=colors)
        charts.append(
            {
                "id": "category_comparison",
                "title": fig.layout.title.text,
                "chart_type": ctype,
                "figure": fig,
                "description": f"Comparison of {rev_col} across {region_col}.",
            }
        )

    # 4. Product / Secondary Category Performance
    if product_col and rev_col:
        fig = build_category_bar_chart(df, product_col, profit_col or rev_col, palette=colors)
        charts.append(
            {
                "id": "product_performance",
                "title": fig.layout.title.text,
                "chart_type": "bar",
                "figure": fig,
                "description": f"Performance breakdown across {product_col}.",
            }
        )

    # 5. Distribution Donut Chart (Expense / Spend / Primary Share)
    if region_col:
        dist_val = exp_col or rev_col
        fig = build_donut_chart(df, region_col, value_col=dist_val, palette=colors)
        charts.append(
            {
                "id": "distribution_donut",
                "title": fig.layout.title.text,
                "chart_type": "donut",
                "figure": fig,
                "description": f"Proportional share across {region_col}.",
            }
        )

    # 6. Comparative Multi-Numeric Bar or Single Numeric Histogram
    if len(num_cols) >= 2:
        fig = build_comparative_bar_chart(df, num_cols, group_col=region_col, palette=colors)
        charts.append(
            {
                "id": "comparative_metrics",
                "title": fig.layout.title.text,
                "chart_type": "comparative_bar",
                "figure": fig,
                "description": "Side-by-side comparison across key numerical indicators.",
            }
        )
    elif len(num_cols) == 1:
        fig = build_histogram_chart(df, num_cols[0], palette=colors)
        charts.append(
            {
                "id": "numeric_histogram",
                "title": fig.layout.title.text,
                "chart_type": "histogram",
                "figure": fig,
                "description": f"Value frequency distribution of {num_cols[0]}.",
            }
        )

    return charts[:max_charts]


def generate_custom_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: Optional[str],
    y_cols: List[str],
    agg_func: str = "sum",
    color_col: Optional[str] = None,
    palette: Optional[List[str]] = None,
) -> go.Figure:
    """Create a user-customized Plotly chart from selected columns."""
    colors = palette or DEFAULT_CHART_PALETTE
    if not y_cols and chart_type != "donut":
        raise ValueError("Please select at least one numerical column for the Y-axis.")

    if chart_type == "Line Chart":
        if not x_col:
            raise ValueError("Please select an X-axis column for the Line Chart.")
        return build_trend_line_chart(df, x_col, y_cols[0], color_col=color_col, palette=colors)

    if chart_type == "Bar Chart":
        if not x_col:
            raise ValueError("Please select a category X-axis column for the Bar Chart.")
        return build_category_bar_chart(df, x_col, y_cols[0], agg_func=agg_func, palette=colors)

    if chart_type == "Comparative Bar Chart":
        return build_comparative_bar_chart(df, y_cols, group_col=x_col, palette=colors)

    if chart_type == "Donut Chart":
        if not x_col:
            raise ValueError("Please select a category column for the Donut Chart.")
        return build_donut_chart(df, x_col, value_col=y_cols[0] if y_cols else None, palette=colors)

    if chart_type == "Histogram":
        return build_histogram_chart(df, y_cols[0], palette=colors)

    raise ValueError(f"Unsupported chart type: {chart_type}")


def _render_matplotlib_fallback(
    fig: go.Figure,
    output_path: Path,
    width: int = 920,
    height: int = 460,
) -> Tuple[bool, Optional[Path], str]:
    """Render a clean static Matplotlib PNG from Plotly trace data when Kaleido is unavailable."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        dpi = 150
        fig_mpl, ax = plt.subplots(figsize=(width / 100.0, height / 100.0), dpi=dpi)
        title_text = fig.layout.title.text if fig.layout.title and fig.layout.title.text else ""
        x_title = fig.layout.xaxis.title.text if fig.layout.xaxis and fig.layout.xaxis.title else ""
        y_title = fig.layout.yaxis.title.text if fig.layout.yaxis and fig.layout.yaxis.title else ""

        palette = DEFAULT_CHART_PALETTE
        plotted = False
        for idx, trace in enumerate(fig.data):
            color = palette[idx % len(palette)]
            ttype = getattr(trace, "type", "")
            name = getattr(trace, "name", f"Series {idx + 1}") or f"Series {idx + 1}"
            if ttype == "scatter":
                ax.plot(list(trace.x), list(trace.y), marker="o", linewidth=2.2, label=name, color=color)
                plotted = True
            elif ttype == "bar":
                x_vals = [str(v) for v in trace.x]
                y_vals = [float(v) if v is not None else 0.0 for v in trace.y]
                ax.bar(x_vals, y_vals, label=name, color=color, alpha=0.9)
                plotted = True
            elif ttype == "pie":
                labels = [str(v) for v in trace.labels]
                vals = [float(v) if v is not None else 0.0 for v in trace.values]
                ax.pie(vals, labels=labels, autopct="%1.1f%%", colors=palette[: len(vals)])
                plotted = True
            elif ttype == "histogram":
                vals = [float(v) for v in trace.x if v is not None]
                ax.hist(vals, bins=15, color=color, edgecolor="white")
                plotted = True

        if not plotted:
            plt.close(fig_mpl)
            return False, None, "No supported trace types for Matplotlib fallback."

        ax.set_title(title_text, fontsize=12, fontweight="bold", color="#0F2942", pad=12)
        if x_title:
            ax.set_xlabel(x_title, fontsize=10, color="#334155")
        if y_title:
            ax.set_ylabel(y_title, fontsize=10, color="#334155")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        if len(fig.data) > 1:
            ax.legend(frameon=False, fontsize=8)
        plt.xticks(rotation=25, ha="right", fontsize=8)
        plt.tight_layout()
        fig_mpl.savefig(str(output_path), format="png", dpi=dpi)
        plt.close(fig_mpl)
        if output_path.exists() and output_path.stat().st_size > 0:
            return True, output_path, ""
        return False, None, "Fallback chart image was empty."
    except Exception as exc:
        return False, None, f"Chart fallback export failed: {type(exc).__name__}: {exc}"


_KALEIDO_UNAVAILABLE = False


def export_chart_to_png(
    fig: go.Figure,
    output_path: Path,
    width: int = 920,
    height: int = 460,
    scale: int = 2,
    timeout_seconds: int = 8,
) -> Tuple[bool, Optional[Path], str]:
    """Export a Plotly figure to PNG using Kaleido with a timeout and Matplotlib fallback."""
    global _KALEIDO_UNAVAILABLE
    import threading

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    kaleido_err: List[str] = []

    if not _KALEIDO_UNAVAILABLE:
        def _run_kaleido() -> None:
            try:
                fig.write_image(str(output_path), format="png", width=width, height=height, scale=scale)
            except Exception as exc:
                kaleido_err.append(f"{type(exc).__name__}: {exc}")

        worker = threading.Thread(target=_run_kaleido, daemon=True)
        worker.start()
        worker.join(timeout=timeout_seconds)

        if not worker.is_alive() and not kaleido_err and output_path.exists() and output_path.stat().st_size > 0:
            return True, output_path, ""
        _KALEIDO_UNAVAILABLE = True

    # Fallback cleanly to Matplotlib if Kaleido is unavailable or timed out
    ok, fb_path, fb_err = _render_matplotlib_fallback(fig, output_path, width=width, height=height)
    if ok:
        return True, fb_path, ""

    reason = kaleido_err[0] if kaleido_err else fb_err
    return False, None, f"PNG export unavailable: {reason}"
