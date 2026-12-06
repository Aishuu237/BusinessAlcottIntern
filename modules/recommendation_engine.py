"""Rule-based grounded insights, recommendations, and statistical fallback synthesis."""

from __future__ import annotations

from typing import Any, Dict, List


def build_verified_facts_digest(
    metrics: Dict[str, Any],
    profile: Dict[str, Any],
    dataset_name: str,
) -> Dict[str, Any]:
    """Build a compact, strictly verified facts payload to ground LLM prompts and fallbacks."""
    num_summary = {}
    for col, vals in metrics.get("numerical_metrics", {}).items():
        num_summary[col] = {
            "total": vals["total"],
            "average": vals["average"],
            "median": vals["median"],
            "min": vals["min"],
            "max": vals["max"],
            "std": vals["std"],
            "growth_rate_pct": vals["growth_rate"],
            "period_over_period_growth_pct": vals.get("period_over_period_growth"),
            "trend_direction": vals["trend_direction"],
        }

    cat_summary = {}
    for col, cvals in metrics.get("categorical_metrics", {}).items():
        top_aggs = {}
        for num_col, rows in cvals.get("aggregated_by_category", {}).items():
            top_aggs[num_col] = rows[:5]
        cat_summary[col] = {
            "unique_categories": cvals["unique_categories"],
            "most_frequent_category": cvals["most_frequent_category"],
            "most_frequent_count": cvals["most_frequent_count"],
            "top_aggregations": top_aggs,
        }

    ts_summary = {}
    for dcol, ts in metrics.get("time_series_metrics", {}).items():
        series_highlights = {}
        for ncol, s in ts.get("series", {}).items():
            series_highlights[ncol] = {
                "latest_period": s["latest_period"],
                "latest_value": s["latest_value"],
                "previous_value": s["previous_value"],
                "latest_pop_growth_pct": s["latest_pop_growth"],
                "peak_period": s["peak_period"],
                "peak_value": s["peak_value"],
                "lowest_period": s["lowest_period"],
                "lowest_value": s["lowest_value"],
            }
        ts_summary[dcol] = {
            "granularity": ts["granularity"],
            "period_count": ts["period_count"],
            "series_highlights": series_highlights,
        }

    return {
        "dataset_name": dataset_name,
        "dimensions": {
            "rows": profile.get("total_rows", metrics.get("row_count", 0)),
            "columns": profile.get("total_columns", metrics.get("column_count", 0)),
            "duplicate_rows": profile.get("duplicate_rows", 0),
            "missing_percentage": profile.get("missing_percentage", 0.0),
        },
        "numerical_metrics": num_summary,
        "categorical_metrics": cat_summary,
        "time_series_metrics": ts_summary,
        "detected_anomalies": metrics.get("anomalies", [])[:8],
    }


def generate_fallback_title_subtitle(dataset_name: str, metrics: Dict[str, Any]) -> Dict[str, str]:
    """Generate a deterministic report title and subtitle when OpenAI is unavailable."""
    clean_name = dataset_name.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()
    num_cols = metrics.get("numerical_columns", [])
    date_cols = metrics.get("date_columns", [])
    period_note = ""
    if date_cols:
        ts = metrics.get("time_series_metrics", {}).get(date_cols[0], {})
        periods = ts.get("periods", [])
        if len(periods) >= 2:
            period_note = f" ({periods[0]} to {periods[-1]})"

    focus = ", ".join(c.replace("_", " ").title() for c in num_cols[:3])
    return {
        "title": f"{clean_name} — Statistical Performance Report",
        "subtitle": f"Automated Quantitative Analysis of {focus}{period_note} [Rule-Based Summary]",
    }


def generate_fallback_executive_summary(
    metrics: Dict[str, Any],
    profile: Dict[str, Any],
    dataset_name: str,
) -> str:
    """Create a transparent, strictly calculated statistical summary when LLM is unavailable."""
    rows = profile.get("total_rows", metrics.get("row_count", 0))
    cols = profile.get("total_columns", metrics.get("column_count", 0))
    missing_pct = profile.get("missing_percentage", 0.0)
    num_metrics = metrics.get("numerical_metrics", {})

    lines = [
        f"[Statistical Fallback Mode — OpenAI narrative unavailable] "
        f"This automated statistical summary covers '{dataset_name}' ({rows:,} records across {cols} fields, "
        f"with {missing_pct:.2f}% raw missing data)."
    ]

    metric_phrases = []
    positive_trends = []
    negative_trends = []
    for col, m in list(num_metrics.items())[:5]:
        label = col.replace("_", " ").title()
        g = m.get("growth_rate")
        g_str = f"{g:+.2f}% growth" if g is not None else "insufficient period history for growth"
        metric_phrases.append(f"{label} totaled {m['total']:,.2f} (average {m['average']:,.2f}, {g_str})")
        if m.get("trend_direction") == "Upward":
            positive_trends.append(f"{label} ({g:+.2f}%)" if g is not None else label)
        elif m.get("trend_direction") == "Downward":
            negative_trends.append(f"{label} ({g:+.2f}%)" if g is not None else label)

    if metric_phrases:
        lines.append("Calculated Facts: " + "; ".join(metric_phrases) + ".")

    if positive_trends:
        lines.append("Upward Indicators: " + ", ".join(positive_trends) + " demonstrated positive momentum.")
    if negative_trends:
        lines.append("Downward Indicators / Risks: " + ", ".join(negative_trends) + " showed contraction and warrant review.")

    anomalies = metrics.get("anomalies", [])
    if anomalies:
        lines.append(f"Detected Anomalies: {anomalies[0]['description']}")

    lines.append(
        "Interpretation Note: These figures reflect deterministic Python calculations. "
        "Configure a valid OPENAI_API_KEY to enable full Generative AI executive narratives."
    )
    return "\n\n".join(lines)


def generate_fallback_insights(metrics: Dict[str, Any]) -> List[str]:
    """Generate 3 to 5 strictly grounded, rule-based insights from computed metrics."""
    insights: List[str] = []
    num_metrics = metrics.get("numerical_metrics", {})
    cat_metrics = metrics.get("categorical_metrics", {})
    ts_metrics = metrics.get("time_series_metrics", {})

    # Insight 1: Top growing or contracting numerical metric
    growth_candidates = [
        (col, m["growth_rate"], m)
        for col, m in num_metrics.items()
        if m.get("growth_rate") is not None
    ]
    if growth_candidates:
        best_col, best_g, best_m = max(growth_candidates, key=lambda x: x[1])
        insights.append(
            f"**{best_col.replace('_', ' ').title()} Trajectory ({best_m['trend_direction']})**: "
            f"Calculated total reached {best_m['total']:,.2f} (mean {best_m['average']:,.2f}) with a "
            f"{best_g:+.2f}% growth rate. Tracking this trajectory helps validate capacity and resource allocation."
        )

    # Insight 2: Time-series peak vs trough
    for dcol, ts in ts_metrics.items():
        series_dict = ts.get("series", {})
        if series_dict:
            first_num = next(iter(series_dict))
            s = series_dict[first_num]
            insights.append(
                f"**Chronological Peak & Trough in {first_num.replace('_', ' ').title()}**: "
                f"Across {ts['period_count']} {ts['granularity'].lower()} periods ({dcol}), performance peaked in "
                f"{s['peak_period']} ({s['peak_value']:,.2f}) and hit its lowest point in {s['lowest_period']} ({s['lowest_value']:,.2f}). "
                f"Understanding seasonal or operational drivers behind this spread informs planning."
            )
            break

    # Insight 3: Top category concentration
    for ccol, cm in cat_metrics.items():
        aggs = cm.get("aggregated_by_category", {})
        if aggs:
            first_num = next(iter(aggs))
            rows = aggs[first_num]
            if len(rows) >= 2:
                leader = rows[0]
                trailer = rows[-1]
                insights.append(
                    f"**Segment Concentration by {ccol.replace('_', ' ').title()}**: "
                    f"'{leader['category']}' leads {first_num.replace('_', ' ').title()} with {leader['sum']:,.2f} "
                    f"(mean {leader['mean']:,.2f}), compared to '{trailer['category']}' at {trailer['sum']:,.2f}. "
                    f"Evaluating top vs. bottom segments highlights high-performing drivers and underperforming areas."
                )
                break

    # Insight 4: Anomalies / Negative values / Rising cost check
    for anom in metrics.get("anomalies", [])[:2]:
        insights.append(f"**{anom['type']} ({anom['column']})**: {anom['description']}")

    # Ensure at least 3 insights if metrics exist
    if len(insights) < 3:
        for col, m in num_metrics.items():
            if len(insights) >= 3:
                break
            insights.append(
                f"**Spread in {col.replace('_', ' ').title()}**: Values range from {m['min']:,.2f} to {m['max']:,.2f} "
                f"(median {m['median']:,.2f}, std dev {m['std']:,.2f}), indicating the dispersion across observations."
            )

    return insights[:5]


def generate_fallback_recommendations(
    insights: List[str],
    metrics: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Generate 3 grounded, practical business recommendations without inventing numbers."""
    num_metrics = metrics.get("numerical_metrics", {})
    cat_metrics = metrics.get("categorical_metrics", {})
    anomalies = metrics.get("anomalies", [])

    recommendations: List[Dict[str, str]] = []

    # Recommendation 1: Address negative/contracting or high-variance metric
    negative_anomalies = [a for a in anomalies if a["type"] == "Negative Value Alert"]
    downward_cols = [c for c, m in num_metrics.items() if m.get("trend_direction") == "Downward"]
    if negative_anomalies:
        col_name = negative_anomalies[0]["column"]
        recommendations.append(
            {
                "title": f"Audit Negative Drivers in {col_name.replace('_', ' ').title()}",
                "objective": f"Stabilize negative occurrences identified in '{col_name}'.",
                "action": f"Conduct a line-item root-cause review of records exhibiting negative '{col_name}' values and implement threshold alerts before period close.",
                "expected_benefit": "Reduces recurring variances or losses and improves operational predictability.",
            }
        )
    elif downward_cols:
        col_name = downward_cols[0]
        recommendations.append(
            {
                "title": f"Reverse Contraction in {col_name.replace('_', ' ').title()}",
                "objective": f"Address the downward trend detected in '{col_name}'.",
                "action": f"Review segment-level drivers contributing to declining '{col_name}' and reallocate resources toward higher-efficiency segments.",
                "expected_benefit": "Mitigates downside momentum and strengthens period-over-period stability.",
            }
        )
    else:
        top_col = next(iter(num_metrics), "Core Metric")
        recommendations.append(
            {
                "title": f"Establish Continuous Monitoring for {top_col.replace('_', ' ').title()}",
                "objective": "Maintain visibility over period-to-period performance shifts.",
                "action": f"Set automated review checkpoints around '{top_col}' variance and outlier thresholds across reporting cycles.",
                "expected_benefit": "Enables faster executive intervention when performance deviates from historical baselines.",
            }
        )

    # Recommendation 2: Replicate top-performing category practices
    if cat_metrics:
        first_cat = next(iter(cat_metrics))
        aggs = cat_metrics[first_cat].get("aggregated_by_category", {})
        if aggs:
            first_num = next(iter(aggs))
            top_seg = aggs[first_num][0]["category"] if aggs[first_num] else "leading segment"
            recommendations.append(
                {
                    "title": f"Replicate Best Practices from Top {first_cat.replace('_', ' ').title()} ('{top_seg}')",
                    "objective": f"Lift underperforming {first_cat} segments toward top-quartile efficiency.",
                    "action": f"Benchmark workflows, pricing, or channel mix in '{top_seg}' and pilot those practices in lower-performing {first_cat} cohorts.",
                    "expected_benefit": "Improves portfolio balance and reduces over-reliance on a single segment.",
                }
            )

    # Recommendation 3: Volatility / Period Swing readiness
    swing_anoms = [a for a in anomalies if a["type"] == "Period Swing"]
    if swing_anoms:
        col_name = swing_anoms[0]["column"]
        recommendations.append(
            {
                "title": f"Align Capacity & Forecasting with {col_name.replace('_', ' ').title()} Volatility",
                "objective": "Prepare operations and budgets for sharp period-over-period swings.",
                "action": f"Incorporate historical peak and trough periods of '{col_name}' into rolling forecasts and flexible resource plans.",
                "expected_benefit": "Prevents bottlenecks during demand spikes and curbs idle spend during slower periods.",
            }
        )
    else:
        recommendations.append(
            {
                "title": "Standardize Data Hygiene & Automated Reporting Cadence",
                "objective": "Ensure consistent analytical readiness across future reporting cycles.",
                "action": "Enforce validation checks on incoming CSV/Excel extracts and schedule regular automated executive report reviews.",
                "expected_benefit": "Reduces manual reporting effort and preserves decision-making accuracy.",
            }
        )

    return recommendations[:3]
