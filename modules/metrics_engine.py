"""Metrics computation engine for numerical, categorical, and chronological analytics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.data_loader import detect_column_types, parse_period_series


def calculate_growth_rate(current_value: float, previous_value: float) -> Optional[float]:
    """Compute percentage growth rate: ((Current - Previous) / Previous) * 100.

    Returns None when previous_value is 0 or non-finite so callers handle division
    by zero safely without fabricating growth rates.
    """
    if previous_value is None or current_value is None:
        return None
    if not np.isfinite(previous_value) or not np.isfinite(current_value):
        return None
    if previous_value == 0:
        return None
    return round(((float(current_value) - float(previous_value)) / abs(float(previous_value))) * 100.0, 2)


def classify_trend(growth_rate: Optional[float], threshold: float = 2.0) -> str:
    """Classify trend direction from a percentage growth rate."""
    if growth_rate is None:
        return "Insufficient Data"
    if growth_rate > threshold:
        return "Upward"
    if growth_rate < -threshold:
        return "Downward"
    return "Stable"


def _compute_series_growth(values: pd.Series) -> Tuple[Optional[float], str]:
    """Compute growth across an ordered series (comparing latest vs previous or 2nd half vs 1st half)."""
    clean = pd.to_numeric(values, errors="coerce").dropna()
    n = len(clean)
    if n < 2:
        return None, "Insufficient Data"

    if n >= 4:
        mid = n // 2
        first_half = float(clean.iloc[:mid].sum())
        second_half = float(clean.iloc[mid:].sum())
        growth = calculate_growth_rate(second_half, first_half)
    else:
        growth = calculate_growth_rate(float(clean.iloc[-1]), float(clean.iloc[0]))

    return growth, classify_trend(growth)


def compute_metrics(
    df: pd.DataFrame,
    date_cols: Optional[List[str]] = None,
    num_cols: Optional[List[str]] = None,
    cat_cols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Calculate comprehensive numerical, categorical, chronological, and anomaly metrics."""
    if df is None or df.empty:
        return {
            "row_count": 0,
            "column_count": 0,
            "numerical_metrics": {},
            "categorical_metrics": {},
            "time_series_metrics": {},
            "anomalies": [],
            "date_columns": [],
            "numerical_columns": [],
            "categorical_columns": [],
        }

    if date_cols is None or num_cols is None or cat_cols is None:
        date_cols, num_cols, cat_cols = detect_column_types(df)

    primary_date_col = date_cols[0] if date_cols else None
    working_df = df.copy()

    # Prepare chronological sort order if a date column exists
    parsed_date_series: Optional[pd.Series] = None
    if primary_date_col:
        parsed_dt, ok = parse_period_series(working_df[primary_date_col])
        if ok:
            working_df["_sort_dt"] = parsed_dt
            working_df = working_df.sort_values("_sort_dt").reset_index(drop=True)
            parsed_date_series = working_df["_sort_dt"]

    # 1. Numerical metrics for every numerical column
    numerical_metrics: Dict[str, Dict[str, Any]] = {}
    for col in num_cols:
        series = pd.to_numeric(working_df[col], errors="coerce").dropna()
        if series.empty:
            continue

        total = round(float(series.sum()), 2)
        average = round(float(series.mean()), 2)
        median = round(float(series.median()), 2)
        minimum = round(float(series.min()), 2)
        maximum = round(float(series.max()), 2)
        std_dev = round(float(series.std(ddof=1)) if len(series) > 1 else 0.0, 2)

        # If chronological date column exists, compute period-aggregated growth; else row-order growth
        if primary_date_col and parsed_date_series is not None:
            period_totals = (
                working_df.groupby(primary_date_col, sort=False)[col]
                .sum()
                .dropna()
            )
            if len(period_totals) >= 2:
                latest_period_val = float(period_totals.iloc[-1])
                prev_period_val = float(period_totals.iloc[-2])
                pop_growth = calculate_growth_rate(latest_period_val, prev_period_val)
                overall_growth, trend_dir = _compute_series_growth(period_totals)
                # Prefer period-over-period growth if overall is None, or expose both
                growth_rate = pop_growth if pop_growth is not None else overall_growth
                if overall_growth is not None and len(period_totals) >= 4:
                    trend_dir = classify_trend(overall_growth)
                else:
                    trend_dir = classify_trend(growth_rate)
            else:
                pop_growth = None
                overall_growth = None
                growth_rate = None
                trend_dir = "Insufficient Data"
        else:
            pop_growth = None
            overall_growth, trend_dir = _compute_series_growth(series)
            growth_rate = overall_growth

        numerical_metrics[col] = {
            "total": total,
            "average": average,
            "median": median,
            "min": minimum,
            "max": maximum,
            "std": std_dev,
            "growth_rate": growth_rate,
            "period_over_period_growth": pop_growth,
            "overall_half_growth": overall_growth,
            "trend_direction": trend_dir,
            "count": int(series.count()),
        }

    # 2. Categorical metrics
    categorical_metrics: Dict[str, Dict[str, Any]] = {}
    for col in cat_cols:
        s = working_df[col].astype(str)
        vc = s.value_counts()
        unique_cnt = int(s.nunique(dropna=True))
        most_freq = str(vc.index[0]) if not vc.empty else "N/A"
        most_freq_cnt = int(vc.iloc[0]) if not vc.empty else 0

        distribution = [
            {
                "category": str(cat),
                "count": int(cnt),
                "share_pct": round((int(cnt) / len(working_df)) * 100, 2) if len(working_df) > 0 else 0.0,
            }
            for cat, cnt in vc.head(12).items()
        ]

        aggregated: Dict[str, List[Dict[str, Any]]] = {}
        for num_col in num_cols:
            grp = (
                working_df.groupby(col, as_index=False)[num_col]
                .agg(["sum", "mean", "count"])
                .reset_index()
            )
            grp = grp.sort_values("sum", ascending=False).head(12)
            aggregated[num_col] = [
                {
                    "category": str(row[col]),
                    "sum": round(float(row["sum"]), 2),
                    "mean": round(float(row["mean"]), 2),
                    "count": int(row["count"]),
                }
                for _, row in grp.iterrows()
            ]

        categorical_metrics[col] = {
            "unique_categories": unique_cnt,
            "most_frequent_category": most_freq,
            "most_frequent_count": most_freq_cnt,
            "distribution": distribution,
            "aggregated_by_category": aggregated,
        }

    # 3. Date / Chronological period-over-period metrics
    time_series_metrics: Dict[str, Dict[str, Any]] = {}
    for dcol in date_cols:
        temp = working_df.copy()
        parsed_dt, ok = parse_period_series(temp[dcol])
        if ok:
            temp["_dt"] = parsed_dt
            temp = temp.sort_values("_dt")

        # Group by raw period label preserving chronological order
        period_order = temp[dcol].astype(str).drop_duplicates().tolist()
        if len(period_order) < 2:
            time_series_metrics[dcol] = {
                "periods": period_order,
                "period_count": len(period_order),
                "granularity": "Single Period",
                "series": {},
            }
            continue

        # Infer granularity label from median day delta
        granularity = "Period"
        if ok and parsed_dt.dropna().nunique() >= 2:
            diffs = parsed_dt.dropna().sort_values().unique()
            deltas = np.diff(diffs).astype("timedelta64[D]").astype(int)
            med_days = float(np.median(deltas)) if len(deltas) > 0 else 0
            if med_days <= 9:
                granularity = "Weekly"
            elif 25 <= med_days <= 35:
                granularity = "Monthly"
            elif 80 <= med_days <= 100:
                granularity = "Quarterly"
            elif med_days >= 350:
                granularity = "Annual"

        series_by_num: Dict[str, Any] = {}
        for num_col in num_cols:
            agg_df = (
                temp.groupby(dcol, sort=False)[num_col]
                .sum()
                .reindex(period_order)
                .reset_index()
            )
            agg_df.columns = ["period", "value"]
            agg_df["prev_value"] = agg_df["value"].shift(1)
            agg_df["abs_change"] = agg_df["value"] - agg_df["prev_value"]
            agg_df["pct_change"] = [
                calculate_growth_rate(curr, prev)
                for curr, prev in zip(agg_df["value"], agg_df["prev_value"])
            ]

            valid_pcts = [p for p in agg_df["pct_change"].tolist() if p is not None]
            latest_pct = valid_pcts[-1] if valid_pcts else None
            peak_idx = agg_df["value"].idxmax()
            low_idx = agg_df["value"].idxmin()

            series_by_num[num_col] = {
                "records": [
                    {
                        "period": str(r["period"]),
                        "value": round(float(r["value"]), 2),
                        "abs_change": round(float(r["abs_change"]), 2) if pd.notna(r["abs_change"]) else None,
                        "pct_change": r["pct_change"],
                    }
                    for _, r in agg_df.iterrows()
                ],
                "latest_period": str(agg_df.iloc[-1]["period"]),
                "latest_value": round(float(agg_df.iloc[-1]["value"]), 2),
                "previous_value": round(float(agg_df.iloc[-2]["value"]), 2),
                "latest_pop_growth": latest_pct,
                "peak_period": str(agg_df.loc[peak_idx, "period"]),
                "peak_value": round(float(agg_df.loc[peak_idx, "value"]), 2),
                "lowest_period": str(agg_df.loc[low_idx, "period"]),
                "lowest_value": round(float(agg_df.loc[low_idx, "value"]), 2),
            }

        time_series_metrics[dcol] = {
            "periods": period_order,
            "period_count": len(period_order),
            "granularity": granularity,
            "series": series_by_num,
        }

    # 4. Detect statistical anomalies and significant period shifts
    anomalies = _detect_anomalies(working_df, num_cols, time_series_metrics)

    return {
        "row_count": int(len(working_df)),
        "column_count": int(len(working_df.columns)),
        "date_columns": date_cols,
        "numerical_columns": num_cols,
        "categorical_columns": cat_cols,
        "numerical_metrics": numerical_metrics,
        "categorical_metrics": categorical_metrics,
        "time_series_metrics": time_series_metrics,
        "anomalies": anomalies,
    }


def _detect_anomalies(
    df: pd.DataFrame,
    num_cols: List[str],
    time_series_metrics: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Identify statistically unusual values (|z| >= 2.0) or large period swings (>= 25%)."""
    anomalies: List[Dict[str, Any]] = []

    for col in num_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) >= 5:
            std = float(s.std(ddof=1))
            mean = float(s.mean())
            if std > 0:
                z_scores = (s - mean) / std
                outliers = s[z_scores.abs() >= 2.0]
                if not outliers.empty:
                    max_out_val = float(outliers.iloc[0])
                    anomalies.append(
                        {
                            "type": "Statistical Outlier",
                            "column": col,
                            "description": (
                                f"Detected {len(outliers)} outlier row(s) in '{col}' "
                                f"(e.g., {max_out_val:,.2f} vs mean {mean:,.2f}, std {std:,.2f})."
                            ),
                        }
                    )

        # Negative values in financial variance or profit columns
        neg_count = int((s < 0).sum())
        if neg_count > 0:
            min_neg = float(s.min())
            anomalies.append(
                {
                    "type": "Negative Value Alert",
                    "column": col,
                    "description": (
                        f"'{col}' contains {neg_count} negative record(s), reaching {min_neg:,.2f}."
                    ),
                }
            )

    for dcol, ts_info in time_series_metrics.items():
        for num_col, s_info in ts_info.get("series", {}).items():
            for rec in s_info.get("records", []):
                pct = rec.get("pct_change")
                if pct is not None and abs(pct) >= 25.0:
                    direction = "surge" if pct > 0 else "drop"
                    anomalies.append(
                        {
                            "type": "Period Swing",
                            "column": num_col,
                            "description": (
                                f"{num_col} experienced a {pct:+.2f}% {direction} in {rec['period']} "
                                f"(value: {rec['value']:,.2f})."
                            ),
                        }
                    )

    return anomalies[:12]


def find_matching_column(columns: List[str], keywords: Tuple[str, ...]) -> Optional[str]:
    """Find the first column whose lowercase name matches any keyword."""
    lowered = {c: c.lower() for c in columns}
    for kw in keywords:
        for col, lcol in lowered.items():
            if lcol == kw:
                return col
    for kw in keywords:
        for col, lcol in lowered.items():
            if kw in lcol:
                return col
    return None


def extract_dashboard_kpis(
    metrics: Dict[str, Any],
    report_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Map computed metrics dynamically to executive dashboard KPIs without hardcoding values."""
    num_metrics = metrics.get("numerical_metrics", {})
    num_cols = list(num_metrics.keys())
    report_stats = report_stats or {"count": 0, "latest_status": "No Reports Yet"}

    rev_col = find_matching_column(num_cols, ("revenue", "sales", "turnover", "income", "budget"))
    profit_col = find_matching_column(num_cols, ("profit", "margin", "net_income", "conversions", "ebitda"))
    exp_col = find_matching_column(num_cols, ("expense", "expenses", "actual_spend", "spend", "cost", "cac"))
    units_col = find_matching_column(num_cols, ("units_sold", "units", "quantity", "volume", "leads", "orders"))

    # Fallback gracefully if dataset uses custom numeric names
    used = {c for c in (rev_col, profit_col, exp_col, units_col) if c}
    remaining = [c for c in num_cols if c not in used]
    if not rev_col and remaining:
        rev_col = remaining.pop(0)
    if not profit_col and remaining:
        profit_col = remaining.pop(0)
    if not exp_col and remaining:
        exp_col = remaining.pop(0)
    if not units_col and remaining:
        units_col = remaining.pop(0)

    def _kpi_entry(col_name: Optional[str], default_label: str, agg_key: str = "total") -> Dict[str, Any]:
        if not col_name or col_name not in num_metrics:
            return {
                "label": default_label,
                "column": None,
                "value": None,
                "growth_rate": None,
                "trend": "N/A",
            }
        m = num_metrics[col_name]
        return {
            "label": f"{default_label} ({col_name})" if col_name.lower() not in default_label.lower() else default_label,
            "column": col_name,
            "value": m[agg_key],
            "growth_rate": m.get("growth_rate"),
            "trend": m.get("trend_direction", "N/A"),
        }

    primary_col = rev_col or (num_cols[0] if num_cols else None)
    primary_avg = num_metrics[primary_col]["average"] if primary_col in num_metrics else None
    primary_growth = num_metrics[primary_col]["growth_rate"] if primary_col in num_metrics else None
    primary_trend = num_metrics[primary_col]["trend_direction"] if primary_col in num_metrics else "Insufficient Data"

    return {
        "total_revenue": _kpi_entry(rev_col, "Total Revenue", "total"),
        "total_profit": _kpi_entry(profit_col, "Total Profit", "total"),
        "total_expenses": _kpi_entry(exp_col, "Total Expenses", "total"),
        "total_units": _kpi_entry(units_col, "Total Units Sold", "total"),
        "average_revenue": {
            "label": f"Average {primary_col}" if primary_col else "Average Value",
            "column": primary_col,
            "value": primary_avg,
            "growth_rate": primary_growth,
            "trend": primary_trend,
        },
        "growth_rate": {
            "label": f"{primary_col} Growth Rate" if primary_col else "Growth Rate",
            "column": primary_col,
            "value": primary_growth,
            "trend": primary_trend,
        },
        "reports_generated": {
            "label": "Reports Generated",
            "value": report_stats.get("count", 0),
        },
        "latest_report_status": {
            "label": "Latest Report Status",
            "value": report_stats.get("latest_status", "No Reports Yet"),
        },
    }
