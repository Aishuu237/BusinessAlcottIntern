"""Automated data profiling module."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from modules.data_loader import detect_column_types, parse_period_series


def profile_dataset(
    df: pd.DataFrame,
    date_cols: Optional[List[str]] = None,
    num_cols: Optional[List[str]] = None,
    cat_cols: Optional[List[str]] = None,
    raw_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Generate a comprehensive statistical and structural data profile."""
    if df is None or df.empty:
        return {
            "total_rows": 0,
            "total_columns": 0,
            "duplicate_rows": 0,
            "duplicate_percentage": 0.0,
            "missing_values": 0,
            "missing_percentage": 0.0,
            "column_profiles": [],
            "numerical_stats": [],
            "categorical_distributions": {},
            "date_ranges": {},
        }

    if date_cols is None or num_cols is None or cat_cols is None:
        date_cols, num_cols, cat_cols = detect_column_types(df)

    # Use raw_df for missing-value audit when available so pre-cleaning gaps are visible
    audit_df = raw_df if raw_df is not None else df

    total_rows = int(len(audit_df))
    total_cols = int(len(audit_df.columns))
    total_cells = total_rows * total_cols
    duplicate_rows = int(audit_df.duplicated().sum())
    duplicate_pct = round((duplicate_rows / total_rows) * 100, 2) if total_rows > 0 else 0.0
    total_missing = int(audit_df.isna().sum().sum())
    missing_pct = round((total_missing / total_cells) * 100, 2) if total_cells > 0 else 0.0

    column_profiles: List[Dict[str, Any]] = []
    for col in df.columns:
        if col in date_cols:
            semantic_type = "Date"
        elif col in num_cols:
            semantic_type = "Numerical"
        else:
            semantic_type = "Categorical"

        raw_missing = int(audit_df[col].isna().sum()) if col in audit_df.columns else 0
        col_missing_pct = round((raw_missing / total_rows) * 100, 2) if total_rows > 0 else 0.0
        column_profiles.append(
            {
                "Column": col,
                "Type": semantic_type,
                "Dtype": str(df[col].dtype),
                "Unique Values": int(df[col].nunique(dropna=True)),
                "Missing Values (Raw)": raw_missing,
                "Missing % (Raw)": col_missing_pct,
                "Sample Value": str(df[col].dropna().iloc[0]) if not df[col].dropna().empty else "N/A",
            }
        )

    numerical_stats: List[Dict[str, Any]] = []
    for col in num_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        numerical_stats.append(
            {
                "Column": col,
                "Count": int(s.count()),
                "Sum": round(float(s.sum()), 2),
                "Mean": round(float(s.mean()), 2),
                "Median": round(float(s.median()), 2),
                "Std Dev": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 2),
                "Min": round(float(s.min()), 2),
                "25%": round(float(s.quantile(0.25)), 2),
                "75%": round(float(s.quantile(0.75)), 2),
                "Max": round(float(s.max()), 2),
            }
        )

    categorical_distributions: Dict[str, List[Dict[str, Any]]] = {}
    for col in cat_cols:
        vc = df[col].astype(str).value_counts(dropna=False).head(10)
        dist_rows = []
        for cat_val, cnt in vc.items():
            dist_rows.append(
                {
                    "Category": str(cat_val),
                    "Count": int(cnt),
                    "Share %": round((int(cnt) / len(df)) * 100, 2) if len(df) > 0 else 0.0,
                }
            )
        categorical_distributions[col] = dist_rows

    date_ranges: Dict[str, Dict[str, Any]] = {}
    for col in date_cols:
        parsed, ok = parse_period_series(df[col])
        valid = parsed.dropna()
        if ok and not valid.empty:
            min_dt = valid.min()
            max_dt = valid.max()
            date_ranges[col] = {
                "min_date": str(min_dt.date()),
                "max_date": str(max_dt.date()),
                "span_days": int((max_dt - min_dt).days),
                "distinct_periods": int(df[col].nunique(dropna=True)),
            }
        else:
            date_ranges[col] = {
                "min_date": str(df[col].dropna().min()) if not df[col].dropna().empty else "N/A",
                "max_date": str(df[col].dropna().max()) if not df[col].dropna().empty else "N/A",
                "span_days": 0,
                "distinct_periods": int(df[col].nunique(dropna=True)),
            }

    return {
        "total_rows": total_rows,
        "total_columns": total_cols,
        "duplicate_rows": duplicate_rows,
        "duplicate_percentage": duplicate_pct,
        "missing_values": total_missing,
        "missing_percentage": missing_pct,
        "column_profiles": column_profiles,
        "numerical_stats": numerical_stats,
        "categorical_distributions": categorical_distributions,
        "date_ranges": date_ranges,
    }
