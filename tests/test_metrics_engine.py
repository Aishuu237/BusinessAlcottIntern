"""Automated tests for modules/metrics_engine.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from modules.metrics_engine import calculate_growth_rate, compute_metrics, extract_dashboard_kpis


def test_growth_rate_formula_and_zero_division() -> None:
    # ((110 - 100) / 100) * 100 = 10.0%
    assert calculate_growth_rate(110.0, 100.0) == 10.0
    assert calculate_growth_rate(75.0, 100.0) == -25.0
    assert calculate_growth_rate(100.0, 0.0) is None


def test_compute_metrics_exact_calculations() -> None:
    df = pd.DataFrame(
        {
            "month": ["2025-01", "2025-02", "2025-03", "2025-04"],
            "segment": ["Alpha", "Alpha", "Beta", "Beta"],
            "metric_x": [100.0, 200.0, 300.0, 600.0],
        }
    )
    metrics = compute_metrics(df)
    m = metrics["numerical_metrics"]["metric_x"]

    assert m["total"] == 1200.0
    assert m["average"] == 300.0
    assert m["median"] == 250.0
    assert m["min"] == 100.0
    assert m["max"] == 600.0
    assert m["period_over_period_growth"] == 100.0  # (600 - 300) / 300 * 100
    assert m["trend_direction"] == "Upward"

    cat = metrics["categorical_metrics"]["segment"]
    assert cat["unique_categories"] == 2
    assert cat["aggregated_by_category"]["metric_x"][0]["category"] == "Beta"
    assert cat["aggregated_by_category"]["metric_x"][0]["sum"] == 900.0


def test_sample_sales_data_integrity() -> None:
    sample_path = Path(__file__).resolve().parent.parent / "sample_data" / "sales_data.csv"
    df = pd.read_csv(sample_path)
    metrics = compute_metrics(df)
    kpis = extract_dashboard_kpis(metrics)

    assert metrics["numerical_metrics"]["revenue"]["total"] == pytest.approx(float(df["revenue"].sum()), rel=1e-4)
    assert metrics["numerical_metrics"]["profit"]["total"] == pytest.approx(float(df["profit"].sum()), rel=1e-4)
    assert kpis["total_revenue"]["value"] == pytest.approx(float(df["revenue"].sum()), rel=1e-4)
    assert metrics["time_series_metrics"]["month"]["granularity"] == "Monthly"
