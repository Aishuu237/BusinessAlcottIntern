"""Automated tests for modules/chart_engine.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from modules.chart_engine import export_chart_to_png, generate_auto_charts, select_chart_type


def test_chart_selection_rules() -> None:
    assert select_chart_type(["month"], ["revenue"], ["region"]) == "line"
    assert select_chart_type([], ["revenue"], ["region"]) == "bar"
    assert select_chart_type([], ["revenue"], []) == "histogram"
    assert select_chart_type([], ["revenue", "profit"], ["region"], intent="distribution") == "donut"
    assert select_chart_type([], ["revenue", "profit"], [], intent="comparative") == "comparative_bar"


def test_generate_auto_charts_and_kaleido_export(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "month": ["2025-01", "2025-02", "2025-03", "2025-04"],
            "region": ["North", "South", "North", "South"],
            "revenue": [1000, 1200, 1500, 1800],
            "profit": [300, 360, 480, 600],
        }
    )
    charts = generate_auto_charts(df)
    assert len(charts) >= 4
    assert charts[0]["chart_type"] == "line"
    assert charts[0]["figure"] is not None

    out_png = tmp_path / "test_chart.png"
    ok, saved_path, err = export_chart_to_png(charts[0]["figure"], out_png, timeout_seconds=5)
    assert ok is True, err
    assert saved_path is not None and saved_path.exists() and saved_path.stat().st_size > 1000
    assert saved_path.read_bytes()[:4] == b"\x89PNG"
