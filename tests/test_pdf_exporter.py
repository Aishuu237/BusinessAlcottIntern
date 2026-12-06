"""Automated tests for modules/pdf_exporter.py and AI fallback workflow."""

from __future__ import annotations

from pathlib import Path

from modules.ai_report_generator import AIReportGenerator
from modules.data_loader import load_dataset
from modules.data_profiler import profile_dataset
from modules.metrics_engine import compute_metrics
from modules.pdf_exporter import export_report_to_pdf
from modules.report_layout import ReportDocumentData, build_conclusion_text


def test_pdf_export_end_to_end_without_api_key(tmp_path: Path, monkeypatch) -> None:
    # Force fallback mode cleanly by clearing OPENAI_API_KEY in test environment
    monkeypatch.setenv("OPENAI_API_KEY", "")

    sample_path = Path(__file__).resolve().parent.parent / "sample_data" / "finance_data.csv"
    loaded = load_dataset(sample_path)
    profile = profile_dataset(loaded.cleaned_df, loaded.date_columns, loaded.numerical_columns, loaded.categorical_columns, loaded.raw_df)
    metrics = compute_metrics(loaded.cleaned_df, loaded.date_columns, loaded.numerical_columns, loaded.categorical_columns)

    ai_gen = AIReportGenerator()
    summary = ai_gen.generate_executive_summary(metrics, profile, loaded.filename, report_id="TEST01")
    insights = ai_gen.generate_key_insights(metrics, profile, loaded.filename, report_id="TEST01")
    recs = ai_gen.generate_recommendations(insights.content, metrics, profile, loaded.filename, report_id="TEST01")
    title_res = ai_gen.generate_report_title_subtitle(metrics, profile, loaded.filename, report_id="TEST01")

    assert summary.mode == "fallback"
    assert len(insights.content) >= 3
    assert len(recs.content) == 3

    report = ReportDocumentData(
        report_id="TEST_PDF_001",
        dataset_name=loaded.filename,
        generated_date="2026-12-05 20:00 UTC",
        generated_by="Automated Test",
        user_role="Analyst",
        title=title_res.content["title"],
        subtitle=title_res.content["subtitle"],
        executive_summary=summary.content,
        narrative_mode="fallback",
        model_name=summary.model_name,
        profile=profile,
        metrics=metrics,
        insights=insights.content,
        recommendations=recs.content,
        chart_specs=[],
        chart_image_paths=[],
        conclusion=build_conclusion_text(loaded.filename, metrics, recs.content, "fallback"),
    )

    pdf_path = export_report_to_pdf(report, output_dir=tmp_path)
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 2000
    assert pdf_path.read_bytes()[:4] == b"%PDF"
