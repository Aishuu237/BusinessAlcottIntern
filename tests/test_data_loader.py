"""Automated tests for modules/data_loader.py."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from modules.data_loader import DataIngestionError, get_cleaned_csv_bytes, load_dataset


def test_load_valid_sample_csv() -> None:
    sample_path = Path(__file__).resolve().parent.parent / "sample_data" / "sales_data.csv"
    loaded = load_dataset(sample_path)
    assert loaded.filename == "sales_data.csv"
    assert loaded.dimensions[0] == 96
    assert loaded.dimensions[1] == 6
    assert "month" in loaded.date_columns
    assert "revenue" in loaded.numerical_columns
    assert "region" in loaded.categorical_columns


def test_load_excel_bytes_and_imputation() -> None:
    df = pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-02-01", "2025-03-01", "2025-04-01"],
            "category": ["Software", None, "Software", "Services"],
            "amount": [100.0, None, 200.0, 300.0],
        }
    )
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    buf.seek(0)

    loaded = load_dataset(buf, filename="test_workbook.xlsx")
    # Raw dataframe must remain unmodified
    assert int(loaded.raw_df["amount"].isna().sum()) == 1
    assert int(loaded.raw_df["category"].isna().sum()) == 1
    # Cleaned dataframe imputes numerical median (200.0) and categorical mode ('Software')
    assert int(loaded.cleaned_df["amount"].isna().sum()) == 0
    assert float(loaded.cleaned_df.loc[1, "amount"]) == 200.0
    assert loaded.cleaned_df.loc[1, "category"] == "Software"

    csv_bytes = get_cleaned_csv_bytes(loaded.cleaned_df)
    assert b"Software" in csv_bytes


def test_reject_empty_csv() -> None:
    with pytest.raises(DataIngestionError, match="empty"):
        load_dataset(b"", filename="empty.csv")


def test_reject_unsupported_extension() -> None:
    with pytest.raises(DataIngestionError, match="Unsupported file type"):
        load_dataset(b"col1,col2\n1,2\n", filename="data.json")


def test_reject_no_numeric_columns() -> None:
    csv_data = b"name,city\nAlice,NYC\nBob,LA\n"
    with pytest.raises(DataIngestionError, match="numerical column"):
        load_dataset(csv_data, filename="text_only.csv")


def test_reject_oversized_file() -> None:
    csv_data = b"a,b\n1,2\n"
    with pytest.raises(DataIngestionError, match="exceeds"):
        load_dataset(csv_data, filename="big.csv", max_size_bytes=5)
