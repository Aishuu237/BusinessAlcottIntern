"""Data ingestion, validation, type detection, and non-destructive cleaning."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from config.settings import ALLOWED_EXTENSIONS, MAX_FILE_SIZE_BYTES, MAX_FILE_SIZE_MB

_QUARTER_RE = re.compile(r"^(\d{4})[-/\s]?Q([1-4])$", re.IGNORECASE)
_YEAR_MONTH_RE = re.compile(r"^(\d{4})[-/](\d{1,2})$")
_DATE_NAME_HINTS = ("date", "month", "quarter", "week", "period", "year", "time", "day")


class DataIngestionError(ValueError):
    """Raised when an uploaded or selected dataset fails validation."""


@dataclass
class LoadedDataset:
    """Container holding raw and cleaned datasets plus structural metadata."""

    filename: str
    file_size_bytes: int
    raw_df: pd.DataFrame
    cleaned_df: pd.DataFrame
    dimensions: Tuple[int, int]
    date_columns: List[str]
    numerical_columns: List[str]
    categorical_columns: List[str]
    column_info: List[Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)


def parse_period_series(series: pd.Series) -> Tuple[pd.Series, bool]:
    """Attempt to parse a Series into pandas datetime without false positives on plain numbers."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series, True

    if pd.api.types.is_numeric_dtype(series):
        return pd.Series(pd.NaT, index=series.index), False

    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return pd.Series(pd.NaT, index=series.index), False

    sample = non_null.head(50)

    # Check YYYY-Qn quarter format (e.g. 2024-Q1)
    if sample.apply(lambda v: bool(_QUARTER_RE.match(v))).mean() >= 0.8:
        def _q_to_dt(val: Any) -> pd.Timestamp:
            if pd.isna(val):
                return pd.NaT
            m = _QUARTER_RE.match(str(val).strip())
            if not m:
                return pd.NaT
            year, q = int(m.group(1)), int(m.group(2))
            month = (q - 1) * 3 + 1
            return pd.Timestamp(year=year, month=month, day=1)

        parsed = series.apply(_q_to_dt)
        return parsed, parsed.notna().mean() >= 0.8

    # Check YYYY-MM format (e.g. 2025-01)
    if sample.apply(lambda v: bool(_YEAR_MONTH_RE.match(v))).mean() >= 0.8:
        parsed = pd.to_datetime(series.astype(str).str.strip(), format="%Y-%m", errors="coerce")
        if parsed.notna().mean() < 0.8:
            parsed = pd.to_datetime(series.astype(str).str.strip(), errors="coerce")
        return parsed, parsed.notna().mean() >= 0.8

    # General date string parsing (require at least one separator like - / or month name)
    has_date_chars = sample.apply(
        lambda v: any(ch in v for ch in ("-", "/", ",")) or any(
            m in v.lower() for m in ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
        )
    )
    if has_date_chars.mean() < 0.7:
        return pd.Series(pd.NaT, index=series.index), False

    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    is_valid = parsed.notna().mean() >= 0.8
    return parsed, is_valid


def detect_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    """Classify dataframe columns into date, numerical, and categorical lists."""
    date_cols: List[str] = []
    numerical_cols: List[str] = []
    categorical_cols: List[str] = []

    for col in df.columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            categorical_cols.append(col)
            continue

        if pd.api.types.is_datetime64_any_dtype(series):
            date_cols.append(col)
            continue

        if pd.api.types.is_numeric_dtype(series):
            # Treat pure numeric columns as numerical (even if named year unless datetime)
            numerical_cols.append(col)
            continue

        # Attempt numeric coercion for string-formatted numbers (e.g., "1,200.50")
        non_null = series.dropna().astype(str).str.strip()
        if not non_null.empty:
            _, is_date = parse_period_series(series)
            if is_date:
                date_cols.append(col)
                continue

            cleaned_num = (
                non_null.str.replace(",", "", regex=False)
                .str.replace("$", "", regex=False)
                .str.replace("₹", "", regex=False)
            )
            coerced = pd.to_numeric(cleaned_num, errors="coerce")
            if coerced.notna().mean() >= 0.85 and any(c.isdigit() for c in str(non_null.iloc[0])):
                numerical_cols.append(col)
                continue

        categorical_cols.append(col)

    return date_cols, numerical_cols, categorical_cols


def _coerce_numeric_strings(df: pd.DataFrame, numerical_cols: List[str]) -> pd.DataFrame:
    """Convert string-formatted numeric columns cleanly into numeric dtypes on a copy."""
    out = df.copy()
    for col in numerical_cols:
        if not pd.api.types.is_numeric_dtype(out[col]):
            cleaned = (
                out[col]
                .astype(str)
                .str.strip()
                .str.replace(",", "", regex=False)
                .str.replace("$", "", regex=False)
                .str.replace("₹", "", regex=False)
                .replace({"nan": np.nan, "None": np.nan, "": np.nan})
            )
            out[col] = pd.to_numeric(cleaned, errors="coerce")
    return out


def clean_dataset(
    raw_df: pd.DataFrame,
    date_cols: List[str],
    numerical_cols: List[str],
    categorical_cols: List[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """Create a cleaned copy without modifying raw_df."""
    warnings: List[str] = []
    cleaned = _coerce_numeric_strings(raw_df.copy(), numerical_cols)

    # Strip whitespace on categorical strings
    for col in categorical_cols:
        if cleaned[col].dtype == object or pd.api.types.is_string_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].apply(
                lambda x: x.strip() if isinstance(x, str) else x
            )

    # Impute missing numerical values with median
    for col in numerical_cols:
        missing_count = int(cleaned[col].isna().sum())
        if missing_count > 0:
            median_val = cleaned[col].median()
            fill_val = 0.0 if pd.isna(median_val) else float(median_val)
            cleaned[col] = cleaned[col].fillna(fill_val)
            warnings.append(
                f"Imputed {missing_count} missing value(s) in numerical column '{col}' using median ({fill_val:,.2f})."
            )

    # Impute missing categorical values with mode or 'Unknown'
    for col in categorical_cols:
        missing_count = int(cleaned[col].isna().sum())
        if missing_count > 0:
            modes = cleaned[col].dropna().mode()
            fill_val = str(modes.iloc[0]) if not modes.empty else "Unknown"
            cleaned[col] = cleaned[col].fillna(fill_val)
            warnings.append(
                f"Imputed {missing_count} missing value(s) in categorical column '{col}' using '{fill_val}'."
            )

    # Handle missing date values safely
    for col in date_cols:
        missing_count = int(cleaned[col].isna().sum())
        if missing_count > 0:
            cleaned[col] = cleaned[col].ffill().bfill()
            warnings.append(
                f"Filled {missing_count} missing value(s) in date column '{col}' via forward/backward fill."
            )

    return cleaned, warnings


def _read_raw_dataframe(
    source: Union[Path, str, bytes, io.BytesIO, Any],
    filename: str,
) -> pd.DataFrame:
    """Read CSV or Excel source safely with helpful error messages."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DataIngestionError(
            f"Unsupported file type '{ext}'. Please upload a CSV (.csv) or Excel (.xlsx, .xls) file."
        )

    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise DataIngestionError(f"File not found: {filename}")
            if path.stat().st_size == 0:
                raise DataIngestionError("The uploaded file is empty (0 bytes).")
            if ext == ".csv":
                try:
                    return pd.read_csv(path, encoding="utf-8")
                except UnicodeDecodeError:
                    return pd.read_csv(path, encoding="latin1")
            return pd.read_excel(path, engine="openpyxl" if ext == ".xlsx" else None)

        # File-like object or bytes
        if isinstance(source, bytes):
            raw_bytes = source
        else:
            if hasattr(source, "seek"):
                source.seek(0)
            raw_bytes = source.read()
            if hasattr(source, "seek"):
                source.seek(0)

        if not raw_bytes or len(raw_bytes) == 0:
            raise DataIngestionError("The uploaded file is empty (0 bytes).")

        buffer = io.BytesIO(raw_bytes)
        if ext == ".csv":
            try:
                return pd.read_csv(buffer, encoding="utf-8")
            except UnicodeDecodeError:
                buffer.seek(0)
                return pd.read_csv(buffer, encoding="latin1")
        return pd.read_excel(buffer, engine="openpyxl" if ext == ".xlsx" else None)

    except DataIngestionError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DataIngestionError("The CSV file contains no data or headers.") from exc
    except pd.errors.ParserError as exc:
        raise DataIngestionError(
            "Invalid CSV format detected. Please check delimiters and quoting in your file."
        ) from exc
    except Exception as exc:
        raise DataIngestionError(
            f"Could not parse '{filename}'. Please verify the file is a valid CSV or Excel workbook."
        ) from exc


def load_dataset(
    source: Union[Path, str, bytes, io.BytesIO, Any],
    filename: Optional[str] = None,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> LoadedDataset:
    """Ingest, validate, classify, and clean a CSV or Excel dataset."""
    resolved_name = filename or (Path(source).name if isinstance(source, (str, Path)) else getattr(source, "name", "dataset.csv"))

    # Determine file size
    if isinstance(source, (str, Path)):
        p = Path(source)
        file_size = p.stat().st_size if p.exists() else 0
    elif isinstance(source, bytes):
        file_size = len(source)
    elif hasattr(source, "size"):
        file_size = int(source.size)
    else:
        if hasattr(source, "seek"):
            source.seek(0, io.SEEK_END)
            file_size = source.tell()
            source.seek(0)
        else:
            file_size = 0

    if file_size > max_size_bytes:
        raise DataIngestionError(
            f"File size ({file_size / (1024 * 1024):.1f} MB) exceeds the maximum allowed limit of {MAX_FILE_SIZE_MB} MB."
        )

    raw_df = _read_raw_dataframe(source, resolved_name)

    if raw_df is None or raw_df.empty or len(raw_df.columns) == 0:
        raise DataIngestionError("Dataset is empty. Please upload a file with at least one row and column.")

    # Normalize column headers cleanly (strip whitespace)
    raw_df = raw_df.copy()
    raw_df.columns = [str(c).strip() for c in raw_df.columns]

    # Drop completely empty rows if any
    raw_df = raw_df.dropna(how="all").reset_index(drop=True)
    if raw_df.empty:
        raise DataIngestionError("Dataset contains only blank rows.")

    date_cols, numerical_cols, categorical_cols = detect_column_types(raw_df)

    if not numerical_cols:
        raise DataIngestionError(
            "Dataset must contain at least one numerical column for quantitative business analysis."
        )

    cleaned_df, warnings = clean_dataset(raw_df, date_cols, numerical_cols, categorical_cols)

    # Build column info table from raw_df so users see original missing percentages
    total_rows = len(raw_df)
    column_info: List[Dict[str, Any]] = []
    for col in raw_df.columns:
        if col in date_cols:
            semantic = "Date / Period"
        elif col in numerical_cols:
            semantic = "Numerical"
        else:
            semantic = "Categorical"

        missing_cnt = int(raw_df[col].isna().sum())
        missing_pct = round((missing_cnt / total_rows) * 100, 2) if total_rows > 0 else 0.0
        column_info.append(
            {
                "Column": col,
                "Detected Type": semantic,
                "Raw Dtype": str(raw_df[col].dtype),
                "Cleaned Dtype": str(cleaned_df[col].dtype),
                "Missing Values": missing_cnt,
                "Missing %": missing_pct,
                "Unique Values": int(cleaned_df[col].nunique(dropna=True)),
            }
        )

    return LoadedDataset(
        filename=resolved_name,
        file_size_bytes=file_size,
        raw_df=raw_df,
        cleaned_df=cleaned_df,
        dimensions=(len(cleaned_df), len(cleaned_df.columns)),
        date_columns=date_cols,
        numerical_columns=numerical_cols,
        categorical_columns=categorical_cols,
        column_info=column_info,
        warnings=warnings,
    )


def get_cleaned_csv_bytes(cleaned_df: pd.DataFrame) -> bytes:
    """Serialize the cleaned dataset to UTF-8 CSV bytes for download."""
    return cleaned_df.to_csv(index=False).encode("utf-8")
