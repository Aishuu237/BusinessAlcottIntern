"""Audit and GenAI logging utilities writing structured records to CSV logs."""

from __future__ import annotations

import csv
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from config.settings import AUDIT_LOG_PATH, GENAI_LOG_PATH, LOGS_DIR

_LOG_LOCK = threading.Lock()

AUDIT_COLUMNS = [
    "report_id",
    "timestamp",
    "user",
    "role",
    "dataset_filename",
    "action",
    "report_status",
    "generation_duration",
    "error_message",
]

GENAI_COLUMNS = [
    "report_id",
    "timestamp",
    "prompt_category",
    "model_name",
    "generation_status",
    "token_usage",
    "ai_output",
    "error_details",
]


def _ensure_log_file(path: Path, columns: List[str]) -> None:
    """Create the CSV log file with header row if missing or empty."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()


def _sanitize_text(value: Any, max_len: int = 1200) -> str:
    """Strip newlines and redact accidental secret patterns before logging."""
    if value is None:
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    if "sk-" in text:
        # Redact potential OpenAI API keys if ever present in an exception string
        tokens = text.split()
        text = " ".join("[REDACTED_KEY]" if t.startswith("sk-") else t for t in tokens)
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def log_audit_event(
    report_id: str,
    user: str,
    role: str,
    dataset_filename: str,
    action: str,
    report_status: str,
    generation_duration: float = 0.0,
    error_message: str = "",
    log_path: Path = AUDIT_LOG_PATH,
) -> None:
    """Append an audit trail entry to logs/audit_log.csv."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    row = {
        "report_id": _sanitize_text(report_id, 64),
        "timestamp": timestamp,
        "user": _sanitize_text(user, 100),
        "role": _sanitize_text(role, 50),
        "dataset_filename": _sanitize_text(dataset_filename, 200),
        "action": _sanitize_text(action, 100),
        "report_status": _sanitize_text(report_status, 50),
        "generation_duration": f"{float(generation_duration):.3f}",
        "error_message": _sanitize_text(error_message, 500),
    }
    with _LOG_LOCK:
        _ensure_log_file(log_path, AUDIT_COLUMNS)
        with log_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=AUDIT_COLUMNS)
            writer.writerow(row)


def log_genai_event(
    report_id: str,
    prompt_category: str,
    model_name: str,
    generation_status: str,
    token_usage: Any = "",
    ai_output: str = "",
    error_details: str = "",
    log_path: Path = GENAI_LOG_PATH,
) -> None:
    """Append a Generative AI call/fallback entry to logs/genai_log.csv."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    row = {
        "report_id": _sanitize_text(report_id, 64),
        "timestamp": timestamp,
        "prompt_category": _sanitize_text(prompt_category, 80),
        "model_name": _sanitize_text(model_name, 80),
        "generation_status": _sanitize_text(generation_status, 50),
        "token_usage": _sanitize_text(token_usage, 80),
        "ai_output": _sanitize_text(ai_output, 1500),
        "error_details": _sanitize_text(error_details, 500),
    }
    with _LOG_LOCK:
        _ensure_log_file(log_path, GENAI_COLUMNS)
        with log_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=GENAI_COLUMNS)
            writer.writerow(row)


def read_audit_logs(log_path: Path = AUDIT_LOG_PATH) -> pd.DataFrame:
    """Read audit_log.csv safely as a DataFrame (newest first)."""
    _ensure_log_file(log_path, AUDIT_COLUMNS)
    try:
        df = pd.read_csv(log_path)
        if not df.empty:
            return df.iloc[::-1].reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame(columns=AUDIT_COLUMNS)


def read_genai_logs(log_path: Path = GENAI_LOG_PATH) -> pd.DataFrame:
    """Read genai_log.csv safely as a DataFrame (newest first)."""
    _ensure_log_file(log_path, GENAI_COLUMNS)
    try:
        df = pd.read_csv(log_path)
        if not df.empty:
            return df.iloc[::-1].reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame(columns=GENAI_COLUMNS)
