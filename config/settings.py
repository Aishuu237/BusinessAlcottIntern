"""Application settings and configurable constants."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)

CONFIG_DIR = BASE_DIR / "config"
MODULES_DIR = BASE_DIR / "modules"
SAMPLE_DATA_DIR = BASE_DIR / "sample_data"
ASSETS_DIR = BASE_DIR / "assets"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_REPORTS_DIR = OUTPUT_DIR / "reports"
CACHE_DIR = OUTPUT_DIR / "cache"
LOGS_DIR = BASE_DIR / "logs"

AUDIT_LOG_PATH = LOGS_DIR / "audit_log.csv"
GENAI_LOG_PATH = LOGS_DIR / "genai_log.csv"

DB_PATH = BASE_DIR / os.getenv("DATABASE_PATH", "output/app_data.db")
LOGO_PATH = ASSETS_DIR / "logo.png"
CSS_PATH = ASSETS_DIR / "styles.css"

APP_TITLE = "AI Business Report Generation Agent"
APP_SUBTITLE = "Transform Raw Business Data into Intelligent Reports"
APP_VERSION = "1.0.0"

MAX_FILE_SIZE_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_TEMPERATURE = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))
OPENAI_TIMEOUT_SECONDS = int(os.getenv("OPENAI_TIMEOUT_SECONDS", "30"))

DEFAULT_CHART_PALETTE = [
    "#0F2942",  # Dark Navy Primary
    "#1E5B94",  # Royal Blue
    "#0D9488",  # Teal Accent
    "#3B82F6",  # Sky Blue
    "#F59E0B",  # Amber
    "#475569",  # Slate
    "#E11D48",  # Coral Red
    "#6366F1",  # Indigo
]

COLOR_PALETTE_PRESETS = {
    "Corporate Navy & Teal (Default)": DEFAULT_CHART_PALETTE,
    "Executive Slate & Cobalt": [
        "#1E293B",
        "#2563EB",
        "#0EA5E9",
        "#14B8A6",
        "#64748B",
        "#F97316",
    ],
    "Emerald & Midnight": [
        "#0B2545",
        "#059669",
        "#10B981",
        "#0284C7",
        "#334155",
        "#D97706",
    ],
}


def ensure_directories() -> None:
    """Ensure all required runtime directories exist."""
    for directory in [OUTPUT_DIR, OUTPUT_REPORTS_DIR, CACHE_DIR, LOGS_DIR, ASSETS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def get_openai_api_key() -> str:
    """Fetch OpenAI API key from environment without caching stale blanks."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    return os.getenv("OPENAI_API_KEY", "").strip()
