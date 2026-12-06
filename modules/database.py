"""SQLite persistence layer for users, report history, and application settings."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from config.prompts import DEFAULT_PROMPTS
from config.settings import DB_PATH, DEFAULT_CHART_PALETTE, OPENAI_MODEL


def hash_password(password: str, salt: Optional[str] = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random salt."""
    if not password:
        raise ValueError("Password cannot be empty.")
    salt_hex = salt or secrets.token_hex(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_hex.encode("utf-8"),
        120_000,
    ).hex()
    return f"{salt_hex}${derived}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 salt$hash string."""
    if not password or not stored_hash or "$" not in stored_hash:
        return False
    try:
        salt_hex, expected_hex = stored_hash.split("$", 1)
        candidate = hash_password(password, salt=salt_hex).split("$", 1)[1]
        return hmac.compare_digest(candidate, expected_hex)
    except Exception:
        return False


class DatabaseManager:
    """Thread-safe SQLite manager with retry logic for database lock resilience."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield a SQLite connection with retry on transient lock errors."""
        last_err: Optional[Exception] = None
        conn: Optional[sqlite3.Connection] = None
        for attempt in range(4):
            try:
                conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA foreign_keys=ON;")
                break
            except sqlite3.OperationalError as exc:
                last_err = exc
                if "locked" in str(exc).lower() and attempt < 3:
                    time.sleep(0.15 * (attempt + 1))
                    continue
                raise
        if conn is None:
            raise sqlite3.OperationalError(f"Unable to open database: {last_err}")

        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create required tables and seed demo accounts and default settings."""
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('Analyst', 'Manager', 'Admin')),
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    report_id TEXT PRIMARY KEY,
                    dataset_filename TEXT NOT NULL,
                    report_title TEXT NOT NULL,
                    report_subtitle TEXT,
                    generation_date TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    user_role TEXT NOT NULL,
                    report_status TEXT NOT NULL,
                    pdf_file_path TEXT,
                    summary TEXT,
                    generation_duration REAL NOT NULL DEFAULT 0.0,
                    metadata_json TEXT
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    updated_by TEXT NOT NULL
                );
                """
            )

        self._seed_default_users()
        self._seed_default_settings()

    def _seed_default_users(self) -> None:
        """Seed prototype demo users if they do not already exist."""
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        demo_users = [
            ("analyst", "Alex Rivera (Analyst)", "Analyst@123", "Analyst"),
            ("manager", "Morgan Chen (Manager)", "Manager@123", "Manager"),
            ("admin", "Jordan Patel (Admin)", "Admin@123", "Admin"),
        ]
        with self._connection() as conn:
            for username, full_name, password, role in demo_users:
                existing = conn.execute(
                    "SELECT id FROM users WHERE username = ?", (username,)
                ).fetchone()
                if not existing:
                    conn.execute(
                        """
                        INSERT INTO users (username, full_name, password_hash, role, is_active, created_at)
                        VALUES (?, ?, ?, ?, 1, ?)
                        """,
                        (username, full_name, hash_password(password), role, now),
                    )

    def _seed_default_settings(self) -> None:
        """Seed default prompt templates, chart palette, and model setting if absent."""
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        defaults = {
            "chart_palette": json.dumps(DEFAULT_CHART_PALETTE),
            "openai_model": json.dumps(OPENAI_MODEL),
            "prompt_templates": json.dumps(DEFAULT_PROMPTS),
        }
        with self._connection() as conn:
            for key, value in defaults.items():
                existing = conn.execute(
                    "SELECT key FROM app_settings WHERE key = ?", (key,)
                ).fetchone()
                if not existing:
                    conn.execute(
                        """
                        INSERT INTO app_settings (key, value, updated_at, updated_by)
                        VALUES (?, ?, ?, ?)
                        """,
                        (key, value, now, "system"),
                    )

    # --- User Management ---
    def get_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        """Retrieve a user record by username."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT id, username, full_name, password_hash, role, is_active, created_at FROM users WHERE username = ?",
                (username.strip().lower(),),
            ).fetchone()
            return dict(row) if row else None

    def get_all_users(self) -> List[Dict[str, Any]]:
        """Return all users without password hashes."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT id, username, full_name, role, is_active, created_at FROM users ORDER BY id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def update_user_role(self, username: str, new_role: str) -> bool:
        """Update a user's role."""
        if new_role not in {"Analyst", "Manager", "Admin"}:
            raise ValueError(f"Invalid role: {new_role}")
        with self._connection() as conn:
            cur = conn.execute(
                "UPDATE users SET role = ? WHERE username = ?",
                (new_role, username),
            )
            return cur.rowcount > 0

    def toggle_user_active(self, username: str, is_active: bool) -> bool:
        """Activate or deactivate a user account."""
        with self._connection() as conn:
            cur = conn.execute(
                "UPDATE users SET is_active = ? WHERE username = ?",
                (1 if is_active else 0, username),
            )
            return cur.rowcount > 0

    # --- Report History ---
    def save_report(
        self,
        report_id: str,
        dataset_filename: str,
        report_title: str,
        report_subtitle: str,
        generation_date: str,
        created_by: str,
        user_role: str,
        report_status: str,
        pdf_file_path: str,
        summary: str,
        generation_duration: float,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Insert or update a generated report entry."""
        meta_str = json.dumps(metadata or {}, default=str)
        with self._connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO reports (
                    report_id, dataset_filename, report_title, report_subtitle,
                    generation_date, created_by, user_role, report_status,
                    pdf_file_path, summary, generation_duration, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_id,
                    dataset_filename,
                    report_title,
                    report_subtitle,
                    generation_date,
                    created_by,
                    user_role,
                    report_status,
                    pdf_file_path,
                    summary,
                    float(generation_duration),
                    meta_str,
                ),
            )

    def get_reports(
        self,
        search_query: str = "",
        filename_filter: str = "",
        start_date: str = "",
        end_date: str = "",
        created_by_only: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query stored reports with optional filters."""
        clauses = ["1=1"]
        params: List[Any] = []

        if created_by_only:
            clauses.append("created_by = ?")
            params.append(created_by_only)
        if filename_filter and filename_filter != "All":
            clauses.append("dataset_filename = ?")
            params.append(filename_filter)
        if start_date:
            clauses.append("substr(generation_date, 1, 10) >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("substr(generation_date, 1, 10) <= ?")
            params.append(end_date)
        if search_query.strip():
            like_q = f"%{search_query.strip()}%"
            clauses.append(
                "(report_id LIKE ? OR report_title LIKE ? OR report_subtitle LIKE ? OR dataset_filename LIKE ? OR summary LIKE ?)"
            )
            params.extend([like_q, like_q, like_q, like_q, like_q])

        sql = f"SELECT * FROM reports WHERE {' AND '.join(clauses)} ORDER BY generation_date DESC"
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def get_report_by_id(self, report_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single report record by ID."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM reports WHERE report_id = ?", (report_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_report_stats(self, created_by_only: Optional[str] = None) -> Dict[str, Any]:
        """Return total report count and latest report status."""
        with self._connection() as conn:
            if created_by_only:
                count_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM reports WHERE created_by = ?",
                    (created_by_only,),
                ).fetchone()
                latest_row = conn.execute(
                    "SELECT report_id, report_status, generation_date, report_title FROM reports WHERE created_by = ? ORDER BY generation_date DESC LIMIT 1",
                    (created_by_only,),
                ).fetchone()
            else:
                count_row = conn.execute("SELECT COUNT(*) AS cnt FROM reports").fetchone()
                latest_row = conn.execute(
                    "SELECT report_id, report_status, generation_date, report_title FROM reports ORDER BY generation_date DESC LIMIT 1"
                ).fetchone()

        return {
            "count": int(count_row["cnt"]) if count_row else 0,
            "latest_status": latest_row["report_status"] if latest_row else "No Reports Yet",
            "latest_title": latest_row["report_title"] if latest_row else "",
            "latest_date": latest_row["generation_date"] if latest_row else "",
        }

    def delete_report(self, report_id: str) -> bool:
        """Delete a report record by ID."""
        with self._connection() as conn:
            cur = conn.execute("DELETE FROM reports WHERE report_id = ?", (report_id,))
            return cur.rowcount > 0

    def delete_all_reports(self) -> int:
        """Delete all report records (used by Admin cleanup)."""
        with self._connection() as conn:
            cur = conn.execute("DELETE FROM reports")
            return cur.rowcount

    # --- Settings ---
    def get_setting(self, key: str, default: Any = None) -> Any:
        """Retrieve a JSON-decoded setting value."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT value FROM app_settings WHERE key = ?", (key,)
            ).fetchone()
            if not row:
                return default
            try:
                return json.loads(row["value"])
            except Exception:
                return row["value"]

    def set_setting(self, key: str, value: Any, updated_by: str = "admin") -> None:
        """Persist a JSON-encoded setting value."""
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        serialized = json.dumps(value)
        with self._connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO app_settings (key, value, updated_at, updated_by)
                VALUES (?, ?, ?, ?)
                """,
                (key, serialized, now, updated_by),
            )
