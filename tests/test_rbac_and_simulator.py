"""Automated tests for RBAC authorization, SQLite database, and What-If Simulator."""

from __future__ import annotations

from pathlib import Path

import pytest

from modules.auth import AuthManager
from modules.database import DatabaseManager
from modules.simulator import project_value, run_what_if_simulation


def test_rbac_enforcement_across_roles(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "test_rbac.db")
    auth = AuthManager(db)

    analyst = auth.authenticate("analyst", "Analyst@123")
    manager = auth.authenticate("manager", "Manager@123")
    admin = auth.authenticate("admin", "Admin@123")

    assert analyst is not None and analyst.role == "Analyst"
    assert manager is not None and manager.role == "Manager"
    assert admin is not None and admin.role == "Admin"
    assert auth.authenticate("analyst", "WrongPass") is None

    # Analyst permissions
    AuthManager.require_permission(analyst, "upload_data")
    AuthManager.require_permission(analyst, "generate_report")
    with pytest.raises(PermissionError):
        AuthManager.require_permission(analyst, "manage_roles")

    # Manager cannot upload datasets or modify system config
    AuthManager.require_permission(manager, "view_all_reports")
    with pytest.raises(PermissionError):
        AuthManager.require_permission(manager, "upload_data")
    with pytest.raises(PermissionError):
        AuthManager.require_permission(manager, "manage_settings")

    # Admin has full permissions
    AuthManager.require_permission(admin, "manage_roles")
    AuthManager.require_permission(admin, "view_audit_logs")
    AuthManager.require_permission(admin, "clear_old_reports")

    # Report ownership visibility check
    assert AuthManager.can_view_report(analyst, "analyst") is True
    assert AuthManager.can_view_report(analyst, "admin") is False
    assert AuthManager.can_view_report(manager, "analyst") is True


def test_what_if_simulator_projection_formula() -> None:
    # 1,000,000 with +10% growth -> 1,100,000
    assert project_value(1_000_000.0, 10.0) == 1_100_000.0

    sim = run_what_if_simulation(
        current_primary=1_000_000.0,
        current_expense=400_000.0,
        current_budget=450_000.0,
        primary_growth_pct=10.0,
        expense_reduction_pct=5.0,
        budget_change_pct=0.0,
        current_profit=600_000.0,
    )
    assert sim["is_projection"] is True
    rows = {r["Metric"]: r for r in sim["rows"]}
    assert rows["Primary Revenue / Output"]["Projected (Simulated)"] == 1_100_000.0
    assert rows["Primary Revenue / Output"]["Difference"] == 100_000.0
    assert rows["Operating Expenses / Spend"]["Projected (Simulated)"] == 380_000.0
    assert rows["Projected Net Profit (Simulated)"]["Projected (Simulated)"] == 720_000.0
