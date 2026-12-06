"""Role-Based Access Control (RBAC) and prototype local authentication.

Security Notice:
    This local SQLite + PBKDF2-HMAC-SHA256 authentication module is intended
    for prototype and demonstration workflows. Production enterprise deployment
    requires hardened authentication (OAuth2/OIDC SSO, MFA, HTTPS/TLS, rate
    limiting, session token rotation, and centralized secrets management).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Optional, Set

from modules.database import DatabaseManager, verify_password

ROLE_PERMISSIONS: Dict[str, FrozenSet[str]] = {
    "Analyst": frozenset(
        {
            "view_dashboard",
            "upload_data",
            "preview_data",
            "analyze_data",
            "generate_report",
            "view_own_reports",
            "download_own_reports",
            "use_simulator",
        }
    ),
    "Manager": frozenset(
        {
            "view_dashboard",
            "view_all_reports",
            "download_all_reports",
            "view_insights",
            "use_simulator",
        }
    ),
    "Admin": frozenset(
        {
            "view_dashboard",
            "upload_data",
            "preview_data",
            "analyze_data",
            "generate_report",
            "view_own_reports",
            "download_own_reports",
            "view_all_reports",
            "download_all_reports",
            "view_insights",
            "use_simulator",
            "manage_roles",
            "view_audit_logs",
            "manage_prompts",
            "configure_colors",
            "manage_settings",
            "clear_old_reports",
        }
    ),
}

DEMO_ACCOUNTS_INFO = [
    {"username": "analyst", "role": "Analyst", "password_hint": "Analyst@123"},
    {"username": "manager", "role": "Manager", "password_hint": "Manager@123"},
    {"username": "admin", "role": "Admin", "password_hint": "Admin@123"},
]


@dataclass(frozen=True)
class AuthenticatedUser:
    """Represents the authenticated session principal."""

    username: str
    full_name: str
    role: str


class AuthManager:
    """Authenticates users and enforces server-side RBAC checks."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def authenticate(self, username: str, password: str) -> Optional[AuthenticatedUser]:
        """Verify credentials against SQLite hashed passwords."""
        if not username or not password:
            return None
        record = self.db.get_user_by_username(username)
        if not record or not record.get("is_active"):
            return None
        if not verify_password(password, record["password_hash"]):
            return None
        return AuthenticatedUser(
            username=record["username"],
            full_name=record["full_name"],
            role=record["role"],
        )

    @staticmethod
    def get_permissions(role: str) -> Set[str]:
        """Return the set of granted permission keys for a role."""
        return set(ROLE_PERMISSIONS.get(role, frozenset()))

    @staticmethod
    def has_permission(user: Optional[AuthenticatedUser], permission: str) -> bool:
        """Return True if the authenticated user holds the given permission."""
        if user is None:
            return False
        return permission in ROLE_PERMISSIONS.get(user.role, frozenset())

    @classmethod
    def require_permission(
        cls, user: Optional[AuthenticatedUser], permission: str
    ) -> None:
        """Enforce permission server-side before executing any restricted action."""
        if user is None:
            raise PermissionError("Authentication required to perform this action.")
        if not cls.has_permission(user, permission):
            raise PermissionError(
                f"Access denied: role '{user.role}' does not have '{permission}' permission."
            )

    @classmethod
    def can_view_report(
        cls, user: Optional[AuthenticatedUser], report_owner: str
    ) -> bool:
        """Check whether a user is authorized to view/download a specific report."""
        if user is None:
            return False
        if cls.has_permission(user, "view_all_reports"):
            return True
        if cls.has_permission(user, "view_own_reports") and user.username == report_owner:
            return True
        return False
