import hmac
import logging
from dataclasses import dataclass

from fastapi import Header

from app.core.config import settings
from app.core.errors import AuthenticationError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AuthContext:
    user_id: str
    groups: list[str]
    role: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def require_auth(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> AuthContext:
    if not x_api_key:
        logger.warning("auth_failed", extra={"event": "auth_failed", "reason": "missing_api_key"})
        raise AuthenticationError("Missing X-API-Key header")

    provided = x_api_key.encode("utf-8")

    admin_keys = _parse_admin_keys(settings.admin_api_keys_str)
    is_admin = False
    for key in admin_keys:
        if hmac.compare_digest(provided, key.encode("utf-8")):
            is_admin = True
    if is_admin:
        return AuthContext(user_id="admin", groups=["admin"], role="admin")

    matched_user: AuthContext | None = None
    for key, user in _parse_user_keys(settings.user_api_keys_str).items():
        if hmac.compare_digest(provided, key.encode("utf-8")):
            matched_user = user
    if matched_user is not None:
        return matched_user

    logger.warning("auth_failed", extra={"event": "auth_failed", "reason": "invalid_api_key"})
    raise AuthenticationError("Invalid API key")


def _parse_admin_keys(raw: str) -> set[str]:
    return {key.strip() for key in raw.split(",") if key.strip()}


def _parse_user_keys(raw: str) -> dict[str, AuthContext]:
    users: dict[str, AuthContext] = {}
    for entry in raw.split(";"):
        if not entry.strip():
            continue
        parts = [part.strip() for part in entry.split(":", 2)]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            continue
        groups = [group.strip() for group in parts[2].split(",") if group.strip()] if len(parts) == 3 else []
        users[parts[0]] = AuthContext(user_id=parts[1], groups=groups, role="user")
    return users
