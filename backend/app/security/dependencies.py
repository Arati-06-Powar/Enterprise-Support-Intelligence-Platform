"""FastAPI authentication and role-based access control dependencies."""

import uuid
from collections.abc import Callable
from enum import StrEnum

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.models import User
from app.database.session import get_db
from app.security.jwt import decode_access_token


class UserRole(StrEnum):
    """Supported RBAC user roles across the platform."""

    EMPLOYEE = "employee"
    SUPPORT_AGENT = "support_agent"
    HR = "hr"
    ADMIN = "admin"


bearer_scheme = HTTPBearer(auto_error=False)


def _unauthorized_exception(detail: str = "Not authenticated") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User:
    """Validate Bearer JWT token and load the active User from PostgreSQL."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized_exception("Missing bearer token")

    try:
        payload = decode_access_token(credentials.credentials, settings)
        user_id = uuid.UUID(str(payload["sub"]))
    except (ValueError, KeyError) as exc:
        raise _unauthorized_exception("Invalid or expired token") from exc

    user = db.scalar(select(User).where(User.id == user_id))
    if user is None or not user.is_active:
        raise _unauthorized_exception("User not found or inactive")

    return user


def require_roles(*allowed_roles: UserRole | str) -> Callable[[User], User]:
    """Build a dependency enforcing that the authenticated user has one of allowed_roles."""
    allowed = {str(role) for role in allowed_roles}

    def _role_checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient role permissions",
            )
        return current_user

    return _role_checker
