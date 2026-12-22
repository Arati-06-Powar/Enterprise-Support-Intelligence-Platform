"""Authentication endpoints with brute-force rate limiting and audit logging."""

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, EmailStr
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.models import User
from app.database.session import get_db
from app.security.audit import extract_client_ip, record_audit_event
from app.security.dependencies import UserRole, get_current_user, require_roles
from app.security.jwt import create_access_token
from app.security.passwords import verify_password
from app.security.rate_limit import rate_limiter

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginRequest(BaseModel):
    """Credentials submitted to POST /api/auth/login."""

    email: EmailStr
    password: str


class UserOut(BaseModel):
    """Public user profile returned in auth responses (no password hash)."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    full_name: str
    role: str
    department: str
    is_active: bool


class TokenResponse(BaseModel):
    """JWT access token and authenticated user profile."""

    access_token: str
    token_type: str = "bearer"
    user: UserOut


@router.post("/login", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """Authenticate a user by email/password with brute-force lockout and audit logs."""
    normalized_email = payload.email.strip().lower()
    client_ip = extract_client_ip(request) or "unknown"
    pair_key = f"{client_ip}:{normalized_email}"
    ip_key = f"{client_ip}:*"

    if settings.rate_limit_enabled:
        pair_check = rate_limiter.check_only(
            bucket="login_fail",
            key=pair_key,
            limit=settings.login_rate_limit_max_attempts,
            window_seconds=settings.login_rate_limit_window_seconds,
        )
        ip_check = rate_limiter.check_only(
            bucket="login_fail_ip",
            key=ip_key,
            limit=settings.login_rate_limit_max_attempts * 3,
            window_seconds=settings.login_rate_limit_window_seconds,
        )
        blocked = pair_check if not pair_check.allowed else (ip_check if not ip_check.allowed else None)
        if blocked is not None:
            record_audit_event(
                db,
                action="rate_limit.hit",
                resource_type="endpoint",
                resource_id="/api/auth/login",
                status="rate_limited",
                ip=client_ip,
                metadata={"retry_after_seconds": blocked.retry_after_seconds},
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed login attempts. Please try again later.",
                headers={"Retry-After": str(blocked.retry_after_seconds)},
            )

    user = db.scalar(select(User).where(User.email == normalized_email))
    if user is None or not user.is_active or not verify_password(payload.password, user.hashed_password):
        if settings.rate_limit_enabled:
            rate_limiter.record_event(
                bucket="login_fail",
                key=pair_key,
                window_seconds=settings.login_rate_limit_window_seconds,
            )
            rate_limiter.record_event(
                bucket="login_fail_ip",
                key=ip_key,
                window_seconds=settings.login_rate_limit_window_seconds,
            )
        record_audit_event(
            db,
            action="auth.login",
            resource_type="user",
            resource_id=str(user.id) if user else None,
            user_id=user.id if user else None,
            status="failure",
            ip=client_ip,
            metadata={"reason": "invalid_credentials"},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if settings.rate_limit_enabled:
        rate_limiter.reset_key(bucket="login_fail", key=pair_key)

    token = create_access_token(
        subject=str(user.id),
        role=user.role,
        settings=settings,
    )
    record_audit_event(
        db,
        action="auth.login",
        resource_type="user",
        resource_id=str(user.id),
        user_id=user.id,
        status="success",
        ip=client_ip,
        metadata={"role": user.role},
    )
    return TokenResponse(
        access_token=token,
        user=UserOut.model_validate(user),
    )


@router.get("/me", response_model=UserOut)
def read_current_user(current_user: User = Depends(get_current_user)) -> UserOut:
    """Return the currently authenticated user's profile."""
    return UserOut.model_validate(current_user)


@router.get("/admin-only")
def admin_only_check(
    current_user: User = Depends(require_roles(UserRole.ADMIN)),
) -> dict[str, str]:
    """Protected sample route accessible only to users with the admin role."""
    return {"status": "ok", "role": current_user.role, "email": current_user.email}
