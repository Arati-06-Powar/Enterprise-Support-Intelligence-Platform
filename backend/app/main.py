"""FastAPI application entrypoint with security hardening middleware."""

import logging
import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.admin import router as admin_router
from app.api.approvals import router as approvals_router
from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.feedback import router as feedback_router
from app.api.health import router as health_router
from app.api.search import router as search_router
from app.api.tickets import router as tickets_router
from app.config import Settings, get_settings, validate_runtime_security
from app.database.session import get_engine, get_session_factory
from app.security.audit import extract_client_ip, record_audit_event
from app.security.jwt import decode_access_token

logger = logging.getLogger(__name__)


def _extract_user_id_best_effort(request: Request, settings: Settings) -> uuid.UUID | None:
    """Decode Bearer JWT subject if present and valid; never raise on bad tokens."""
    auth_header = request.headers.get("authorization") or ""
    if not auth_header.lower().startswith("bearer "):
        return None
    token = auth_header.split(" ", 1)[1].strip()
    if not token:
        return None
    try:
        payload = decode_access_token(token, settings)
        sub = payload.get("sub")
        return uuid.UUID(str(sub)) if sub else None
    except Exception:
        return None


def _audit_access_denied(
    request: Request,
    status_code: int,
    detail: object,
    settings: Settings,
) -> None:
    """Record 401/403 access-denied audit rows outside routes that already log specific denials."""
    path = request.url.path
    # /api/auth/login logs invalid password failures as auth.login; self-approve logs explicitly.
    if status_code == 401 and path == "/api/auth/login":
        return
    if status_code == 403 and isinstance(detail, str) and detail.startswith("Self-approval is forbidden"):
        return

    try:
        session_local = get_session_factory(get_engine(settings.database_url))
        with session_local() as db:
            record_audit_event(
                db,
                action="auth.access_denied",
                resource_type="endpoint",
                resource_id=path,
                status=f"http_{status_code}",
                user_id=_extract_user_id_best_effort(request, settings),
                ip=extract_client_ip(request),
                metadata={"method": request.method, "status_code": status_code},
            )
    except Exception:
        logger.debug("Skipping access-denied audit log due to database error", exc_info=True)


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = get_settings()
    validate_runtime_security(settings)

    app = FastAPI(
        title=settings.app_name,
        version="0.3.0",
        description="Agentic RAG and ticket automation backend.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def security_headers_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy",
            "geolocation=(), microphone=(), camera=()",
        )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        if exc.status_code in (401, 403):
            _audit_access_denied(request, exc.status_code, exc.detail, settings)
        headers = dict(exc.headers) if exc.headers else None
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=headers,
        )

    @app.exception_handler(HTTPException)
    async def fastapi_http_exception_handler(
        request: Request,
        exc: HTTPException,
    ) -> JSONResponse:
        return await http_exception_handler(request, exc)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(documents_router)
    app.include_router(search_router)
    app.include_router(chat_router)
    app.include_router(tickets_router)
    app.include_router(approvals_router)
    app.include_router(feedback_router)
    app.include_router(admin_router)
    return app


app = create_app()
