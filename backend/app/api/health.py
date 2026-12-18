"""Health check API endpoint."""

from typing import Literal

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.database.session import check_database_connection, get_engine

router = APIRouter(prefix="/api", tags=["health"])


class HealthResponse(BaseModel):
    """Schema returned by GET /api/health."""

    status: Literal["ok", "degraded"]
    app_name: str
    environment: str
    database: Literal["connected", "disconnected"]
    pgvector_enabled: bool
    detail: str


@router.get("/health", response_model=HealthResponse)
def health_check(settings: Settings = Depends(get_settings)) -> JSONResponse:
    """Check API readiness, PostgreSQL connection, and pgvector availability."""
    engine = get_engine(settings.database_url)
    db_health = check_database_connection(engine)

    payload = HealthResponse(
        status="ok" if db_health.connected else "degraded",
        app_name=settings.app_name,
        environment=settings.app_env,
        database="connected" if db_health.connected else "disconnected",
        pgvector_enabled=db_health.pgvector_enabled,
        detail=db_health.detail,
    )
    http_status = (
        status.HTTP_200_OK if db_health.connected else status.HTTP_503_SERVICE_UNAVAILABLE
    )
    return JSONResponse(status_code=http_status, content=payload.model_dump())
