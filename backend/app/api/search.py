"""Temporary debug search endpoint supporting vector, keyword, hybrid, and hybrid_rerank."""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.models import User
from app.database.session import get_db
from app.retrieval.hybrid import retrieve
from app.retrieval.search import RetrievalMode, SearchResult
from app.security.dependencies import UserRole, require_roles

router = APIRouter(prefix="/api/search", tags=["search-debug"])


class DebugSearchRequest(BaseModel):
    """Query payload for temporary debug search across all 4 retrieval modes."""

    query: str = Field(..., min_length=1, max_length=1000)
    mode: RetrievalMode | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    department: str | None = None


class DebugSearchResponse(BaseModel):
    """Response returned by POST /api/search/debug."""

    debug_notice: str = (
        "TEMPORARY DEBUG ENDPOINT (Phase 4/6): remove or restrict before production."
    )
    mode: RetrievalMode
    query: str
    count: int
    results: list[SearchResult]


@router.post(
    "/debug",
    response_model=DebugSearchResponse,
    summary="[DEBUG ONLY] Test ACL-filtered vector, keyword, hybrid, or hybrid_rerank search",
    description=(
        "Temporary verification endpoint for pgvector, PostgreSQL FTS, RRF hybrid, and "
        "cross-encoder reranked retrieval. Applies role-based ACL filtering in SQL before ranking."
    ),
)
def debug_search(
    payload: DebugSearchRequest,
    current_user: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DebugSearchResponse:
    """Execute the requested retrieval mode for the authenticated user's role."""
    resolved_mode: RetrievalMode = payload.mode or settings.retrieval_mode
    try:
        results = retrieve(
            db,
            query=payload.query,
            user_role=current_user.role,
            mode=resolved_mode,
            user_id=current_user.id,
            top_k=payload.top_k,
            department=payload.department,
            settings=settings,
            log_to_db=True,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    return DebugSearchResponse(
        mode=resolved_mode,
        query=payload.query,
        count=len(results),
        results=results,
    )
