"""Temporary Phase 4 debug search endpoint (to be removed or restricted later)."""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database.models import User
from app.database.session import get_db
from app.retrieval.search import SearchResult, keyword_search, vector_search
from app.security.dependencies import get_current_user

router = APIRouter(prefix="/api/search", tags=["search-debug"])


class DebugSearchRequest(BaseModel):
    """Query payload for temporary Phase 4 debug search."""

    query: str = Field(..., min_length=1, max_length=1000)
    mode: Literal["vector", "keyword"] = "vector"
    top_k: int = Field(default=5, ge=1, le=20)
    department: str | None = None


class DebugSearchResponse(BaseModel):
    """Response returned by POST /api/search/debug."""

    debug_notice: str = (
        "TEMPORARY DEBUG ENDPOINT (Phase 4): remove or restrict before production."
    )
    mode: Literal["vector", "keyword"]
    query: str
    count: int
    results: list[SearchResult]


@router.post(
    "/debug",
    response_model=DebugSearchResponse,
    summary="[DEBUG ONLY] Test ACL-filtered vector or keyword search",
    description=(
        "Temporary Phase 4 verification endpoint for pgvector and PostgreSQL FTS retrieval. "
        "Applies role-based ACL filtering in SQL before ranking. To be removed or restricted later."
    ),
)
def debug_search(
    payload: DebugSearchRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DebugSearchResponse:
    """Execute vector or keyword search for the authenticated user's role."""
    try:
        if payload.mode == "vector":
            results = vector_search(
                db,
                query=payload.query,
                user_role=current_user.role,
                user_id=current_user.id,
                top_k=payload.top_k,
                department=payload.department,
                log_to_db=True,
            )
        else:
            results = keyword_search(
                db,
                query=payload.query,
                user_role=current_user.role,
                user_id=current_user.id,
                top_k=payload.top_k,
                department=payload.department,
                log_to_db=True,
            )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    return DebugSearchResponse(
        mode=payload.mode,
        query=payload.query,
        count=len(results),
        results=results,
    )
