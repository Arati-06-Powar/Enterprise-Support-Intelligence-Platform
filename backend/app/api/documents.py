"""Document ingestion and listing API endpoints with content validation and auditing."""

import uuid
from datetime import datetime
from typing import Any, Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.models import Document, DocumentChunk, User
from app.database.session import get_db
from app.ingestion.service import IngestionError, VersionConflictError, ingest_document
from app.security.audit import extract_client_ip, record_audit_event
from app.security.dependencies import UserRole, get_current_user, require_roles
from app.security.validation import (
    UploadTooLargeError,
    UploadValidationError,
    validate_upload_content,
)

router = APIRouter(prefix="/api/documents", tags=["documents"])


class DocumentOut(BaseModel):
    """Serialized document metadata returned by API endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    title: str | None
    file_type: str
    checksum: str
    version: int
    department: str
    access_level: str
    uploaded_by: uuid.UUID | None
    is_active: bool
    metadata_: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class DocumentUploadResponse(BaseModel):
    """Response returned after POST /api/documents."""

    status: Literal["created", "reindexed", "duplicate_skipped"]
    chunks_created: int
    document: DocumentOut


class DocumentChunkOut(BaseModel):
    """Chunk preview returned when inspecting a single document."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    chunk_index: int
    heading: str | None
    page_number: int | None
    token_count: int
    content: str
    metadata_: dict[str, Any]


class DocumentDetailResponse(BaseModel):
    """Detailed document view including stored chunks."""

    document: DocumentOut
    chunk_count: int
    chunks: list[DocumentChunkOut]


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    title: str | None = Form(None),
    department: str = Form("general"),
    access_level: str = Form("internal"),
    version: int | None = Form(None),
    current_user: User = Depends(require_roles(UserRole.ADMIN, UserRole.HR)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DocumentUploadResponse:
    """Ingest a PDF, DOCX, or TXT document (restricted to admin and hr roles)."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    raw_bytes = await file.read(max_bytes + 1)
    client_ip = extract_client_ip(request)

    try:
        safe_filename, _ext = validate_upload_content(
            file.filename, raw_bytes, max_bytes=max_bytes
        )
    except UploadTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)
        ) from exc
    except UploadValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    try:
        result = ingest_document(
            db,
            filename=safe_filename,
            content=raw_bytes,
            department=department,
            access_level=access_level,
            title=title,
            version=version,
            uploaded_by=current_user.id,
        )
    except VersionConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except IngestionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    audit_action = (
        "document.reindex" if result.status == "reindexed" else "document.upload"
    )
    record_audit_event(
        db,
        action=audit_action,
        resource_type="document",
        resource_id=str(result.document.id),
        user_id=current_user.id,
        status="success",
        ip=client_ip,
        metadata={
            "filename": safe_filename,
            "ingest_status": result.status,
            "version": result.document.version,
            "department": result.document.department,
            "access_level": result.document.access_level,
            "chunks_created": result.chunks_created,
        },
    )

    return DocumentUploadResponse(
        status=result.status,
        chunks_created=result.chunks_created,
        document=DocumentOut.model_validate(result.document),
    )


@router.get("", response_model=list[DocumentOut])
def list_documents(
    department: str | None = Query(None),
    access_level: str | None = Query(None),
    active_only: bool = Query(True),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DocumentOut]:
    """List ingested documents visible to the authenticated user's role."""
    stmt = select(Document)
    if active_only:
        stmt = stmt.where(Document.is_active.is_(True))
    if department:
        stmt = stmt.where(Document.department == department.strip().lower())
    if access_level:
        stmt = stmt.where(Document.access_level == access_level.strip().lower())

    if current_user.role not in {str(UserRole.ADMIN), str(UserRole.HR)}:
        stmt = stmt.where(Document.access_level != "hr-restricted")

    rows = db.scalars(stmt.order_by(Document.created_at.desc())).all()
    return [DocumentOut.model_validate(row) for row in rows]


@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document_detail(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentDetailResponse:
    """Return metadata and parsed chunks for a single document."""
    doc = db.scalar(select(Document).where(Document.id == document_id))
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    if doc.access_level == "hr-restricted" and current_user.role not in {
        str(UserRole.ADMIN),
        str(UserRole.HR),
    }:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Insufficient permissions to view this document",
        )

    chunks = db.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.document_id == doc.id)
        .order_by(DocumentChunk.chunk_index.asc())
    ).all()
    chunk_count = (
        db.scalar(
            select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == doc.id)
        )
        or 0
    )

    return DocumentDetailResponse(
        document=DocumentOut.model_validate(doc),
        chunk_count=chunk_count,
        chunks=[DocumentChunkOut.model_validate(chunk) for chunk in chunks],
    )
