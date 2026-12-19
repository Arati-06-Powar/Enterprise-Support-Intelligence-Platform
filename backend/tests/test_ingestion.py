"""Tests for Phase 3: PDF/DOCX/TXT parsers, cleaning, chunking, dedup, versioning, and RBAC."""

from io import BytesIO
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from fpdf import FPDF
from sqlalchemy import select

from app.config import get_settings
from app.database.models import Document, DocumentChunk
from app.database.seed import SYNTHETIC_TEST_USERS, seed_users
from app.database.session import get_engine, get_session_factory
from app.ingestion.chunker import chunk_blocks, count_tokens
from app.ingestion.cleaner import clean_text
from app.ingestion.generate_samples import generate_sample_documents
from app.ingestion.parsers import ParsedBlock, parse_document
from app.main import app
from app.retrieval import indexer as indexer_module


def _deterministic_fake_encode(texts: list[str], **_kwargs) -> list[list[float]]:
    """Fast deterministic 384-d unit vector encoder for Phase 3 ingestion tests."""
    dim = get_settings().embedding_dimension
    out: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        vec[len(text) % dim] = 1.0
        out.append(vec)
    return out


def _alembic_config() -> Config:
    backend_root = Path(__file__).resolve().parent.parent
    cfg = Config(str(backend_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", get_settings().database_url)
    return cfg


def _make_pdf_bytes(pages: list[tuple[str, str]]) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    for heading, body in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 7, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def _make_docx_bytes(sections: list[tuple[str, str]]) -> bytes:
    doc = DocxDocument()
    for idx, (heading, body) in enumerate(sections):
        if idx > 0:
            doc.add_page_break()
        doc.add_heading(heading, level=1)
        doc.add_paragraph(body)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _login_token(client: TestClient, role_email: str) -> str:
    spec = next(u for u in SYNTHETIC_TEST_USERS if u.email == role_email)
    resp = client.post(
        "/api/auth/login",
        json={"email": spec.email, "password": spec.password},
    )
    assert resp.status_code == 200
    return resp.json()["access_token"]


@pytest.fixture()
def db_session(monkeypatch):
    """Ensure DB is migrated and synthetic users are seeded; clean test docs afterwards."""
    monkeypatch.setattr(indexer_module, "encode_texts", _deterministic_fake_encode)
    command.upgrade(_alembic_config(), "head")
    engine = get_engine(get_settings().database_url)
    session_local = get_session_factory(engine)
    with session_local() as db:
        seed_users(db)
        yield db
        # Clean up documents created during test run so state stays deterministic.
        docs = db.scalars(select(Document)).all()
        for doc in docs:
            db.delete(doc)
        db.commit()


def test_clean_text_fixes_hyphenation_and_whitespace() -> None:
    """Text cleaner normalizes CRLF, NBSP, soft hyphenation, and excess blank lines."""
    dirty = "Line one\u00a0with  spaces\r\n\r\n\r\npass-\nword reset\tguide   "
    cleaned = clean_text(dirty)
    assert "Line one with spaces" in cleaned
    assert "password reset guide" in cleaned
    assert "\n\n\n" not in cleaned


def test_parsers_extract_pdf_docx_txt_with_headings_and_pages() -> None:
    """PDF, DOCX, and TXT parsers extract heading and page_number metadata."""
    pdf_bytes = _make_pdf_bytes(
        [
            ("1. Network Policy", "First page corporate Wi-Fi setup instructions."),
            ("2. VPN Access", "Second page VPN split tunnel diagnostic guide."),
        ]
    )
    pdf_type, pdf_blocks = parse_document("policy.pdf", pdf_bytes)
    assert pdf_type == "pdf"
    assert len(pdf_blocks) >= 2
    assert pdf_blocks[0].page_number == 1
    assert pdf_blocks[0].heading == "1. Network Policy"
    assert pdf_blocks[-1].page_number == 2
    assert pdf_blocks[-1].heading == "2. VPN Access"

    docx_bytes = _make_docx_bytes(
        [
            ("WFH Policy", "Employees may work remotely three days per week."),
            ("Equipment Stipend", "Eligible staff receive a 600 USD home office stipend."),
        ]
    )
    docx_type, docx_blocks = parse_document("wfh.docx", docx_bytes)
    assert docx_type == "docx"
    assert docx_blocks[0].heading == "WFH Policy"
    assert docx_blocks[0].page_number == 1
    assert docx_blocks[-1].heading == "Equipment Stipend"
    assert docx_blocks[-1].page_number == 2

    txt_bytes = b"# Wi-Fi Setup\n\nConnect to CorpNet-Secure.\f## VPN Guide\n\nLaunch CorpVPN."
    txt_type, txt_blocks = parse_document("wifi.txt", txt_bytes)
    assert txt_type == "txt"
    assert txt_blocks[0].heading == "Wi-Fi Setup"
    assert txt_blocks[0].page_number == 1
    assert txt_blocks[1].heading == "VPN Guide"
    assert txt_blocks[1].page_number == 2


def test_chunker_respects_token_window_overlap_and_pages() -> None:
    """Chunker produces 500-700 token chunks with 50-100 token overlap and page metadata."""
    sentence = (
        "Enterprise support agents verify identity before issuing password recovery links "
        "and log every troubleshooting step in the ticket queue."
    )
    para = " ".join([sentence] * 7)  # ~140 tokens per paragraph
    blocks = [
        ParsedBlock(text=para, heading="1. Identity Verification", page_number=1),
        ParsedBlock(text=para, heading="1. Identity Verification", page_number=1),
        ParsedBlock(text=para, heading="1. Identity Verification", page_number=1),
        ParsedBlock(text=para, heading="2. MFA Reset", page_number=2),
        ParsedBlock(text=para, heading="2. MFA Reset", page_number=2),
        ParsedBlock(text=para, heading="2. MFA Reset", page_number=2),
        ParsedBlock(text=para, heading="3. Audit Logging", page_number=3),
        ParsedBlock(text=para, heading="3. Audit Logging", page_number=3),
    ]

    chunks = chunk_blocks(blocks, min_tokens=500, max_tokens=700, overlap_tokens=75)
    assert len(chunks) >= 2
    for chunk in chunks[:-1]:
        assert 500 <= chunk.token_count <= 700
    assert chunks[-1].token_count <= 700
    assert chunks[0].page_number == 1

    # Verify consecutive chunks share overlap text from the end of the previous chunk.
    tail_words = chunks[0].content.split()[-10:]
    assert " ".join(tail_words) in chunks[1].content
    assert count_tokens(" ".join(tail_words)) > 0


def test_upload_permissions_and_listing_acl(db_session) -> None:
    """Upload requires admin/hr (401 unauth, 403 employee/agent); hr-restricted hidden from employee."""
    client = TestClient(app)
    sample_txt = b"# Public IT FAQ\n\nReset your password at identity.example.com."

    # 401 without token
    unauth = client.post(
        "/api/documents",
        files={"file": ("faq.txt", sample_txt, "text/plain")},
        data={"department": "it", "access_level": "public"},
    )
    assert unauth.status_code == 401

    # 403 for employee and support_agent
    for email in ("employee@example.com", "agent@example.com"):
        token = _login_token(client, email)
        forbidden = client.post(
            "/api/documents",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": ("faq.txt", sample_txt, "text/plain")},
            data={"department": "it", "access_level": "public"},
        )
        assert forbidden.status_code == 403

    # 201 for admin (public) and hr (hr-restricted)
    admin_token = _login_token(client, "admin@example.com")
    pub_resp = client.post(
        "/api/documents",
        headers={"Authorization": f"Bearer {admin_token}"},
        files={"file": ("faq.txt", sample_txt, "text/plain")},
        data={"title": "IT FAQ", "department": "it", "access_level": "public"},
    )
    assert pub_resp.status_code == 201
    assert pub_resp.json()["status"] == "created"

    hr_token = _login_token(client, "hr@example.com")
    hr_resp = client.post(
        "/api/documents",
        headers={"Authorization": f"Bearer {hr_token}"},
        files={"file": ("comp.txt", b"# Comp Guide\n\nRestricted HR bands.", "text/plain")},
        data={"title": "Comp Guide", "department": "hr", "access_level": "hr-restricted"},
    )
    assert hr_resp.status_code == 201

    # Employee listing sees public doc but NOT hr-restricted doc
    emp_token = _login_token(client, "employee@example.com")
    emp_list = client.get(
        "/api/documents",
        headers={"Authorization": f"Bearer {emp_token}"},
    )
    assert emp_list.status_code == 200
    emp_filenames = {doc["filename"] for doc in emp_list.json()}
    assert "faq.txt" in emp_filenames
    assert "comp.txt" not in emp_filenames


def test_checksum_dedup_and_version_reindexing(db_session) -> None:
    """Identical file is deduplicated; updated content increments version and deactivates old version."""
    client = TestClient(app)
    admin_token = _login_token(client, "admin@example.com")
    headers = {"Authorization": f"Bearer {admin_token}"}

    v1_bytes = b"# Wi-Fi Guide\n\nConnect to CorpNet-Secure using SSO certificates."
    v2_bytes = b"# Wi-Fi Guide v2\n\nConnect to CorpNet-Secure and enable Wi-Fi 6E roaming."

    # 1. Initial upload -> version 1 created
    r1 = client.post(
        "/api/documents",
        headers=headers,
        files={"file": ("wifi_guide.txt", v1_bytes, "text/plain")},
        data={"title": "Wi-Fi Guide", "department": "it", "access_level": "public"},
    )
    assert r1.status_code == 201
    d1 = r1.json()
    assert d1["status"] == "created"
    assert d1["document"]["version"] == 1
    assert d1["chunks_created"] >= 1

    # 2. Exact duplicate upload -> skipped
    r_dup = client.post(
        "/api/documents",
        headers=headers,
        files={"file": ("wifi_guide.txt", v1_bytes, "text/plain")},
        data={"title": "Wi-Fi Guide", "department": "it", "access_level": "public"},
    )
    assert r_dup.status_code == 201
    assert r_dup.json()["status"] == "duplicate_skipped"
    assert r_dup.json()["chunks_created"] == 0
    assert r_dup.json()["document"]["id"] == d1["document"]["id"]

    # 3. Updated file content -> version 2 reindexed, version 1 deactivated
    r2 = client.post(
        "/api/documents",
        headers=headers,
        files={"file": ("wifi_guide.txt", v2_bytes, "text/plain")},
        data={"title": "Wi-Fi Guide", "department": "it", "access_level": "public"},
    )
    assert r2.status_code == 201
    d2 = r2.json()
    assert d2["status"] == "reindexed"
    assert d2["document"]["version"] == 2
    assert d2["document"]["is_active"] is True

    # Confirm version 1 is now inactive in DB and chunks have no embeddings yet (Phase 4)
    old_doc = db_session.get(Document, d1["document"]["id"])
    assert old_doc is not None and old_doc.is_active is False

    new_chunks = db_session.scalars(
        select(DocumentChunk).where(DocumentChunk.document_id == d2["document"]["id"])
    ).all()
    assert len(new_chunks) >= 1
    assert all(chunk.embedding is not None for chunk in new_chunks)
    assert all(chunk.content_tsv is not None for chunk in new_chunks)


def test_sample_documents_generation_and_ingestion(tmp_path: Path, db_session) -> None:
    """Synthetic sample generator produces valid PDF/DOCX/TXT files that ingest cleanly."""
    generated = generate_sample_documents(output_dir=tmp_path)
    assert len(generated) == 4
    assert {p.suffix for p in generated} == {".pdf", ".docx", ".txt"}

    client = TestClient(app)
    admin_token = _login_token(client, "admin@example.com")
    headers = {"Authorization": f"Bearer {admin_token}"}

    for path in generated:
        dept = "hr" if path.stem.startswith(("remote_", "hr_")) else "it"
        access = (
            "hr-restricted"
            if "hr_compensation" in path.stem
            else ("internal" if "remote_work" in path.stem else "public")
        )
        resp = client.post(
            "/api/documents",
            headers=headers,
            files={"file": (path.name, path.read_bytes(), "application/octet-stream")},
            data={"department": dept, "access_level": access},
        )
        assert resp.status_code == 201
        assert resp.json()["chunks_created"] >= 1
