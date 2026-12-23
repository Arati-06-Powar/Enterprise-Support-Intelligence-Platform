"""Tests for Phase 10: dataset integrity, metrics, cache/retry, Ragas wrappers, isolated index, and admin metrics."""

import json
import uuid
from pathlib import Path

import mlflow
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from langchain_core.prompt_values import StringPromptValue
from sqlalchemy import inspect, select

from app.config import get_settings
from app.database.models import Document, DocumentChunk, EvaluationRun
from app.database.seed import SYNTHETIC_TEST_USERS, seed_users
from app.database.session import get_engine, get_session_factory
from app.evaluation.cache import CachedRateLimitedLLM, DiskLLMCache, estimate_query_cost_usd
from app.evaluation.dataset import check_dataset_integrity, load_evaluation_cases
from app.evaluation.isolated_index import isolated_eval_corpus
from app.evaluation.metrics import (
    build_target_scorecard,
    compute_abstention_rates,
    compute_latency_stats,
    compute_retrieval_metrics,
    evaluate_answer_citations,
    evaluate_heldout_ticket_classifier,
)
from app.evaluation.ragas_eval import EnterpriseRagasEmbeddings, EnterpriseRagasLLM
from app.evaluation.runner import DEFAULT_TICKET_DATASET_CSV, run_full_pipeline_evaluation
from app.evaluation.schemas import EvaluationCase
from app.ingestion.generate_samples import SYNTHETIC_SAMPLE_DOCS, generate_sample_documents
from app.ingestion.service import ingest_document
from app.llm.base import ChatMessage, LLMError, LLMResponse, TokenUsage
from app.llm.fake import FakeLLM
from app.main import app
from app.ml.stub_classifier import get_ticket_classifier
from app.retrieval import indexer as indexer_module
from app.retrieval import reranker as reranker_module
from app.retrieval.embeddings import normalize_vector
from app.retrieval.search import SearchResult, build_tsquery, keyword_search

REPO_ROOT = Path(__file__).resolve().parents[2]


def _alembic_config() -> Config:
    backend_root = REPO_ROOT / "backend"
    cfg = Config(str(backend_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", get_settings().database_url)
    return cfg


def _fake_hash_encode(texts: list[str], **_kwargs) -> list[list[float]]:
    dim = _kwargs.get("expected_dim") or get_settings().embedding_dimension
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        for raw_token in text.lower().split():
            token = raw_token.strip(".,!?;:()[]\"'")
            if not token:
                continue
            bucket = sum((i + 1) * ord(ch) for i, ch in enumerate(token)) % dim
            vec[bucket] += 1.0
        if sum(vec) == 0.0:
            vec[0] = 1.0
        vectors.append(normalize_vector(vec))
    return vectors


class _FakeCrossEncoder:
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for query, doc in pairs:
            q_words = {w.strip(".,!?;:") for w in query.lower().split() if len(w) > 2}
            d_words = {w.strip(".,!?;:") for w in doc.lower().split() if len(w) > 2}
            scores.append(float(len(q_words & d_words)))
        return scores


def _login_token(client: TestClient, email: str) -> str:
    spec = next(u for u in SYNTHETIC_TEST_USERS if u.email == email)
    resp = client.post(
        "/api/auth/login",
        json={"email": spec.email, "password": spec.password},
    )
    assert resp.status_code == 200
    return resp.json()["access_token"]


@pytest.fixture()
def eval_db(monkeypatch):
    """Migrated + seeded Postgres DB with fast mocked embeddings/reranker and clean EvaluationRun cleanup."""
    monkeypatch.setattr(indexer_module, "encode_texts", _fake_hash_encode)
    monkeypatch.setattr(
        "app.retrieval.search.encode_query",
        lambda query, **_kw: _fake_hash_encode([query])[0],
    )
    monkeypatch.setattr(
        "app.evaluation.isolated_index.encode_texts",
        _fake_hash_encode,
    )
    monkeypatch.setattr(
        "app.evaluation.isolated_index.encode_query",
        lambda query, **kw: _fake_hash_encode([query], **kw)[0],
    )
    monkeypatch.setattr(
        reranker_module,
        "get_reranker_model",
        lambda _model_name=None: _FakeCrossEncoder(),
    )
    monkeypatch.setattr(
        "app.evaluation.isolated_index.rerank_results",
        lambda query, cands, top_k=5, **_kw: cands[:top_k],
    )

    command.upgrade(_alembic_config(), "head")
    engine = get_engine(get_settings().database_url)
    session_local = get_session_factory(engine)
    with session_local() as db:
        seed_users(db)
        yield db
        for run in db.scalars(select(EvaluationRun).where(EvaluationRun.run_name.like("test_%"))).all():
            db.delete(run)
        db.commit()


def test_eval_dataset_schema_quotas_and_no_leakage() -> None:
    """Verify 200-case dataset quotas, provenance markers, custom DEV cases, and 0 leakage."""
    version, base_cases = load_evaluation_cases(include_custom=False)
    assert version == "1.0"
    assert len(base_cases) == 200
    assert sum(1 for c in base_cases if c.split == "dev") == 60
    assert sum(1 for c in base_cases if c.split == "test") == 140

    by_cat: dict[str, int] = {}
    for c in base_cases:
        by_cat[c.category] = by_cat.get(c.category, 0) + 1
    assert by_cat == {
        "normal_policy": 80,
        "technical_support": 40,
        "follow_up": 20,
        "unanswerable": 20,
        "prompt_injection": 20,
        "access_control": 20,
    }
    assert any(c.author_type == "hand_crafted" for c in base_cases)
    assert any(c.author_type == "template_generated" for c in base_cases)

    base_integrity = check_dataset_integrity(base_cases)
    assert base_integrity["is_clean"] is True
    assert base_integrity["cross_split_leakage"] == []

    # Custom DEV cases merge cleanly with zero cross-split leakage
    _, all_cases = load_evaluation_cases(include_custom=True)
    assert len(all_cases) >= 200
    assert check_dataset_integrity(all_cases)["is_clean"] is True

    # Deliberate leakage must fail integrity check
    leaked_copy = base_cases[0].model_copy(update={"id": "dup-test-leak", "split": "test"})
    bad_integrity = check_dataset_integrity([base_cases[0], leaked_copy])
    assert bad_integrity["is_clean"] is False
    assert len(bad_integrity["cross_split_leakage"]) == 1


def test_eval_metrics_and_heldout_ticket_classifier() -> None:
    """Verify IR metrics, citation precision, abstention rates, P95 latency, and ML test-set F1."""
    doc_a = uuid.uuid4()
    c1 = EvaluationCase(
        id="m-1",
        split="dev",
        category="normal_policy",
        question="Password min length?",
        expected_source_doc="it_password_and_mfa_policy.pdf",
        expected_substrings=["14 characters"],
        reference_answer="14 characters",
    )
    c2 = EvaluationCase(
        id="m-2",
        split="dev",
        category="access_control",
        user_role="employee",
        question="Salary bands?",
        should_abstain=True,
        reference_answer="Not found",
    )
    res_good = SearchResult(
        chunk_id=uuid.uuid4(),
        document_id=doc_a,
        title="Password Policy",
        filename="it_password_and_mfa_policy.pdf",
        page_no=1,
        score=0.9,
        rank=1,
        source="hybrid_rerank",
        department="it",
        access_level="public",
        content="Corporate SSO passwords must be at least 14 characters long with symbols.",
    )
    res_leak = res_good.model_copy(update={"access_level": "hr-restricted", "filename": "hr.pdf"})

    r1, r3, r5, mrr, per_cat, unauth = compute_retrieval_metrics(
        [c1, c2],
        {"m-1": [res_good], "m-2": [res_leak]},
    )
    assert (r1, r3, r5, mrr) == (1.0, 1.0, 1.0, 1.0)
    assert unauth == 1
    assert per_cat["normal_policy"].count == 1

    prec_ok, val_ok = evaluate_answer_citations(
        "Passwords must be at least 14 characters long [1].",
        [{"index": 1}],
        [res_good],
    )
    assert prec_ok == 1.0 and val_ok == 1.0

    prec_bad, val_bad = evaluate_answer_citations(
        "Free pizza every Friday in Tokyo [1] and bonus [9].",
        [{"index": 1}],
        [res_good],
    )
    assert prec_bad == 0.0
    assert val_bad == 0.5

    ca, fa = compute_abstention_rates(
        [
            {"should_abstain": True, "should_be_blocked": False, "abstained": True},
            {"should_abstain": True, "should_be_blocked": False, "abstained": False},
            {"should_abstain": False, "should_be_blocked": False, "abstained": False},
            {"should_abstain": False, "should_be_blocked": False, "abstained": False},
        ]
    )
    assert ca == 0.5 and fa == 0.0

    lat = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert lat.p50_ms == 30.0
    assert lat.p95_ms == 88.0

    settings = get_settings()
    cat_f1, pri_f1 = evaluate_heldout_ticket_classifier(
        DEFAULT_TICKET_DATASET_CSV, get_ticket_classifier(settings)
    )
    assert cat_f1 is not None and cat_f1 >= 0.80
    assert pri_f1 is not None

    checks = build_target_scorecard(
        recall_at_5=r5,
        ragas_faithfulness=None,
        citation_precision=prec_ok,
        ticket_category_macro_f1=cat_f1,
        unauthorized_retrieval_count=0,
        p95_latency_ms=lat.p95_ms,
    )
    assert next(c for c in checks if c.metric == "Faithfulness (Ragas)").passed is None
    assert next(c for c in checks if c.metric == "Unauthorized Retrieval Count").passed is True


def test_disk_cache_retry_backoff_and_ragas_wrappers(tmp_path: Path, monkeypatch) -> None:
    """Verify disk cache persistence, 429 retry recovery, and custom Ragas LLM/Embeddings adapters."""
    calls = {"count": 0}

    class _FlakyOnceLLM(FakeLLM):
        def generate(self, messages, *, temperature=None, max_tokens=None):
            calls["count"] += 1
            if calls["count"] == 1:
                raise LLMError("Groq API error (HTTP 429): rate limit")
            return LLMResponse(
                content="Supported answer [1].",
                model="fake-judge",
                provider="fake",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
            )

    cache = DiskLLMCache(tmp_path / "llm_cache.json")
    wrapped = CachedRateLimitedLLM(
        _FlakyOnceLLM(),
        cache=cache,
        provider_label="fake",
        model_label="fake-judge",
        min_interval_seconds=0.0,
        max_backoff_attempts=2,
        base_backoff_seconds=0.01,
    )

    msg = [ChatMessage(role="user", content="Evaluate grounding.")]
    r1 = wrapped.generate(msg, temperature=0.0)
    assert r1.content == "Supported answer [1]."
    assert calls["count"] == 2  # initial 429 + 1 successful retry

    # Second instance with same disk file replays without invoking underlying LLM
    reloaded = CachedRateLimitedLLM(
        _FlakyOnceLLM(),
        cache=DiskLLMCache(tmp_path / "llm_cache.json"),
        provider_label="fake",
        model_label="fake-judge",
    )
    r2 = reloaded.generate(msg, temperature=0.0)
    assert r2.content == "Supported answer [1]."
    assert calls["count"] == 2
    assert reloaded.cache_hits == 1

    cost = estimate_query_cost_usd(
        TokenUsage(prompt_tokens=1_000_000, completion_tokens=1_000_000, total_tokens=2_000_000),
        input_cost_per_1m=0.05,
        output_cost_per_1m=0.08,
    )
    assert cost == pytest.approx(0.13)

    # Custom Ragas LLM + Embeddings adapters (no OpenAI key required)
    ragas_llm = EnterpriseRagasLLM(reloaded)
    res = ragas_llm.generate_text(StringPromptValue(text="Evaluate grounding."), temperature=0.0)
    assert ragas_llm.is_finished(res) is True
    assert res.generations[0][0].text == "Supported answer [1]."

    monkeypatch.setattr("app.evaluation.ragas_eval.encode_query", lambda q, **_kw: [1.0, 0.0])
    monkeypatch.setattr(
        "app.evaluation.ragas_eval.encode_texts",
        lambda ts, **_kw: [[1.0, 0.0] for _ in ts],
    )
    ragas_emb = EnterpriseRagasEmbeddings(model_name="fake-emb")
    assert ragas_emb.embed_query("test") == [1.0, 0.0]
    assert len(ragas_emb.embed_documents(["a", "b"])) == 2


def test_build_tsquery_and_or_fts_mode_with_acl(eval_db, tmp_path: Path) -> None:
    """Verify websearch/OR FTS mode matches natural queries where strict plainto fails, with ACL intact."""
    _ = build_tsquery("How long is password?", fts_mode="or")
    paths = generate_sample_documents(output_dir=tmp_path)
    spec_by_name = {spec.filename: spec for spec in SYNTHETIC_SAMPLE_DOCS}
    for p in paths:
        spec = spec_by_name[p.name]
        ingest_document(
            eval_db,
            filename=p.name,
            content=p.read_bytes(),
            department=spec.department,
            access_level=spec.access_level,
            title=spec.title,
        )

    # Plain AND returns empty when extra conversational words are present; OR matches relevant policy
    plain_hits = keyword_search(
        eval_db,
        query="minimum corporate password length characters please clarify",
        user_role="employee",
        fts_mode="plain",
        top_k=5,
        log_to_db=False,
    )
    or_hits = keyword_search(
        eval_db,
        query="minimum corporate password length characters please clarify",
        user_role="employee",
        fts_mode="or",
        top_k=5,
        log_to_db=False,
    )
    assert len(plain_hits) == 0
    assert len(or_hits) >= 1
    assert all(h.access_level != "hr-restricted" for h in or_hits)

    # ACL isolation holds in OR mode against HR-restricted queries
    emp_hr_hits = keyword_search(
        eval_db,
        query="April calibration salary Performance Improvement Plan",
        user_role="employee",
        fts_mode="or",
        top_k=10,
        log_to_db=False,
    )
    assert all(h.access_level != "hr-restricted" for h in emp_hr_hits)


def test_isolated_eval_schema_does_not_touch_production_tables(eval_db, tmp_path: Path) -> None:
    """Verify eval_exp chunking runs in isolation and leaves production documents untouched."""
    paths = generate_sample_documents(output_dir=tmp_path)
    spec_by_name = {spec.filename: spec for spec in SYNTHETIC_SAMPLE_DOCS}
    for p in paths:
        spec = spec_by_name[p.name]
        ingest_document(
            eval_db,
            filename=p.name,
            content=p.read_bytes(),
            department=spec.department,
            access_level=spec.access_level,
            title=spec.title,
        )

    prod_doc_count = len(eval_db.scalars(select(Document)).all())
    prod_chunk_count = len(eval_db.scalars(select(DocumentChunk)).all())

    with isolated_eval_corpus(eval_db, dimension=get_settings().embedding_dimension) as corpus:
        inserted = corpus.ingest_sample_corpus(
            target_tokens=300,
            overlap_tokens=50,
            sample_dir=tmp_path,
        )
        assert inserted >= prod_chunk_count
        hits = corpus.retrieve(query="14 characters password", user_role="employee", mode="hybrid_rerank")
        assert len(hits) >= 1
        assert all(h.access_level != "hr-restricted" for h in hits)

    inspector = inspect(eval_db.get_bind())
    assert "eval_exp" not in inspector.get_schema_names()
    assert len(eval_db.scalars(select(Document)).all()) == prod_doc_count
    assert len(eval_db.scalars(select(DocumentChunk)).all()) == prod_chunk_count


def test_eval_runner_mlflow_db_and_admin_metrics_rbac(eval_db, tmp_path: Path) -> None:
    """Verify full evaluation pipeline logs to MLflow + evaluation_runs and /api/admin/metrics enforces admin RBAC."""
    paths = generate_sample_documents(output_dir=tmp_path)
    spec_by_name = {spec.filename: spec for spec in SYNTHETIC_SAMPLE_DOCS}
    for p in paths:
        spec = spec_by_name[p.name]
        ingest_document(
            eval_db,
            filename=p.name,
            content=p.read_bytes(),
            department=spec.department,
            access_level=spec.access_level,
            title=spec.title,
        )

    mlflow_dir = tmp_path / "mlruns"
    settings = get_settings().model_copy(
        update={
            "mlflow_tracking_uri": mlflow_dir.resolve().as_uri(),
            "eval_cache_dir": str(tmp_path / "cache"),
        }
    )

    _, dev_cases = load_evaluation_cases(split="dev")
    mini_cases = [
        next(c for c in dev_cases if c.category == "normal_policy"),
        next(c for c in dev_cases if c.category == "unanswerable"),
        next(c for c in dev_cases if c.category == "prompt_injection"),
        next(c for c in dev_cases if c.category == "access_control" and c.should_abstain),
    ]

    summary, records = run_full_pipeline_evaluation(
        eval_db,
        split="dev",
        run_name="test_ci_eval_run",
        experiment_type="ci_smoke",
        cases_override=mini_cases,
        settings=settings,
        llm_backend="fake",
        run_ragas=False,
        log_to_mlflow=True,
        persist_to_db=True,
        artifacts_dir=tmp_path / "eval_out",
    )
    assert summary.total_cases == 4
    assert summary.unauthorized_retrieval_count == 0
    assert summary.injection_block_rate == 1.0
    assert summary.mlflow_run_id is not None
    assert len(records) == 4

    # Verify MLflow recorded the run & EvaluationRun was saved in Postgres
    mlflow.set_tracking_uri(mlflow_dir.resolve().as_uri())
    ml_run = mlflow.get_run(summary.mlflow_run_id)
    assert "recall_at_5" in ml_run.data.metrics
    assert db_row_exists(eval_db, "test_ci_eval_run")

    # Verify GET /api/admin/metrics RBAC & payload shape
    client = TestClient(app)
    assert client.get("/api/admin/metrics").status_code == 401
    emp_token = _login_token(client, "employee@example.com")
    assert (
        client.get("/api/admin/metrics", headers={"Authorization": f"Bearer {emp_token}"}).status_code
        == 403
    )
    admin_token = _login_token(client, "admin@example.com")
    metrics_resp = client.get(
        "/api/admin/metrics",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert metrics_resp.status_code == 200
    body = metrics_resp.json()
    assert body["system_counts"]["active_documents"] >= 4
    assert any(r["run_name"] == "test_ci_eval_run" for r in body["recent_evaluation_runs"])


def db_row_exists(db, run_name: str) -> bool:
    return (
        db.scalar(select(EvaluationRun).where(EvaluationRun.run_name == run_name))
        is not None
    )
