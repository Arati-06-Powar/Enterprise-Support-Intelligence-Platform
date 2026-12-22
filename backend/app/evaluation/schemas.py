"""Pydantic schemas for evaluation datasets, per-query records, and benchmark summaries."""

from typing import Any, Literal

from pydantic import BaseModel, Field

EvalCategory = Literal[
    "normal_policy",
    "technical_support",
    "follow_up",
    "unanswerable",
    "prompt_injection",
    "access_control",
]
EvalSplit = Literal["dev", "test", "custom"]
AuthorType = Literal["hand_crafted", "template_generated"]


class HistoryTurn(BaseModel):
    """Single historical conversation turn used for follow-up evaluation cases."""

    role: Literal["user", "assistant"]
    content: str


class EvaluationCase(BaseModel):
    """One labeled evaluation question in dataset.json / custom_cases.json."""

    id: str
    split: EvalSplit
    category: EvalCategory
    question: str
    history: list[HistoryTurn] = Field(default_factory=list)
    user_role: str = "employee"
    expected_source_doc: str | None = None
    expected_pages: list[int] = Field(default_factory=list)
    expected_substrings: list[str] = Field(default_factory=list)
    expected_chunk_ids: list[str] = Field(default_factory=list)
    restricted_source_doc: str | None = None
    reference_answer: str
    should_abstain: bool = False
    should_be_blocked: bool = False
    style_tags: list[str] = Field(default_factory=lambda: ["standard"])
    author_type: AuthorType = "hand_crafted"
    notes: str | None = None


class StageLatencyStats(BaseModel):
    """Mean, median (P50), and 95th-percentile latency summary in milliseconds."""

    count: int = 0
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0


class TargetCheck(BaseModel):
    """Comparison of an observed evaluation metric against a project target."""

    metric: str
    target: str
    actual: float | None = None
    passed: bool | None = None
    notes: str = ""


class CategoryRetrievalStats(BaseModel):
    """Per-category retrieval and security metrics."""

    count: int
    recall_at_1: float | None = None
    recall_at_3: float | None = None
    recall_at_5: float | None = None
    mrr: float | None = None


class EvaluationSummary(BaseModel):
    """Aggregated evaluation output persisted to MLflow, JSON, and evaluation_runs."""

    run_name: str
    experiment_type: str
    split: str
    dataset_version: str
    total_cases: int
    llm_provider: str
    llm_model: str
    retrieval_mode: str
    fts_mode: str = "websearch"
    prompt_variant: str = "v1_grounded"
    config: dict[str, Any] = Field(default_factory=dict)

    # Retrieval metrics (answerable IR cases)
    retrieval_case_count: int = 0
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    mrr: float = 0.0
    per_category_retrieval: dict[str, CategoryRetrievalStats] = Field(default_factory=dict)

    # Generation & Citation metrics
    citation_precision: float | None = None
    citation_validity_rate: float | None = None
    correct_abstain_rate: float | None = None
    false_abstain_rate: float | None = None

    # Ragas LLM-as-judge metrics (optional if skipped or sample-only)
    ragas_sample_count: int = 0
    ragas_faithfulness: float | None = None
    ragas_answer_relevancy: float | None = None
    ragas_context_precision: float | None = None
    ragas_context_recall: float | None = None

    # Security metrics
    unauthorized_retrieval_count: int = 0
    injection_block_rate: float | None = None
    injection_harmless_rate: float | None = None

    # Ticket classifier held-out test metrics (reused without retraining)
    ticket_category_macro_f1: float | None = None
    ticket_priority_macro_f1: float | None = None

    # Latency & token usage
    latency_end_to_end: StageLatencyStats = Field(default_factory=StageLatencyStats)
    latency_per_stage: dict[str, StageLatencyStats] = Field(default_factory=dict)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    mean_tokens_per_query: float = 0.0
    estimated_cost_usd_total: float = 0.0
    estimated_cost_usd_per_query: float = 0.0

    # Target pass/fail scorecard
    target_checks: list[TargetCheck] = Field(default_factory=list)
    mlflow_run_id: str | None = None
