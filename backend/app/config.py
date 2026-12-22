"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

_WEAK_JWT_SECRETS = frozenset(
    {
        "",
        "replace-with-a-strong-random-secret",
        "change-me",
        "change-me-in-production",
        "secret",
        "dev-secret",
    }
)


class Settings(BaseSettings):
    """Typed application settings loaded from `.env` or process environment."""

    app_name: str = "Enterprise Support Intelligence Platform"
    app_env: str = "development"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:5173,http://localhost:3000"
    database_url: str = (
        "postgresql+psycopg://support_user:support_pass@localhost:5432/enterprise_support"
    )
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    embedding_batch_size: int = 32

    # Retrieval & reranking configuration
    retrieval_mode: Literal["vector", "keyword", "hybrid", "hybrid_rerank"] = (
        "hybrid_rerank"
    )
    fts_query_mode: Literal["plain", "websearch", "or"] = "plain"
    rag_prompt_variant: Literal["v1_grounded", "v2_concise_strict", "v3_structured_citations"] = (
        "v1_grounded"
    )
    rrf_k: int = 60
    hybrid_candidate_k: int = 20
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 20
    rerank_min_score: float = -4.0

    # LLM configuration
    llm_provider: str = "groq"
    llm_model: str = "openai/gpt-oss-20b"
    groq_api_key: str = ""
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2
    llm_temperature: float = 0.1

    # RAG configuration
    rag_top_k: int = 5
    rag_min_score: float = 0.25
    keyword_min_score: float = 0.001
    rag_history_turns: int = 4

    # Ticket ML classifier configuration
    classifier_backend: Literal["ml", "stub"] = "ml"
    classifier_confidence_threshold: float = 0.55
    classifier_triage_team: str = "service_desk_triage"
    classifier_artifacts_dir: str = "ml_artifacts/ticket_classifier/v1"
    # Evaluation & MLflow configuration (Phase 10)
    ragas_judge_provider: str = ""
    ragas_judge_model: str = ""
    ragas_embedding_model: str = ""
    eval_cache_dir: str = "../data/evaluation_dataset/.eval_cache"
    ragas_sample_size: int = 0
    llm_input_cost_per_1m_tokens: float = 0.05
    llm_output_cost_per_1m_tokens: float = 0.08
    mlflow_tracking_uri: str = ""

    # Security & Rate Limiting configuration
    jwt_secret_key: str = "replace-with-a-strong-random-secret"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60
    rate_limit_enabled: bool = True
    login_rate_limit_max_attempts: int = 5
    login_rate_limit_window_seconds: int = 300
    chat_rate_limit_max_requests: int = 30
    chat_rate_limit_window_seconds: int = 60
    max_upload_size_mb: int = 10

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


def validate_runtime_security(settings: Settings) -> None:
    """Refuse startup in non-development environments when JWT_SECRET_KEY is weak/default."""
    env = settings.app_env.strip().lower()
    if env in {"development", "dev", "test"}:
        return

    secret = settings.jwt_secret_key.strip()
    lowered = secret.lower()
    if (
        lowered in _WEAK_JWT_SECRETS
        or lowered.startswith("change-me")
        or lowered.startswith("replace-with")
        or len(secret) < 32
    ):
        raise RuntimeError(
            "Refusing to start in non-development environment with default or weak JWT_SECRET_KEY "
            "(must be at least 32 characters and not a placeholder)."
        )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
