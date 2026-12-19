"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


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
    rrf_k: int = 60
    hybrid_candidate_k: int = 20
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 20
    rerank_min_score: float = -4.0

    # LLM configuration
    llm_provider: str = "groq"
    llm_model: str = "llama-3.1-8b-instant"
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
    mlflow_tracking_uri: str = ""

    jwt_secret_key: str = "replace-with-a-strong-random-secret"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
