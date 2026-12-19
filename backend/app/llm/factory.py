"""Factory resolving the configured LLM provider from Settings."""

from fastapi import Depends

from app.config import Settings, get_settings
from app.llm.base import BaseLLM
from app.llm.fake import FakeLLM
from app.llm.groq_client import GroqLLM


def get_llm_client(settings: Settings = Depends(get_settings)) -> BaseLLM:
    """Instantiate the configured LLM wrapper based on LLM_PROVIDER in .env."""
    provider = settings.llm_provider.strip().lower()
    if provider == "groq":
        return GroqLLM(
            api_key=settings.groq_api_key,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            default_temperature=settings.llm_temperature,
        )
    if provider == "fake":
        return FakeLLM(model=settings.llm_model)
    raise ValueError(f"Unsupported LLM_PROVIDER '{settings.llm_provider}'")
