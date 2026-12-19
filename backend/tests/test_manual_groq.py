"""Optional manual smoke test for a real Groq API call (skipped by default).

Run manually with:
    $env:RUN_MANUAL_GROQ_TEST="1"; pytest -v -s tests/test_manual_groq.py
"""

import os

import pytest

from app.config import get_settings
from app.llm.base import ChatMessage
from app.llm.groq_client import GroqLLM


@pytest.mark.skipif(
    os.getenv("RUN_MANUAL_GROQ_TEST") != "1" or not get_settings().groq_api_key,
    reason="Manual Groq test skipped unless RUN_MANUAL_GROQ_TEST=1 and GROQ_API_KEY is set.",
)
def test_manual_groq_live_call() -> None:
    """Verify real Groq completion using model and API key from .env."""
    settings = get_settings()
    client = GroqLLM(
        api_key=settings.groq_api_key,
        model=settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
    response = client.generate(
        [
            ChatMessage(role="system", content="Reply in one short sentence."),
            ChatMessage(role="user", content="Confirm you are ready to assist IT support."),
        ]
    )
    assert response.provider == "groq"
    assert len(response.content) > 0
    assert response.usage.total_tokens > 0
