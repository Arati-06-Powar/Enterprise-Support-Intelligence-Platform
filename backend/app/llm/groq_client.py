"""Groq chat completion wrapper with timeout, retries, and token usage tracking."""

import time

import httpx

from app.llm.base import BaseLLM, ChatMessage, LLMError, LLMResponse, TokenUsage

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class GroqLLM(BaseLLM):
    """Provider-agnostic BaseLLM implementation backed by Groq's OpenAI-compatible API."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        default_temperature: float = 0.1,
        retry_backoff_seconds: float = 0.5,
        endpoint_url: str = GROQ_CHAT_COMPLETIONS_URL,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.default_temperature = default_temperature
        self.retry_backoff_seconds = retry_backoff_seconds
        self.endpoint_url = endpoint_url

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Call Groq chat completions with timeout and bounded retries."""
        if not self.api_key:
            raise LLMError(
                "GROQ_API_KEY is not set. Configure GROQ_API_KEY in your .env file."
            )
        if not self.model:
            raise LLMError("LLM_MODEL is not configured.")

        payload: dict[str, object] = {
            "model": self.model,
            "messages": [msg.model_dump() for msg in messages],
            "temperature": self.default_temperature if temperature is None else temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    response = client.post(
                        self.endpoint_url,
                        headers=headers,
                        json=payload,
                    )

                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    headers = getattr(response, "headers", None) or {}
                    retry_after_raw = headers.get("retry-after")
                    wait_seconds = self.retry_backoff_seconds * (2**attempt)
                    if retry_after_raw:
                        try:
                            wait_seconds = max(wait_seconds, min(65.0, float(retry_after_raw)))
                        except ValueError:
                            pass
                    time.sleep(wait_seconds)
                    continue

                if response.status_code >= 400:
                    raise LLMError(
                        f"Groq API error (HTTP {response.status_code}): {response.text[:300]}"
                    )

                data = response.json()
                choices = data.get("choices") or []
                if not choices:
                    raise LLMError("Groq API returned no completion choices.")

                content = (choices[0].get("message") or {}).get("content") or ""
                raw_usage = data.get("usage") or {}
                usage = TokenUsage(
                    prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
                    completion_tokens=int(raw_usage.get("completion_tokens", 0)),
                    total_tokens=int(raw_usage.get("total_tokens", 0)),
                )
                return LLMResponse(
                    content=content.strip(),
                    model=str(data.get("model") or self.model),
                    provider="groq",
                    usage=usage,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_seconds * (attempt + 1))
                    continue
                raise LLMError(f"Groq request failed after retries: {type(exc).__name__}") from exc

        raise LLMError(f"Groq request failed: {last_error}")
