"""Deterministic FakeLLM test double for fast, offline automated tests."""

from collections.abc import Callable

from app.llm.base import BaseLLM, ChatMessage, LLMResponse, TokenUsage


class FakeLLM(BaseLLM):
    """Test LLM double recording prompt calls and returning deterministic answers."""

    def __init__(
        self,
        response_text: str | None = None,
        responder: Callable[[list[ChatMessage]], str] | None = None,
        model: str = "fake-llm-model",
    ) -> None:
        self.response_text = response_text
        self.responder = responder
        self.model = model
        self.calls: list[list[ChatMessage]] = []

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Record messages and return a deterministic completion with mock token counts."""
        self.calls.append(messages)

        if self.responder is not None:
            content = self.responder(messages)
        elif self.response_text is not None:
            content = self.response_text
        else:
            content = (
                "Based on the retrieved company policy documents, please follow the documented "
                "procedure [1]."
            )

        prompt_tokens = sum(len(msg.content.split()) for msg in messages)
        completion_tokens = len(content.split())
        return LLMResponse(
            content=content,
            model=self.model,
            provider="fake",
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )
