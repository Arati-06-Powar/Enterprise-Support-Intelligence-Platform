"""Provider-agnostic LLM interfaces and response schemas."""

from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, Field


class LLMError(RuntimeError):
    """Raised when an LLM provider request fails or is misconfigured."""


class ChatMessage(BaseModel):
    """Single message in an LLM chat completion prompt."""

    role: Literal["system", "user", "assistant"]
    content: str


class TokenUsage(BaseModel):
    """Token consumption reported by the LLM provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    """Normalized LLM output across providers."""

    content: str
    model: str
    provider: str
    usage: TokenUsage = Field(default_factory=TokenUsage)


class BaseLLM(ABC):
    """Abstract base class for provider-agnostic chat completion wrappers."""

    @abstractmethod
    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a completion for the given list of ChatMessages."""
