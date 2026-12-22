"""Disk-backed LLM cache and rate-limit-aware wrapper for resumable evaluations."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

from app.llm.base import BaseLLM, ChatMessage, LLMError, LLMResponse, TokenUsage


class RateLimitPacer:
    """Thread-safe minimum-interval pacer to respect provider RPM/TPM limits."""

    def __init__(self, min_interval_seconds: float = 0.0) -> None:
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._lock = threading.Lock()
        self._last_call_ts = 0.0

    def wait_turn(self) -> None:
        """Block briefly so consecutive API calls stay within the configured interval."""
        if self.min_interval_seconds <= 0:
            return
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call_ts
            if elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)
            self._last_call_ts = time.monotonic()


class DiskLLMCache:
    """Persistent JSON cache keyed by SHA-256 of model/provider/temperature/messages."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        if self.cache_path.exists():
            try:
                loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._entries = loaded
            except (json.JSONDecodeError, OSError):
                self._entries = {}

    @staticmethod
    def build_key(
        *,
        provider: str,
        model: str,
        temperature: float | None,
        max_tokens: int | None,
        messages: list[ChatMessage],
    ) -> str:
        payload = {
            "provider": provider,
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [m.model_dump() for m in messages],
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key: str) -> LLMResponse | None:
        with self._lock:
            raw = self._entries.get(key)
        if not raw:
            return None
        return LLMResponse.model_validate(raw)

    def put(self, key: str, response: LLMResponse) -> None:
        with self._lock:
            self._entries[key] = response.model_dump()
            # Atomic write prevents partial JSON if a run is interrupted mid-batch.
            tmp_path = self.cache_path.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(self._entries, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp_path.replace(self.cache_path)


class CachedRateLimitedLLM(BaseLLM):
    """Wraps any BaseLLM with disk caching, RPM pacing, and exponential backoff retries."""

    def __init__(
        self,
        inner: BaseLLM,
        *,
        cache: DiskLLMCache | None = None,
        provider_label: str = "groq",
        model_label: str = "",
        min_interval_seconds: float = 0.0,
        max_backoff_attempts: int = 4,
        base_backoff_seconds: float = 2.0,
    ) -> None:
        self.inner = inner
        self.cache = cache
        self.provider_label = provider_label
        self.model_label = model_label
        self.pacer = RateLimitPacer(min_interval_seconds=min_interval_seconds)
        self.max_backoff_attempts = max(0, int(max_backoff_attempts))
        self.base_backoff_seconds = max(0.1, float(base_backoff_seconds))
        self.cache_hits = 0
        self.cache_misses = 0

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        cache_key: str | None = None
        if self.cache is not None:
            cache_key = self.cache.build_key(
                provider=self.provider_label,
                model=self.model_label,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=messages,
            )
            cached = self.cache.get(cache_key)
            if cached is not None:
                self.cache_hits += 1
                # Cached responses preserve original content while reporting zero marginal API call.
                return cached

        self.cache_misses += 1
        last_exc: Exception | None = None
        for attempt in range(self.max_backoff_attempts + 1):
            self.pacer.wait_turn()
            try:
                resp = self.inner.generate(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                if self.cache is not None and cache_key is not None:
                    self.cache.put(cache_key, resp)
                return resp
            except LLMError as exc:
                last_exc = exc
                lowered = str(exc).lower()
                is_rate_or_transient = any(
                    tok in lowered
                    for tok in (
                        "429",
                        "500",
                        "502",
                        "503",
                        "504",
                        "timeout",
                        "rate",
                        "connecterror",
                        "connection",
                    )
                )
                if not is_rate_or_transient or attempt >= self.max_backoff_attempts:
                    raise
                sleep_s = min(60.0, self.base_backoff_seconds * (2**attempt))
                time.sleep(sleep_s)

        raise LLMError(f"LLM evaluation call failed after retries: {last_exc}")


def estimate_query_cost_usd(
    usage: TokenUsage | dict[str, int],
    *,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    """Compute estimated USD cost from prompt/completion tokens and configured rates."""
    if isinstance(usage, dict):
        p_toks = int(usage.get("prompt_tokens", 0))
        c_toks = int(usage.get("completion_tokens", 0))
    else:
        p_toks = int(usage.prompt_tokens)
        c_toks = int(usage.completion_tokens)
    return round(
        (p_toks / 1_000_000.0) * input_cost_per_1m
        + (c_toks / 1_000_000.0) * output_cost_per_1m,
        8,
    )
