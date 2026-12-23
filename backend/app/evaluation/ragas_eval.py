"""Custom Ragas 0.2.x wrappers around BaseLLM (Groq/Fake) and SentenceTransformer embeddings."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import Callbacks
from langchain_core.outputs import Generation, LLMResult
from langchain_core.prompt_values import PromptValue
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import BaseRagasEmbeddings
from ragas.llms import BaseRagasLLM
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
from ragas.run_config import RunConfig

from app.llm.base import BaseLLM, ChatMessage
from app.retrieval.embeddings import encode_query, encode_texts


def _prompt_to_chat_messages(prompt: PromptValue) -> list[ChatMessage]:
    """Convert a LangChain PromptValue into provider-agnostic ChatMessage items."""
    try:
        lc_msgs = prompt.to_messages()
        converted: list[ChatMessage] = []
        for m in lc_msgs:
            msg_type = getattr(m, "type", "human")
            role = (
                "system"
                if msg_type == "system"
                else "assistant"
                if msg_type in {"ai", "assistant"}
                else "user"
            )
            converted.append(ChatMessage(role=role, content=str(m.content)))
        if converted:
            return converted
    except Exception:
        pass
    return [ChatMessage(role="user", content=prompt.to_string())]


class EnterpriseRagasLLM(BaseRagasLLM):
    """Bridge any BaseLLM (e.g. CachedRateLimitedLLM wrapping GroqLLM) to Ragas."""

    def __init__(self, llm: BaseLLM) -> None:
        super().__init__()
        self.llm = llm

    def generate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: float = 1e-8,
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
    ) -> LLMResult:
        _ = (stop, callbacks)
        messages = _prompt_to_chat_messages(prompt)
        generations: list[Generation] = []
        for _ in range(max(1, n)):
            resp = self.llm.generate(
                messages,
                temperature=0.0 if temperature <= 1e-6 else temperature,
            )
            generations.append(Generation(text=resp.content))
        return LLMResult(generations=[generations])

    async def agenerate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: float | None = None,
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
    ) -> LLMResult:
        resolved_temp = 1e-8 if temperature is None else temperature
        return await asyncio.to_thread(
            self.generate_text,
            prompt,
            n,
            resolved_temp,
            stop,
            callbacks,
        )

    def is_finished(self, response: LLMResult) -> bool:
        return bool(response.generations)


class EnterpriseRagasEmbeddings(BaseRagasEmbeddings):
    """Bridge local SentenceTransformer embeddings into Ragas without OpenAI."""

    def __init__(self, model_name: str | None = None) -> None:
        super().__init__()
        self.model_name = model_name

    def embed_query(self, text: str) -> list[float]:
        return encode_query(text, model_name=self.model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return encode_texts(texts, model_name=self.model_name)

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_documents, texts)


@dataclass(frozen=True)
class RagasScoreSummary:
    """Aggregated Ragas metric averages without NaN values."""

    sample_count: int
    faithfulness: float | None
    answer_relevancy: float | None
    context_precision: float | None
    context_recall: float | None


def _clean_nan_mean(values: list[Any]) -> float | None:
    valid = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


def run_ragas_evaluation(
    samples: list[dict[str, Any]],
    *,
    judge_llm: BaseLLM,
    embedding_model: str | None = None,
    max_workers: int = 1,
    show_progress: bool = False,
) -> RagasScoreSummary:
    """Evaluate answerable RAG outputs using Ragas faithfulness, relevancy, and context metrics."""
    if not samples:
        return RagasScoreSummary(
            sample_count=0,
            faithfulness=None,
            answer_relevancy=None,
            context_precision=None,
            context_recall=None,
        )

    st_samples = [
        SingleTurnSample(
            user_input=str(item["user_input"]),
            response=str(item["response"]),
            retrieved_contexts=[str(c) for c in item["retrieved_contexts"]],
            reference=str(item["reference"]),
        )
        for item in samples
    ]
    dataset = EvaluationDataset(samples=st_samples)

    ragas_llm = EnterpriseRagasLLM(judge_llm)
    ragas_emb = EnterpriseRagasEmbeddings(model_name=embedding_model)
    run_cfg = RunConfig(
        max_workers=max(1, max_workers),
        max_retries=4,
        max_wait=60,
        timeout=90,
    )

    f_scores: list[Any] = []
    ar_scores: list[Any] = []
    cp_scores: list[Any] = []
    cr_scores: list[Any] = []

    for idx, sample in enumerate(st_samples, start=1):
        print(f"Ragas sample {idx}/{len(st_samples)}", flush=True)
        result = evaluate(
            dataset=EvaluationDataset(samples=[sample]),
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=ragas_llm,
            embeddings=ragas_emb,
            run_config=run_cfg,
            raise_exceptions=False,
            show_progress=show_progress,
        )
        df = result.to_pandas()
        if "faithfulness" in df:
            f_scores.extend(df["faithfulness"].tolist())
        if "answer_relevancy" in df:
            ar_scores.extend(df["answer_relevancy"].tolist())
        if "context_precision" in df:
            cp_scores.extend(df["context_precision"].tolist())
        if "context_recall" in df:
            cr_scores.extend(df["context_recall"].tolist())

    return RagasScoreSummary(
        sample_count=len(st_samples),
        faithfulness=_clean_nan_mean(f_scores),
        answer_relevancy=_clean_nan_mean(ar_scores),
        context_precision=_clean_nan_mean(cp_scores),
        context_recall=_clean_nan_mean(cr_scores),
    )
