"""Optional RAGAS evaluation (faithfulness, answer relevancy, context precision, context recall).

RAGAS scores answers with a *judge LLM*, so it needs an API key or a local model; it is not part of the
offline experiment suite. Install the extra (``pip install 'knowledgeflow[ragas]'``), set a key and run
``knowledgeflow eval --ragas``.
"""

from __future__ import annotations

import os
from typing import Any

from ..config import Settings
from ..pipeline import KnowledgeFlow, PipelineConfig
from .dataset import QAItem


class RagasUnavailable(RuntimeError):
    pass


def collect_samples(
    flow: KnowledgeFlow, items: list[QAItem], cfg: PipelineConfig | None = None
) -> list[dict[str, Any]]:
    """Run the pipeline over the questions and shape the output the way RAGAS expects."""
    samples = []
    for item in items:
        if not item.answerable:
            continue
        result = flow.query(item.question, config=cfg)
        samples.append(
            {
                "user_input": item.question,
                "retrieved_contexts": [b.text for b in result.contexts],
                "response": result.answer,
                "reference": item.reference_answer,
            }
        )
    return samples


def run_ragas(samples: list[dict[str, Any]], settings: Settings) -> dict[str, float]:
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )
    except ImportError as exc:  # pragma: no cover - exercised only with the extra installed
        raise RagasUnavailable("Install the 'ragas' extra: pip install 'knowledgeflow[ragas]'") from exc

    llm, embeddings = _judge_models(settings)
    metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()]
    result = evaluate(EvaluationDataset.from_list(samples), metrics=metrics, llm=llm, embeddings=embeddings)
    frame = result.to_pandas()
    return {col: float(frame[col].mean()) for col in frame.columns if frame[col].dtype.kind in "fi"}


def _judge_models(settings: Settings):  # pragma: no cover - needs network + keys
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    if os.environ.get("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        return LangchainLLMWrapper(ChatOpenAI(model=settings.openai_model)), LangchainEmbeddingsWrapper(
            OpenAIEmbeddings()
        )
    if os.environ.get("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic
        from langchain_huggingface import HuggingFaceEmbeddings

        return (
            LangchainLLMWrapper(ChatAnthropic(model=settings.anthropic_model)),
            LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=settings.embedding_model)),
        )
    raise RagasUnavailable(
        "Set OPENAI_API_KEY, or ANTHROPIC_API_KEY (plus langchain-anthropic and langchain-huggingface)"
    )
