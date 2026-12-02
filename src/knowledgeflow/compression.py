"""Context compression: drop irrelevant passages and sentences before they reach the LLM."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .embeddings import Embedder
from .schemas import ContextBlock, Retrieved
from .textutils import content_terms, count_tokens, split_sentences


@dataclass
class CompressionResult:
    blocks: list[ContextBlock]
    tokens_before: int
    tokens_after: int
    dropped_chunks: int = 0
    sentences_before: int = 0
    sentences_after: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def ratio(self) -> float:
        return 1.0 - (self.tokens_after / self.tokens_before) if self.tokens_before else 0.0


class ContextCompressor:
    """Sentence-level extractive compression.

    Every sentence of every retrieved chunk is scored against the query with an idf-weighted term coverage
    (lexical) and an embedding cosine (semantic), min-max normalised and averaged. Then:

    * a sentence is kept if it scores at least ``sentence_ratio`` of the best sentence *in its chunk*,
    * a chunk is dropped entirely if its best sentence scores below ``chunk_ratio`` of the best sentence overall.
    """

    def __init__(
        self,
        embedder: Embedder,
        idf: Callable[[str], float] | None = None,
        sentence_ratio: float = 0.5,
        chunk_ratio: float = 0.25,
    ) -> None:
        self.embedder = embedder
        self._idf = idf or (lambda term: 1.0)
        self.sentence_ratio = sentence_ratio
        self.chunk_ratio = chunk_ratio

    def _lexical(self, query_terms: set[str], sentence: str) -> float:
        total = sum(self._idf(t) for t in query_terms) or 1.0
        return sum(self._idf(t) for t in query_terms & set(content_terms(sentence))) / total

    def compress(self, query: str, retrieved: list[Retrieved]) -> CompressionResult:
        tokens_before = sum(count_tokens(r.chunk.text) for r in retrieved)
        per_chunk = [split_sentences(r.chunk.text) or [r.chunk.text] for r in retrieved]
        flat = [s for sentences in per_chunk for s in sentences]
        if not flat:
            return CompressionResult([], 0, 0)

        q_terms = set(content_terms(query))
        lexical = np.array([self._lexical(q_terms, s) for s in flat])
        semantic = np.clip(self.embedder.embed_documents(flat) @ self.embedder.embed_query(query), 0.0, None)

        def norm(values: np.ndarray) -> np.ndarray:
            span = values.max() - values.min()
            return (values - values.min()) / span if span > 1e-9 else np.ones_like(values)

        combined = 0.5 * norm(lexical) + 0.5 * norm(semantic)
        global_best = float(combined.max())

        blocks: list[ContextBlock] = []
        dropped = kept_sentences = 0
        cursor = 0
        for r, sentences in zip(retrieved, per_chunk, strict=True):
            scores = combined[cursor : cursor + len(sentences)]
            cursor += len(sentences)
            if float(scores.max()) < self.chunk_ratio * global_best:
                dropped += 1
                continue
            keep = [
                s
                for s, sc in zip(sentences, scores, strict=True)
                if sc >= self.sentence_ratio * float(scores.max())
            ]
            kept_sentences += len(keep)
            blocks.append(ContextBlock(len(blocks) + 1, r.chunk, " ".join(keep), r.score))
        tokens_after = sum(count_tokens(b.text) for b in blocks)
        return CompressionResult(blocks, tokens_before, tokens_after, dropped, len(flat), kept_sentences)


def passthrough(retrieved: list[Retrieved]) -> CompressionResult:
    """No compression: every retrieved chunk becomes a numbered context block unchanged."""
    blocks = [ContextBlock(i, r.chunk, r.chunk.text, r.score) for i, r in enumerate(retrieved, start=1)]
    tokens = sum(count_tokens(b.text) for b in blocks)
    return CompressionResult(blocks, tokens, tokens)
