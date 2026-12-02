from __future__ import annotations

from abc import ABC, abstractmethod

from ..config import Settings
from ..embeddings import Embedder, HashingEmbedder
from ..schemas import Chunk, Document


class Chunker(ABC):
    name = "chunker"

    @abstractmethod
    def chunk(self, document: Document) -> list[Chunk]: ...


def make_chunk(document: Document, index: int, text: str, section: str, page: int | None) -> Chunk:
    return Chunk(
        chunk_id=f"{document.doc_id}-{index:03d}",
        doc_id=document.doc_id,
        doc_name=document.name,
        text=text.strip(),
        section=section,
        page=page,
        index=index,
    )


def build_chunker(
    settings: Settings, embedder: Embedder | None = None, strategy: str | None = None
) -> Chunker:
    from .fixed import FixedSizeChunker
    from .recursive import RecursiveChunker
    from .semantic import SemanticChunker

    strategy = (strategy or settings.chunking).lower()
    if strategy == "fixed":
        return FixedSizeChunker(settings.chunk_words, settings.chunk_overlap_words)
    if strategy == "recursive":
        return RecursiveChunker(settings.chunk_words, settings.chunk_overlap_words)
    if strategy == "semantic":
        # Corpus-fitted embedders (LSA) cannot be used for topic-shift detection before the corpus exists.
        topic_embedder = embedder if embedder is not None and not embedder.requires_fit else HashingEmbedder()
        return SemanticChunker(topic_embedder, max_words=settings.chunk_words * 2)
    raise ValueError(f"Unknown chunking strategy '{strategy}'")
