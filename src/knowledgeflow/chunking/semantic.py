from __future__ import annotations

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.core.schema import Document as LlamaDocument

from ..embeddings import Embedder
from ..schemas import Chunk, Document
from ..textutils import count_words, split_sentences
from .base import Chunker, make_chunk
from .recursive import RecursiveChunker


def _split_keep_space(text: str) -> list[str]:
    """LlamaIndex re-joins sentences with an empty string, so every sentence keeps a trailing space."""
    return [f"{s} " for s in split_sentences(text)]


class _EmbedderAdapter(BaseEmbedding):
    """Lets LlamaIndex's semantic splitter use any KnowledgeFlow ``Embedder``."""

    _embedder: Embedder

    def __init__(self, embedder: Embedder) -> None:
        super().__init__(model_name=f"kf-{embedder.name}")
        self._embedder = embedder

    @classmethod
    def class_name(cls) -> str:
        return "KnowledgeFlowEmbedderAdapter"

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embedder.embed_query(query).tolist()

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embedder.embed_documents([text])[0].tolist()

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed_documents(texts).tolist()


class SemanticChunker(Chunker):
    """Topic-aware chunking using LlamaIndex's ``SemanticSplitterNodeParser``.

    Sentences are embedded, and a new chunk starts where the embedding distance between neighbouring sentence
    groups jumps above a percentile threshold (a topic shift). It runs over the whole document, ignoring
    section headings, so it can group sentences that belong together or split a long section. Oversized
    chunks are re-split with the recursive chunker.
    """

    name = "semantic"

    def __init__(
        self, embedder: Embedder, buffer_size: int = 1, percentile: int = 85, max_words: int = 220
    ) -> None:
        self._parser = SemanticSplitterNodeParser(
            buffer_size=buffer_size,
            breakpoint_percentile_threshold=percentile,
            embed_model=_EmbedderAdapter(embedder),
            sentence_splitter=_split_keep_space,
        )
        self.max_words = max_words

    def chunk(self, document: Document) -> list[Chunk]:
        # Build the text and remember where each section starts so chunks can be mapped back to headings.
        text_parts: list[str] = []
        starts: list[tuple[int, int]] = []
        cursor = 0
        for i, section in enumerate(document.sections):
            starts.append((cursor, i))
            text_parts.append(section.text)
            cursor += len(section.text) + 1
        full_text = " ".join(text_parts)

        nodes = self._parser.get_nodes_from_documents([LlamaDocument(text=full_text)])
        chunks: list[Chunk] = []
        search_from = 0
        for node in nodes:
            body = node.get_content().strip()
            if not body:
                continue
            at = full_text.find(body[:60], search_from)
            if at < 0:
                at = search_from
            search_from = max(search_from, at)
            section = document.sections[max(i for pos, i in starts if pos <= at)]
            if count_words(body) > self.max_words:
                sub_doc = Document(
                    document.doc_id,
                    document.name,
                    document.source_type,
                    [type(section)(section.heading, body, section.page)],
                )
                for sub in RecursiveChunker(self.max_words // 2, 10).chunk(sub_doc):
                    chunks.append(make_chunk(document, len(chunks), sub.text, section.heading, section.page))
            else:
                chunks.append(make_chunk(document, len(chunks), body, section.heading, section.page))
        return chunks


__all__ = ["SemanticChunker"]
