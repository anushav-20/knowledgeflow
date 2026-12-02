from __future__ import annotations

from ..schemas import Chunk, Document
from .base import Chunker, make_chunk


class FixedSizeChunker(Chunker):
    """Baseline: a sliding window of N words over the whole document, ignoring sentences and sections.

    Section and page metadata come from the section that contains the first word of each window.
    """

    name = "fixed"

    def __init__(self, size_words: int = 110, overlap_words: int = 20) -> None:
        if overlap_words >= size_words:
            raise ValueError("overlap must be smaller than the chunk size")
        self.size = size_words
        self.overlap = overlap_words

    def chunk(self, document: Document) -> list[Chunk]:
        words: list[tuple[str, int]] = []
        for s_index, section in enumerate(document.sections):
            words.extend((w, s_index) for w in section.text.split())
        chunks: list[Chunk] = []
        step = self.size - self.overlap
        for start in range(0, len(words), step):
            window = words[start : start + self.size]
            if not window:
                break
            section = document.sections[window[0][1]]
            chunks.append(
                make_chunk(
                    document, len(chunks), " ".join(w for w, _ in window), section.heading, section.page
                )
            )
            if start + self.size >= len(words):
                break
        return chunks
