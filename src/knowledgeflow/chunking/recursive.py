from __future__ import annotations

from ..schemas import Chunk, Document
from ..textutils import count_words, split_sentences
from .base import Chunker, make_chunk


class RecursiveChunker(Chunker):
    """Structure-aware chunking: sections first, then sentences, packed up to a word budget.

    * Chunks never cross a section boundary, so each chunk has one heading and (for PDFs) one page.
    * Sentences are never cut in half. A sentence longer than the budget is split on word boundaries.
    * The last sentence(s) of a chunk are repeated at the start of the next one (up to ``overlap_words``)
      so facts that straddle a boundary stay retrievable.
    """

    name = "recursive"

    def __init__(self, size_words: int = 110, overlap_words: int = 20) -> None:
        if overlap_words >= size_words:
            raise ValueError("overlap must be smaller than the chunk size")
        self.size = size_words
        self.overlap = overlap_words

    def _split_long(self, sentence: str) -> list[str]:
        words = sentence.split()
        return [" ".join(words[i : i + self.size]) for i in range(0, len(words), self.size)]

    def chunk(self, document: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in document.sections:
            sentences: list[str] = []
            for sentence in split_sentences(section.text):
                sentences.extend(
                    self._split_long(sentence) if count_words(sentence) > self.size else [sentence]
                )
            current: list[str] = []
            current_words = 0
            for sentence in sentences:
                n = count_words(sentence)
                if current and current_words + n > self.size:
                    chunks.append(
                        make_chunk(document, len(chunks), " ".join(current), section.heading, section.page)
                    )
                    current, current_words = self._overlap_tail(current)
                current.append(sentence)
                current_words += n
            if current:
                chunks.append(
                    make_chunk(document, len(chunks), " ".join(current), section.heading, section.page)
                )
        return chunks

    def _overlap_tail(self, sentences: list[str]) -> tuple[list[str], int]:
        tail: list[str] = []
        words = 0
        for sentence in reversed(sentences):
            n = count_words(sentence)
            if words + n > self.overlap:
                break
            tail.insert(0, sentence)
            words += n
        return tail, words
