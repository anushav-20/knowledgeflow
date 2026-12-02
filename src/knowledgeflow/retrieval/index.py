from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from ..chunking import Chunker, build_chunker
from ..config import Settings
from ..embeddings import Embedder, build_embedder
from ..schemas import Chunk, Document
from .bm25 import BM25Index
from .vector_store import QdrantStore


@dataclass
class DocRecord:
    doc_id: str
    name: str
    title: str
    source_type: str
    n_sections: int
    n_chunks: int


class KnowledgeIndex:
    """The searchable knowledge base: a chunk registry, a BM25 index and a Qdrant collection kept in sync."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        chunker: Chunker | None = None,
        store: QdrantStore | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.embedder = embedder or build_embedder(self.settings)
        self.chunker = chunker or build_chunker(self.settings, self.embedder)
        self.store = store or QdrantStore(
            self.settings.collection, self.settings.qdrant_url, self.settings.qdrant_path
        )
        self.bm25 = BM25Index()
        self.chunks: list[Chunk] = []
        self.docs: dict[str, DocRecord] = {}
        self._by_id: dict[str, Chunk] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ writes
    def add_documents(self, documents: list[Document]) -> list[DocRecord]:
        with self._lock:
            records = []
            fresh: list[Chunk] = []
            for document in documents:
                if document.doc_id in self.docs:
                    self._drop(document.doc_id, reindex=False)
                new_chunks = self.chunker.chunk(document)
                fresh.extend(new_chunks)
                self.chunks.extend(new_chunks)
                record = DocRecord(
                    document.doc_id,
                    document.name,
                    document.title,
                    document.source_type,
                    len(document.sections),
                    len(new_chunks),
                )
                self.docs[document.doc_id] = record
                records.append(record)
            self._reindex(fresh)
            return records

    def remove_document(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.docs:
                return False
            self._drop(doc_id, reindex=True)
            return True

    def _drop(self, doc_id: str, reindex: bool) -> None:
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        self.docs.pop(doc_id, None)
        if reindex:
            if self.embedder.requires_fit:
                self._reindex([])
            else:
                self.store.delete_document(doc_id)
                self._reindex([])
        elif not self.embedder.requires_fit:
            self.store.delete_document(doc_id)

    def _reindex(self, fresh: list[Chunk]) -> None:
        self._by_id = {c.chunk_id: c for c in self.chunks}
        texts = [c.context_text for c in self.chunks]
        self.bm25.build(texts)
        if not self.chunks:
            if self.store.client.collection_exists(self.store.collection):
                self.store.client.delete_collection(self.store.collection)
            return
        if self.embedder.requires_fit:
            self.embedder.fit(texts)
            self.store.recreate(self.embedder.dim)
            self.store.upsert(self.chunks, self.embedder.embed_documents(texts))
        else:
            self.store.ensure(self.embedder.dim)
            if fresh:
                self.store.upsert(fresh, self.embedder.embed_documents([c.context_text for c in fresh]))

    # ------------------------------------------------------------------ reads
    def search_vector(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        hits = self.store.search(self.embedder.embed_query(query), k)
        return [(self._by_id[cid], score) for cid, score in hits if cid in self._by_id]

    def search_bm25(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        return [(self.chunks[i], score) for i, score in self.bm25.search(query, k)]

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def list_documents(self) -> list[DocRecord]:
        return list(self.docs.values())

    def __len__(self) -> int:
        return len(self.chunks)

    # ------------------------------------------------------------------ persistence
    def save(self) -> None:
        path = Path(self.settings.data_dir)
        path.mkdir(parents=True, exist_ok=True)
        with (path / "registry.jsonl").open("w", encoding="utf-8") as fh:
            for record in self.docs.values():
                fh.write(json.dumps({"kind": "doc", **asdict(record)}) + "\n")
            for chunk in self.chunks:
                fh.write(json.dumps({"kind": "chunk", **chunk.to_dict()}) + "\n")

    def load(self) -> int:
        registry = Path(self.settings.data_dir) / "registry.jsonl"
        if not registry.exists():
            return 0
        with self._lock:
            self.chunks, self.docs = [], {}
            for line in registry.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                kind = row.pop("kind")
                if kind == "doc":
                    self.docs[row["doc_id"]] = DocRecord(**row)
                else:
                    self.chunks.append(Chunk.from_dict(row))
            persisted = self.store.count() == len(self.chunks) and not self.embedder.requires_fit
            self._reindex([] if persisted else list(self.chunks))
            return len(self.chunks)
