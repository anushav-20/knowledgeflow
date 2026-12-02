from __future__ import annotations

import atexit
import contextlib
import uuid

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from ..schemas import Chunk


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantStore:
    """Thin wrapper over Qdrant: a server (``url``), an embedded file-backed store (``path``) or memory."""

    def __init__(self, collection: str = "knowledgeflow", url: str = "", path: str = "") -> None:
        self.collection = collection
        if url:
            self.client = QdrantClient(url=url)
        elif path:
            self.client = QdrantClient(path=path)
        else:
            self.client = QdrantClient(":memory:")
        atexit.register(self.close)

    def close(self) -> None:
        with contextlib.suppress(Exception):  # already closed, or the interpreter is shutting down
            self.client.close()

    def recreate(self, dim: int) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE)
        )

    def ensure(self, dim: int) -> None:
        if not self.client.collection_exists(self.collection):
            self.recreate(dim)

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        points = [
            qm.PointStruct(id=_point_id(c.chunk_id), vector=vectors[i].tolist(), payload=c.to_dict())
            for i, c in enumerate(chunks)
        ]
        for start in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[start : start + 256])

    def delete_document(self, doc_id: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])
            ),
        )

    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        response = self.client.query_points(
            self.collection, query=vector.tolist(), limit=k, with_payload=["chunk_id"]
        )
        return [(p.payload["chunk_id"], float(p.score)) for p in response.points]

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return int(self.client.count(self.collection, exact=True).count)
