from __future__ import annotations

from dataclasses import dataclass

from ..schemas import Retrieved
from .hybrid import reciprocal_rank_fusion, weighted_fusion
from .index import KnowledgeIndex


@dataclass
class RetrievalParams:
    mode: str = "hybrid"  # vector | bm25 | hybrid
    fusion: str = "rrf"  # rrf | weighted
    candidate_k: int = 20
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    alpha: float = 0.5  # weighted fusion only


class Retriever:
    """Dense (Qdrant), sparse (BM25) or hybrid retrieval over a ``KnowledgeIndex``."""

    def __init__(self, index: KnowledgeIndex) -> None:
        self.index = index

    def retrieve(self, query: str, k: int, params: RetrievalParams | None = None) -> list[Retrieved]:
        params = params or RetrievalParams()
        n = max(k, params.candidate_k)
        if params.mode == "vector":
            return [
                Retrieved(c, s, "vector", {"vector": r})
                for r, (c, s) in enumerate(self.index.search_vector(query, n), 1)
            ][:k]
        if params.mode == "bm25":
            return [
                Retrieved(c, s, "bm25", {"bm25": r})
                for r, (c, s) in enumerate(self.index.search_bm25(query, n), 1)
            ][:k]

        dense = self.index.search_vector(query, n)
        sparse = self.index.search_bm25(query, n)
        by_id = {c.chunk_id: c for c, _ in dense} | {c.chunk_id: c for c, _ in sparse}
        ranks = {
            "vector": {c.chunk_id: r for r, (c, _) in enumerate(dense, 1)},
            "bm25": {c.chunk_id: r for r, (c, _) in enumerate(sparse, 1)},
        }
        if params.fusion == "weighted":
            fused = weighted_fusion(
                {c.chunk_id: s for c, s in dense}, {c.chunk_id: s for c, s in sparse}, params.alpha
            )
        else:
            fused = reciprocal_rank_fusion(
                [[c.chunk_id for c, _ in dense], [c.chunk_id for c, _ in sparse]],
                weights=[params.dense_weight, params.sparse_weight],
            )
        return [
            Retrieved(by_id[cid], score, "hybrid", {m: r[cid] for m, r in ranks.items() if cid in r})
            for cid, score in fused[:k]
        ]

    def retrieve_many(
        self, queries: list[str], k: int, params: RetrievalParams | None = None
    ) -> list[Retrieved]:
        """Retrieve for several (sub-)queries and merge the lists with RRF, so every sub-question gets a say."""
        if len(queries) == 1:
            return self.retrieve(queries[0], k, params)
        per_query = [self.retrieve(q, k, params) for q in queries]
        by_id = {r.chunk.chunk_id: r for results in per_query for r in results}
        fused = reciprocal_rank_fusion([[r.chunk.chunk_id for r in results] for results in per_query])
        return [Retrieved(by_id[cid].chunk, score, "hybrid", by_id[cid].ranks) for cid, score in fused[:k]]
