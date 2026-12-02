"""Adaptive RAG: choose a retrieval strategy from the query analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .query.analyzer import QueryAnalysis, QueryType
from .retrieval.retriever import RetrievalParams


@dataclass
class RetrievalPlan:
    name: str
    retrieve: bool = True
    params: RetrievalParams = None  # type: ignore[assignment]
    top_k: int = 5
    rerank: bool = True
    rewrite: bool = True
    decompose: bool = False
    compress: bool = True

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        return data


class AdaptivePlanner:
    """Maps a query type to a plan. Cheap queries skip expensive stages; hard queries get all of them.

    | type        | retrieval                               | rerank | decompose |
    |-------------|-----------------------------------------|--------|-----------|
    | chitchat    | none                                    |   -    |     -     |
    | lookup      | hybrid, 10 candidates, BM25 weighted up |   no   |    no     |
    | standard    | hybrid, 20 candidates                   |  yes   |    no     |
    | comparative | hybrid per sub-question, 20 each        |  yes   |   yes     |
    | multi_part  | hybrid per sub-question, 20 each        |  yes   |   yes     |
    """

    def plan(self, analysis: QueryAnalysis, top_k: int = 5) -> RetrievalPlan:
        qtype = analysis.query_type
        if qtype is QueryType.CHITCHAT:
            return RetrievalPlan(
                "no_retrieval",
                retrieve=False,
                params=RetrievalParams(),
                top_k=0,
                rerank=False,
                rewrite=False,
                compress=False,
            )
        if qtype is QueryType.LOOKUP:
            sparse_weight = 1.5 if analysis.features.get("identifiers") else 1.0
            return RetrievalPlan(
                "lookup",
                params=RetrievalParams(candidate_k=10, sparse_weight=sparse_weight),
                top_k=min(top_k, 3),
                rerank=False,
            )
        if qtype is QueryType.STANDARD:
            return RetrievalPlan("standard", params=RetrievalParams(candidate_k=20), top_k=top_k)
        return RetrievalPlan(
            qtype.value, params=RetrievalParams(candidate_k=20), top_k=max(top_k, 8), decompose=True
        )
