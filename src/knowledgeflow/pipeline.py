"""The KnowledgeFlow pipeline: analyse → rewrite → retrieve → rerank → compress → generate → cite → verify."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from .adaptive import AdaptivePlanner, RetrievalPlan
from .compression import CompressionResult, ContextCompressor, passthrough
from .config import Settings
from .generation import (
    Answerer,
    Citation,
    ExtractiveAnswerer,
    LLMAnswerer,
    build_citations,
    build_llm,
    ensure_citations,
)
from .generation.answerer import NO_ANSWER
from .generation.llm import LLM
from .ingestion import load_bytes, load_directory, load_path
from .query import QueryAnalysis, QueryAnalyzer, QueryRewriter, RewrittenQuery, decompose
from .retrieval import KnowledgeIndex, Reranker, build_reranker
from .retrieval.hybrid import reciprocal_rank_fusion
from .retrieval.index import DocRecord
from .retrieval.retriever import RetrievalParams, Retriever
from .schemas import ContextBlock, Retrieved
from .textutils import content_terms, count_tokens, split_sentences
from .verification import FaithfulnessChecker, FaithfulnessReport
from .verification.faithfulness import strip_markers

CHITCHAT_REPLY = "Hello! Ask me a question about the uploaded documents and I will answer with citations."
EMPTY_REPLY = "No documents have been uploaded yet. Upload some documents first."


@dataclass
class PipelineConfig:
    """Switches for every stage. The experiments toggle these one at a time."""

    adaptive: bool = True  # choose the plan from the query; if False the fields below are used as given
    mode: str = "hybrid"  # vector | bm25 | hybrid   (non-adaptive only)
    fusion: str = "rrf"  # rrf | weighted             (non-adaptive only)
    candidate_k: int = 20  # (non-adaptive only)
    decompose: bool = False  # (non-adaptive only)
    top_k: int = 5
    rewrite: bool = True
    rerank: bool = True
    compress: bool = True
    verify: bool = True
    abstain: bool = True
    strip_unsupported: bool = False


@dataclass
class RetrievalOutcome:
    analysis: QueryAnalysis
    plan: RetrievalPlan
    rewritten: RewrittenQuery
    sub_queries: list[str]
    retrieved: list[Retrieved]
    candidates_seen: int
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class QueryResult:
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False
    outcome: RetrievalOutcome | None = None
    contexts: list[ContextBlock] = field(default_factory=list)
    compression: CompressionResult | None = None
    faithfulness: FaithfulnessReport | None = None
    coverage: float = 1.0
    model: str = "extractive"
    timings: dict[str, float] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        o = self.outcome
        return {
            "question": self.question,
            "answer": self.answer,
            "abstained": self.abstained,
            "citations": [c.to_dict() for c in self.citations],
            "strategy": o.plan.name if o else "none",
            "analysis": o.analysis.to_dict() if o else None,
            "rewritten": o.rewritten.to_dict() if o else None,
            "sub_queries": o.sub_queries if o else [],
            "retrieved": [r.brief() for r in o.retrieved] if o else [],
            "contexts": [
                {
                    "n": b.n,
                    "doc": b.chunk.doc_name,
                    "section": b.chunk.section,
                    "page": b.chunk.page,
                    "text": b.text,
                }
                for b in self.contexts
            ],
            "compression": None
            if not self.compression
            else {
                "tokens_before": self.compression.tokens_before,
                "tokens_after": self.compression.tokens_after,
                "reduction": round(self.compression.ratio, 3),
                "dropped_chunks": self.compression.dropped_chunks,
            },
            "faithfulness": self.faithfulness.to_dict() if self.faithfulness else None,
            "evidence_coverage": round(self.coverage, 3),
            "model": self.model,
            "timings_ms": {k: round(v * 1000, 2) for k, v in self.timings.items()},
            "tokens": self.tokens,
        }


class KnowledgeFlow:
    def __init__(
        self,
        settings: Settings | None = None,
        index: KnowledgeIndex | None = None,
        llm: LLM | None = None,
        reranker: Reranker | None = None,
        answerer: Answerer | None = None,
        use_llm_from_settings: bool = True,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.index = index or KnowledgeIndex(self.settings)
        if llm is None and answerer is None and use_llm_from_settings:
            llm = build_llm(self.settings)
        self.llm = llm
        self.answerer: Answerer = answerer or (
            LLMAnswerer(llm) if llm else ExtractiveAnswerer(idf=self.index.bm25.idf)
        )
        self.reranker = reranker or build_reranker(self.settings, self.index.bm25.idf)
        self.analyzer = QueryAnalyzer()
        self.planner = AdaptivePlanner()
        self.rewriter = QueryRewriter(llm)
        self.retriever = Retriever(self.index)
        self.compressor = ContextCompressor(self.index.embedder, self.index.bm25.idf)
        self.checker = FaithfulnessChecker(self.settings.faithfulness_threshold, llm)

    # ------------------------------------------------------------------ ingestion
    def ingest_bytes(self, filename: str, data: bytes) -> DocRecord:
        return self.index.add_documents([load_bytes(filename, data)])[0]

    def ingest_path(self, path: str | Path) -> DocRecord:
        return self.index.add_documents([load_path(path)])[0]

    def ingest_directory(self, directory: str | Path) -> list[DocRecord]:
        return self.index.add_documents(load_directory(directory))

    # ------------------------------------------------------------------ retrieval
    def _make_plan(self, analysis: QueryAnalysis, cfg: PipelineConfig) -> RetrievalPlan:
        if cfg.adaptive:
            plan = self.planner.plan(analysis, cfg.top_k)
            if plan.retrieve:
                plan = replace(
                    plan,
                    rerank=plan.rerank and cfg.rerank,
                    compress=plan.compress and cfg.compress,
                    rewrite=plan.rewrite and cfg.rewrite,
                )
            return plan
        return RetrievalPlan(
            "fixed",
            params=RetrievalParams(mode=cfg.mode, fusion=cfg.fusion, candidate_k=cfg.candidate_k),
            top_k=cfg.top_k,
            rerank=cfg.rerank,
            rewrite=cfg.rewrite,
            decompose=cfg.decompose,
            compress=cfg.compress,
        )

    def retrieve(
        self,
        question: str,
        history: list[tuple[str, str]] | None = None,
        config: PipelineConfig | None = None,
    ) -> RetrievalOutcome:
        cfg = config or PipelineConfig(top_k=self.settings.top_k)
        timings: dict[str, float] = {}

        t = time.perf_counter()
        analysis = self.analyzer.analyze(question)
        plan = self._make_plan(analysis, cfg)
        timings["analyze"] = time.perf_counter() - t

        t = time.perf_counter()
        if plan.rewrite:
            rewritten = self.rewriter.rewrite(question, history)
        else:
            rewritten = RewrittenQuery(question, question, question)
        sub_queries = decompose(rewritten.standalone) if plan.decompose else [rewritten.standalone]
        if plan.rewrite and plan.decompose and len(sub_queries) > 1:
            searches = [self.rewriter.rewrite(q).search_query for q in sub_queries] + [rewritten.search_query]
        elif plan.rewrite:
            searches = [rewritten.search_query]
        else:
            searches = sub_queries
        timings["rewrite"] = time.perf_counter() - t

        if not plan.retrieve or len(self.index) == 0:
            return RetrievalOutcome(analysis, plan, rewritten, sub_queries, [], 0, timings)

        t = time.perf_counter()
        pools = [self.retriever.retrieve(q, plan.params.candidate_k, plan.params) for q in searches]
        timings["retrieve"] = time.perf_counter() - t
        seen = len({r.chunk.chunk_id for pool in pools for r in pool})

        t = time.perf_counter()
        rerank_queries = sub_queries + [rewritten.standalone] if len(searches) > 1 else [rewritten.standalone]
        per_query: list[list[Retrieved]] = []
        for pool, rq in zip(pools, rerank_queries, strict=False):
            per_query.append(
                self.reranker.rerank(rq, pool, plan.top_k) if plan.rerank else pool[: plan.top_k]
            )
        if len(per_query) == 1:
            merged = per_query[0]
        else:
            by_id = {r.chunk.chunk_id: r for lst in per_query for r in lst}
            fused = reciprocal_rank_fusion([[r.chunk.chunk_id for r in lst] for lst in per_query])
            merged = [replace(by_id[cid], score=score) for cid, score in fused[: plan.top_k]]
        timings["rerank"] = time.perf_counter() - t
        return RetrievalOutcome(analysis, plan, rewritten, sub_queries, merged, seen, timings)

    def evidence_coverage(self, question: str, retrieved: list[Retrieved], top_n: int = 3) -> float:
        """idf-weighted share of the question's terms found in the top retrieved chunks (0 to 1).

        Terms that appear nowhere in the corpus count at maximum idf, so a question about something the
        documents never mention gets a low score. Used to abstain instead of answering from weak evidence.
        """
        q_terms = set(content_terms(question))
        if not q_terms or not retrieved:
            return 0.0
        found: set[str] = set()
        for r in retrieved[:top_n]:
            found |= set(content_terms(r.chunk.context_text))
        idf = self.index.bm25.idf
        total = sum(idf(t) for t in q_terms)
        return sum(idf(t) for t in q_terms & found) / total if total else 0.0

    # ------------------------------------------------------------------ full query
    def query(
        self,
        question: str,
        history: list[tuple[str, str]] | None = None,
        config: PipelineConfig | None = None,
    ) -> QueryResult:
        cfg = config or PipelineConfig(top_k=self.settings.top_k)
        started = time.perf_counter()
        outcome = self.retrieve(question, history, cfg)
        timings = dict(outcome.timings)
        result = QueryResult(question, "", outcome=outcome, timings=timings)

        if outcome.analysis.query_type.value == "chitchat" and not outcome.plan.retrieve:
            result.answer = CHITCHAT_REPLY
            result.tokens = {"context": 0, "input": 0, "output": 0}
            timings["total"] = time.perf_counter() - started
            return result
        if len(self.index) == 0:
            result.answer, result.abstained = EMPTY_REPLY, True
            timings["total"] = time.perf_counter() - started
            return result

        result.coverage = self.evidence_coverage(question, outcome.retrieved)
        if cfg.abstain and result.coverage < self.settings.abstain_coverage:
            result.answer, result.abstained = NO_ANSWER, True
            result.tokens = {"context": 0, "input": 0, "output": 0}
            timings["total"] = time.perf_counter() - started
            return result

        t = time.perf_counter()
        compression = (
            self.compressor.compress(
                outcome.rewritten.standalone if len(outcome.sub_queries) == 1 else question, outcome.retrieved
            )
            if outcome.plan.compress
            else passthrough(outcome.retrieved)
        )
        timings["compress"] = time.perf_counter() - t
        result.compression, result.contexts = compression, compression.blocks

        t = time.perf_counter()
        generated = self.answerer.answer(question, compression.blocks, history)
        text = generated.text
        if not isinstance(self.answerer, ExtractiveAnswerer):
            text = ensure_citations(text, compression.blocks)
        text, citations = build_citations(text, compression.blocks)
        timings["generate"] = time.perf_counter() - t
        result.model = generated.model
        result.tokens = {
            "context": compression.tokens_after,
            "context_uncompressed": compression.tokens_before,
            "input": generated.input_tokens,
            "output": generated.output_tokens or count_tokens(text),
        }

        if cfg.verify and text != NO_ANSWER:
            t = time.perf_counter()
            report = self.checker.check(text, compression.blocks)
            if cfg.strip_unsupported and report.unsupported:
                dropped = {c.claim for c in report.unsupported}
                kept = [s for s in split_sentences(text) if strip_markers(s) not in dropped]
                text = " ".join(kept).strip() or NO_ANSWER
                text, citations = build_citations(text, compression.blocks)
            result.faithfulness = report
            timings["verify"] = time.perf_counter() - t

        result.answer, result.citations = text, citations
        result.abstained = text == NO_ANSWER
        timings["total"] = time.perf_counter() - started
        return result
