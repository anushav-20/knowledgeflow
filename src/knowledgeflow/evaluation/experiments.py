"""The experiment suite: every comparison reported in docs/EXPERIMENTS.md is produced by this module.

Run it with ``knowledgeflow eval``. It builds a fresh index per configuration over the sample corpus, runs every
answerable question through the real pipeline and measures retrieval quality, answer quality, latency and tokens.
"""

from __future__ import annotations

import platform
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..chunking import build_chunker
from ..config import Settings
from ..embeddings import build_embedder
from ..ingestion import load_directory
from ..pipeline import KnowledgeFlow, PipelineConfig
from ..retrieval import KnowledgeIndex, LexicalReranker, QdrantStore, Reranker, build_reranker
from ..verification import FaithfulnessChecker
from .dataset import chunk_contains, load_qa
from .metrics import hit_at_k, mrr, ndcg_at_k, precision_at_k, recall_at_k, token_f1
from .tracking import Tracker

KS = (1, 3, 5, 10)


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap confidence interval of the mean."""
    if not values:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(values)
    means = rng.choice(arr, size=(n, len(arr)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


@dataclass
class RunResult:
    group: str
    name: str
    params: dict[str, Any]
    metrics: dict[str, float] = field(default_factory=dict)
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    latency_ms: dict[str, float] = field(default_factory=dict)
    by_type: dict[str, dict[str, float]] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


class ExperimentRunner:
    def __init__(
        self, corpus_dir: str | Path, qa_path: str | Path, settings: Settings | None = None, repeats: int = 3
    ) -> None:
        base = settings or Settings.from_env()
        self.settings = replace(
            base, qdrant_url="", qdrant_path="", llm_backend="extractive", data_dir=Path("./storage")
        )
        self.docs = load_directory(corpus_dir)
        self.qa = load_qa(qa_path)
        self.repeats = repeats
        self._shared_embedder = build_embedder(self.settings)  # a pretrained model is loaded once and reused
        self._shared_reranker: Reranker | None = None
        self.answerable = [q for q in self.qa if q.answerable]

    # ------------------------------------------------------------------ building
    def _embedder(self):
        return build_embedder(self.settings) if self._shared_embedder.requires_fit else self._shared_embedder

    def build_flow(
        self, chunking: str = "recursive", chunk_words: int = 110, overlap: int = 20
    ) -> KnowledgeFlow:
        settings = replace(
            self.settings, chunking=chunking, chunk_words=chunk_words, chunk_overlap_words=overlap
        )
        embedder = self._embedder()
        chunker = build_chunker(settings, embedder, chunking)
        index = KnowledgeIndex(
            settings, embedder=embedder, chunker=chunker, store=QdrantStore(settings.collection)
        )
        index.add_documents(self.docs)
        if self._shared_reranker is None:
            probe = build_reranker(settings, index.bm25.idf)
            self._shared_reranker = None if isinstance(probe, LexicalReranker) else probe
        reranker = self._shared_reranker or LexicalReranker(index.bm25.idf)
        return KnowledgeFlow(settings, index=index, reranker=reranker, use_llm_from_settings=False)

    def describe(self, flow: KnowledgeFlow) -> dict[str, Any]:
        return {
            "kf_version": __version__,
            "python": platform.python_version(),
            "embedder": flow.index.embedder.name,
            "reranker": flow.reranker.name,
            "answerer": "extractive (no LLM)" if flow.llm is None else flow.llm.name,
            "documents": len(self.docs),
            "chunks_recursive": len(flow.index),
            "questions": len(self.qa),
            "answerable": len(self.answerable),
            "unanswerable": len(self.qa) - len(self.answerable),
        }

    # ------------------------------------------------------------------ retrieval experiments
    def run_retrieval(
        self, group: str, name: str, flow: KnowledgeFlow, cfg: PipelineConfig, params: dict[str, Any]
    ) -> RunResult:
        per_q: dict[str, dict[str, float]] = {}
        latencies: list[float] = []
        for q in self.answerable:
            total_relevant = sum(
                any(chunk_contains(c.text, e) for e in q.evidence) for c in flow.index.chunks
            )
            timings = []
            outcome = None
            for _ in range(self.repeats):
                t = time.perf_counter()
                outcome = flow.retrieve(q.question, config=cfg)
                timings.append(time.perf_counter() - t)
            assert outcome is not None
            latencies.append(statistics.median(timings) * 1000)
            texts = [r.chunk.text for r in outcome.retrieved]
            row = {f"recall@{k}": recall_at_k(texts, q.evidence, k) for k in KS}
            row["mrr"] = mrr(texts, q.evidence)
            row["ndcg@10"] = ndcg_at_k(texts, q.evidence, 10, total_relevant)
            row["precision@5"] = precision_at_k(texts, q.evidence, 5)
            row["hit@1"] = hit_at_k(texts, q.evidence, 1)
            per_q[q.id] = row

        keys = list(next(iter(per_q.values())))
        metrics = {k: float(np.mean([r[k] for r in per_q.values()])) for k in keys}
        ci = {k: bootstrap_ci([r[k] for r in per_q.values()]) for k in ("recall@5", "mrr", "ndcg@10")}
        by_type: dict[str, dict[str, float]] = {}
        for qtype in sorted({q.type for q in self.answerable}):
            ids = [q.id for q in self.answerable if q.type == qtype]
            by_type[qtype] = {
                "n": len(ids),
                "recall@5": float(np.mean([per_q[i]["recall@5"] for i in ids])),
                "mrr": float(np.mean([per_q[i]["mrr"] for i in ids])),
            }
        latency = {
            "p50": float(np.percentile(latencies, 50)),
            "p95": float(np.percentile(latencies, 95)),
            "mean": float(np.mean(latencies)),
        }
        return RunResult(group, name, params, metrics, ci, latency, by_type, {"chunks": len(flow.index)})

    # ------------------------------------------------------------------ generation experiments
    def run_generation(
        self, group: str, name: str, flow: KnowledgeFlow, cfg: PipelineConfig, params: dict[str, Any]
    ) -> RunResult:
        checker = FaithfulnessChecker(flow.settings.faithfulness_threshold)
        embedder = flow.index.embedder
        rows: list[dict[str, float]] = []
        abstain_unanswerable: list[float] = []
        totals: list[float] = []
        strategies: dict[str, int] = {}
        for q in self.qa:
            t = time.perf_counter()
            res = flow.query(q.question, config=cfg)
            totals.append((time.perf_counter() - t) * 1000)
            if res.outcome:
                strategies[res.outcome.plan.name] = strategies.get(res.outcome.plan.name, 0) + 1
            if not q.answerable:
                abstain_unanswerable.append(float(res.abstained))
                continue
            context_text = " ".join(b.text for b in res.contexts)
            blocks_with_evidence = sum(
                any(chunk_contains(b.text, e) for e in q.evidence) for b in res.contexts
            )
            report = checker.check(res.answer, res.contexts) if res.contexts and not res.abstained else None
            relevancy = (
                float(embedder.embed_query(q.question) @ embedder.embed_documents([res.answer])[0])
                if res.answer
                else 0.0
            )
            rows.append(
                {
                    "evidence_in_context": float(
                        np.mean([chunk_contains(context_text, e) for e in q.evidence])
                    ),
                    "context_precision": blocks_with_evidence / len(res.contexts) if res.contexts else 0.0,
                    "answer_f1": token_f1(res.answer, q.reference_answer),
                    "faithfulness": report.score if report else 0.0,
                    "answer_relevancy_proxy": max(0.0, relevancy),
                    "false_abstain": float(res.abstained),
                    "context_tokens": float(res.tokens.get("context", 0)),
                    "context_tokens_uncompressed": float(
                        res.tokens.get("context_uncompressed", res.tokens.get("context", 0))
                    ),
                    "input_tokens": float(res.tokens.get("input", 0)),
                    "output_tokens": float(res.tokens.get("output", 0)),
                }
            )
        metrics = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        metrics["abstain_on_unanswerable"] = (
            float(np.mean(abstain_unanswerable)) if abstain_unanswerable else 0.0
        )
        ci = {
            k: bootstrap_ci([r[k] for r in rows])
            for k in ("evidence_in_context", "answer_f1", "faithfulness")
        }
        latency = {
            "p50": float(np.percentile(totals, 50)),
            "p95": float(np.percentile(totals, 95)),
            "mean": float(np.mean(totals)),
        }
        return RunResult(group, name, params, metrics, ci, latency, {}, {"strategies": strategies})

    # ------------------------------------------------------------------ the suite
    def run_all(
        self, tracker: Tracker | None = None, progress: Callable[[str], None] | None = None
    ) -> dict[str, Any]:
        say = progress or (lambda _msg: None)
        out: list[RunResult] = []

        def record(result: RunResult) -> None:
            out.append(result)
            if tracker:
                tracker.log_run(
                    f"{result.group}/{result.name}",
                    result.params,
                    {**result.metrics, **{f"latency_{k}_ms": v for k, v in result.latency_ms.items()}},
                    {"group": result.group},
                )
            say(
                f"  {result.group:<14} {result.name:<34} "
                + "  ".join(f"{k}={v:.3f}" for k, v in list(result.metrics.items())[:6])
            )

        base = self.build_flow("recursive")
        env = self.describe(base)
        say(f"environment: {env}")
        raw = dict(
            adaptive=False,
            rewrite=False,
            rerank=False,
            compress=False,
            verify=False,
            top_k=10,
            candidate_k=20,
        )

        say("E1  retrieval mode (recursive chunks, no rewrite, no rerank)")
        for name, mode, fusion in (
            ("BM25 only", "bm25", "rrf"),
            ("Vector only (Qdrant)", "vector", "rrf"),
            ("Hybrid, RRF", "hybrid", "rrf"),
            ("Hybrid, weighted (alpha=0.5)", "hybrid", "weighted"),
        ):
            record(
                self.run_retrieval(
                    "E1 mode",
                    name,
                    base,
                    PipelineConfig(**{**raw, "mode": mode, "fusion": fusion}),
                    {"mode": mode, "fusion": fusion},
                )
            )

        say("E2  reranking (hybrid RRF, 20 candidates)")
        record(
            self.run_retrieval(
                "E2 rerank",
                "Hybrid, no reranking",
                base,
                PipelineConfig(**{**raw, "rerank": False}),
                {"rerank": False},
            )
        )
        if isinstance(base.reranker, LexicalReranker):
            # Ablation: the lexical features alone, without the first-stage score (what a naive reranker would do).
            configured = base.reranker
            base.reranker = LexicalReranker(base.index.bm25.idf, first_stage_weight=0.0)
            record(
                self.run_retrieval(
                    "E2 rerank",
                    "+ lexical reranker alone (ablation)",
                    base,
                    PipelineConfig(**{**raw, "rerank": True}),
                    {"rerank": True, "reranker": "lexical, first_stage_weight=0"},
                )
            )
            base.reranker = configured
        record(
            self.run_retrieval(
                "E2 rerank",
                f"+ reranker ({base.reranker.name})",
                base,
                PipelineConfig(**{**raw, "rerank": True}),
                {"rerank": True, "reranker": base.reranker.name},
            )
        )

        say("E3  chunking strategy (hybrid + rerank)")
        for name, strategy, words, overlap in (
            ("Fixed, 110 words", "fixed", 110, 20),
            ("Fixed, 40 words", "fixed", 40, 8),
            ("Recursive (section + sentence), 110 words", "recursive", 110, 20),
            ("Semantic (LlamaIndex splitter)", "semantic", 110, 20),
        ):
            flow = self.build_flow(strategy, words, overlap)
            result = self.run_retrieval(
                "E3 chunking",
                name,
                flow,
                PipelineConfig(**{**raw, "rerank": True}),
                {"chunking": strategy, "words": words, "overlap": overlap},
            )
            sizes = [len(c.text.split()) for c in flow.index.chunks]
            result.extra.update(
                {"mean_chunk_words": float(np.mean(sizes)), "max_chunk_words": int(max(sizes))}
            )
            record(result)

        say("E4  query transformation (hybrid + rerank)")
        full = {**raw, "rerank": True}
        for name, cfg, params in (
            ("Raw question", PipelineConfig(**full), {"rewrite": False, "decompose": False}),
            (
                "+ rewrite and glossary expansion",
                PipelineConfig(**{**full, "rewrite": True}),
                {"rewrite": True, "decompose": False},
            ),
            (
                "+ rewrite + decomposition",
                PipelineConfig(**{**full, "rewrite": True, "decompose": True}),
                {"rewrite": True, "decompose": True},
            ),
            (
                "Adaptive (plan chosen per query)",
                PipelineConfig(adaptive=True, top_k=10, verify=False),
                {"adaptive": True},
            ),
        ):
            record(self.run_retrieval("E4 query", name, base, cfg, params))
        by_type = {r.name: r.by_type for r in out if r.group == "E4 query"}

        say("E5  context compression (answers by the extractive generator)")
        gen = dict(adaptive=True, rewrite=True, rerank=True, verify=True, top_k=5, abstain=True)
        for name, compress in (("Without compression", False), ("With compression", True)):
            record(
                self.run_generation(
                    "E5 compression",
                    name,
                    base,
                    PipelineConfig(**{**gen, "compress": compress}),
                    {"compress": compress},
                )
            )

        say("E6  adaptive vs always-full pipeline (end to end)")
        record(
            self.run_generation(
                "E6 adaptive",
                "Always full (hybrid + rerank + compress)",
                base,
                PipelineConfig(
                    adaptive=False, rewrite=True, rerank=True, compress=True, verify=True, top_k=5
                ),
                {"adaptive": False},
            )
        )
        record(
            self.run_generation("E6 adaptive", "Adaptive", base, PipelineConfig(**gen), {"adaptive": True})
        )

        return {"environment": env, "runs": [asdict(r) for r in out], "by_type_e4": by_type}
