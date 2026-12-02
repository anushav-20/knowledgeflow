"""Command-line interface: ingest, ask, eval, serve."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

from .config import Settings


def _flow(settings: Settings, persist: bool = True):
    from .pipeline import KnowledgeFlow

    flow = KnowledgeFlow(settings)
    if persist:
        flow.index.load()
    return flow


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    flow = _flow(settings)
    path = Path(args.path)
    records = flow.ingest_directory(path) if path.is_dir() else [flow.ingest_path(path)]
    flow.index.save()
    for r in records:
        print(f"{r.name:<36} {r.source_type:<5} sections={r.n_sections:<3} chunks={r.n_chunks}")
    print(
        f"indexed {len(flow.index)} chunks with embedder={flow.index.embedder.name} reranker={flow.reranker.name}"
    )
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    flow = _flow(Settings.from_env())
    result = flow.query(args.question)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0
    print(result.answer)
    if result.citations:
        print("\nSources:")
        for c in result.citations:
            page = f", p.{c.page}" if c.page else ""
            print(f"  [{c.n}] {c.doc} > {c.section}{page}")
    if result.faithfulness:
        print(
            f"\nstrategy={result.outcome.plan.name}  faithfulness={result.faithfulness.score:.2f}  "
            f"latency={result.timings['total'] * 1000:.0f} ms  context_tokens={result.tokens.get('context', 0)}"
        )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluation.experiments import ExperimentRunner
    from .evaluation.report import render_report
    from .evaluation.tracking import Tracker

    settings = Settings.from_env()
    if args.embedding:
        settings = replace(settings, embedding_backend=args.embedding)
    if args.reranker:
        settings = replace(settings, reranker_backend=args.reranker)
    runner = ExperimentRunner(args.corpus, args.qa, settings, repeats=args.repeats)
    tracker = Tracker(use_mlflow=args.mlflow)
    results = runner.run_all(tracker=tracker, progress=print)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "experiments.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out / "experiments.md").write_text(render_report(results), encoding="utf-8")
    print(f"\nwrote {out / 'experiments.json'} and {out / 'experiments.md'}")
    if args.ragas:
        from .evaluation.dataset import load_qa
        from .evaluation.ragas_eval import collect_samples, run_ragas

        flow = runner.build_flow("recursive")
        scores = run_ragas(collect_samples(flow, load_qa(args.qa)), settings)
        (out / "ragas.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
        print("RAGAS:", json.dumps(scores, indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("knowledgeflow.api.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="knowledgeflow", description="Enterprise adaptive RAG")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index a file or a directory of PDF/DOCX/TXT/MD files")
    p.add_argument("path")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask a question against the indexed documents")
    p.add_argument("question")
    p.add_argument("--json", action="store_true", help="print the full pipeline trace")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="run the retrieval and generation experiments")
    p.add_argument("--corpus", default="data/sample_corpus")
    p.add_argument("--qa", default="data/eval/qa.jsonl")
    p.add_argument("--out", default="docs/results")
    p.add_argument("--repeats", type=int, default=3, help="timing repeats per query (median is reported)")
    p.add_argument(
        "--embedding", choices=["auto", "bge", "lsa", "hashing"], help="override KF_EMBEDDING_BACKEND"
    )
    p.add_argument(
        "--reranker", choices=["auto", "bge", "lexical", "none"], help="override KF_RERANKER_BACKEND"
    )
    p.add_argument("--mlflow", action="store_true", help="log every run to MLflow (SQLite store ./mlflow.db)")
    p.add_argument(
        "--ragas", action="store_true", help="also run RAGAS (needs the ragas extra and a judge LLM key)"
    )
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("serve", help="start the FastAPI server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
