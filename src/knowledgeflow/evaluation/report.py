"""Render experiment results as Markdown tables (the numbers in docs/EXPERIMENTS.md come from here)."""

from __future__ import annotations

from typing import Any

RETRIEVAL_COLS = [
    ("recall@1", "R@1"),
    ("recall@3", "R@3"),
    ("recall@5", "R@5"),
    ("recall@10", "R@10"),
    ("mrr", "MRR"),
    ("ndcg@10", "NDCG@10"),
]
GENERATION_COLS = [
    ("evidence_in_context", "Evidence in context"),
    ("context_precision", "Context precision"),
    ("answer_f1", "Answer F1"),
    ("faithfulness", "Faithfulness"),
    ("answer_relevancy_proxy", "Relevancy (proxy)"),
    ("false_abstain", "False abstain"),
    ("context_tokens", "Context tokens"),
    ("input_tokens", "Input tokens"),
]


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _ci(run: dict[str, Any], key: str) -> str:
    lo, hi = run["ci"].get(key, (None, None))
    return "" if lo is None else f" ({lo:.2f}–{hi:.2f})"


def retrieval_table(runs: list[dict[str, Any]]) -> str:
    headers = ["Configuration"] + [label for _, label in RETRIEVAL_COLS] + ["p50 ms", "p95 ms"]
    rows = []
    for r in runs:
        cells = [r["name"]] + [f"{r['metrics'][key]:.3f}" for key, _ in RETRIEVAL_COLS]
        cells += [f"{r['latency_ms']['p50']:.1f}", f"{r['latency_ms']['p95']:.1f}"]
        rows.append(cells)
    return _table(headers, rows)


def ci_table(runs: list[dict[str, Any]]) -> str:
    rows = [
        [r["name"]] + [f"{r['metrics'][k]:.3f}{_ci(r, k)}" for k in ("recall@5", "mrr", "ndcg@10")]
        for r in runs
    ]
    return _table(["Configuration", "Recall@5 (95% CI)", "MRR (95% CI)", "NDCG@10 (95% CI)"], rows)


def by_type_table(runs: list[dict[str, Any]], metric: str = "mrr") -> str:
    types = sorted({t for r in runs for t in r["by_type"]})
    counts = {t: next(r["by_type"][t]["n"] for r in runs if t in r["by_type"]) for t in types}
    headers = ["Configuration"] + [f"{t} (n={int(counts[t])})" for t in types]
    rows = [
        [r["name"]] + [f"{r['by_type'][t][metric]:.2f}" if t in r["by_type"] else "-" for t in types]
        for r in runs
    ]
    return _table(headers, rows)


def generation_table(runs: list[dict[str, Any]]) -> str:
    headers = ["Configuration"] + [label for _, label in GENERATION_COLS] + ["p50 ms", "p95 ms"]
    rows = []
    for r in runs:
        cells = [r["name"]]
        for key, _ in GENERATION_COLS:
            value = r["metrics"][key]
            cells.append(f"{value:.0f}" if "tokens" in key else f"{value:.3f}")
        cells += [f"{r['latency_ms']['p50']:.1f}", f"{r['latency_ms']['p95']:.1f}"]
        rows.append(cells)
    return _table(headers, rows)


def chunk_table(runs: list[dict[str, Any]]) -> str:
    rows = [
        [
            r["name"],
            str(r["extra"]["chunks"]),
            f"{r['extra']['mean_chunk_words']:.0f}",
            str(r["extra"]["max_chunk_words"]),
        ]
        for r in runs
    ]
    return _table(["Strategy", "Chunks", "Mean words", "Max words"], rows)


def render_report(results: dict[str, Any]) -> str:
    runs = results["runs"]
    group = lambda g: [r for r in runs if r["group"] == g]  # noqa: E731
    env = results["environment"]
    parts = [
        "## Environment\n",
        _table(["Setting", "Value"], [[k, f"`{v}`"] for k, v in env.items()]),
        "\n## E1. Retrieval mode\n",
        retrieval_table(group("E1 mode")),
        "\n" + ci_table(group("E1 mode")),
        "\nMRR by question type:\n",
        by_type_table(group("E1 mode")),
        "\n## E2. Reranking\n",
        retrieval_table(group("E2 rerank")),
        "\n" + ci_table(group("E2 rerank")),
        "\n## E3. Chunking strategy\n",
        retrieval_table(group("E3 chunking")),
        "\n" + chunk_table(group("E3 chunking")),
        "\n## E4. Query transformation\n",
        retrieval_table(group("E4 query")),
        "\nMRR by question type:\n",
        by_type_table(group("E4 query")),
        "\n## E5. Context compression\n",
        generation_table(group("E5 compression")),
        "\n## E6. Adaptive vs always-full pipeline\n",
        generation_table(group("E6 adaptive")),
    ]
    strategies = next(
        (r["extra"].get("strategies") for r in group("E6 adaptive") if r["params"].get("adaptive")), None
    )
    if strategies:
        parts.append(
            "\nStrategies chosen by the adaptive planner over all questions: "
            + ", ".join(f"`{k}`: {v}" for k, v in sorted(strategies.items()))
        )
    return "\n".join(parts) + "\n"
