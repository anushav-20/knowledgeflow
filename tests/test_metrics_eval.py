import json
import math

import pytest

from knowledgeflow.evaluation import (
    chunk_contains,
    hit_at_k,
    load_qa,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    token_f1,
)
from knowledgeflow.evaluation.experiments import ExperimentRunner, bootstrap_ci
from knowledgeflow.evaluation.report import render_report
from knowledgeflow.evaluation.tracking import Tracker

E1, E2 = "Employees receive 15 days of leave.", "Carry-over expires on 31 March."
RANKED = ["Unrelated text about travel.", f"Policy says: {E1} More text.", "Other.", E2]


def test_chunk_contains_ignores_case_and_punctuation():
    assert chunk_contains("EMPLOYEES receive 15 days of leave!!", E1)
    assert not chunk_contains("Employees receive 15 days", E1)


def test_recall_hit_precision_mrr():
    ev = [E1, E2]
    assert recall_at_k(RANKED, ev, 2) == 0.5 and recall_at_k(RANKED, ev, 4) == 1.0
    assert hit_at_k(RANKED, ev, 1) == 0.0 and hit_at_k(RANKED, ev, 2) == 1.0
    assert precision_at_k(RANKED, ev, 4) == 0.5
    assert mrr(RANKED, ev) == 0.5 and mrr(["nothing"], ev) == 0.0
    assert recall_at_k(RANKED, [], 3) == 0.0


def test_ndcg_matches_hand_calculation():
    ev = [E1, E2]
    dcg = 1 / math.log2(3) + 1 / math.log2(5)  # relevant chunks at ranks 2 and 4
    ideal = 1 + 1 / math.log2(3)  # two relevant chunks exist in the index
    assert ndcg_at_k(RANKED, ev, 4, total_relevant=2) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(["x"], ev, 3, total_relevant=0) == 0.0
    assert ndcg_at_k([E1], ev, 3, total_relevant=1) == pytest.approx(1.0)


def test_token_f1():
    assert token_f1("10 days of paid sick leave [1]", "10 days of paid sick leave") == pytest.approx(1.0)
    assert token_f1("completely different", "10 days of paid sick leave") == 0.0
    assert 0 < token_f1("10 days", "10 days of paid sick leave") < 1 and token_f1("", "x") == 0.0


def test_bootstrap_ci_brackets_the_mean():
    lo, hi = bootstrap_ci([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    assert lo <= 0.75 <= hi and bootstrap_ci([]) == (0.0, 0.0)


def test_eval_set_is_well_formed_and_evidence_is_in_corpus(qa_path):
    from build_sample_corpus import CORPUS

    corpus_text = " ".join(t for _, _, sections in CORPUS.values() for _, t in sections)
    items = load_qa(qa_path)
    assert len({i.id for i in items}) == len(items) == 46
    assert {i.type for i in items} == {"keyword", "paraphrase", "multi_part", "comparative", "no_answer"}
    assert sum(not i.answerable for i in items) == 3
    for item in items:
        assert all(e in corpus_text for e in item.evidence), item.id
        assert item.answerable == bool(item.reference_answer)


def test_experiment_suite_runs_end_to_end(corpus_dir, qa_path, settings, tmp_path):
    runner = ExperimentRunner(corpus_dir, qa_path, settings, repeats=1)
    tracker = Tracker(use_mlflow=False, runs_dir=tmp_path / "runs")
    results = runner.run_all(tracker=tracker)
    runs = {(r["group"], r["name"]): r for r in results["runs"]}
    groups = {g for g, _ in runs}
    assert groups == {"E1 mode", "E2 rerank", "E3 chunking", "E4 query", "E5 compression", "E6 adaptive"}
    for run in results["runs"]:
        if run["group"] in {"E1 mode", "E2 rerank", "E3 chunking", "E4 query"}:
            m = run["metrics"]
            assert (
                0 <= m["mrr"] <= 1 and m["recall@1"] <= m["recall@3"] <= m["recall@5"] <= m["recall@10"] <= 1
            )
    on = runs[("E5 compression", "With compression")]["metrics"]
    off = runs[("E5 compression", "Without compression")]["metrics"]
    assert on["context_tokens"] < off["context_tokens"] and on["context_precision"] > off["context_precision"]
    assert results["environment"]["answerable"] == 43
    lines = (tmp_path / "runs" / "experiments.jsonl").read_text().splitlines()
    assert len(lines) == len(results["runs"]) and json.loads(lines[0])["metrics"]
    report = render_report(results)
    assert "## E1. Retrieval mode" in report and "Hybrid, RRF" in report and "| Configuration |" in report


def test_ragas_samples_have_the_expected_shape_and_missing_judge_is_reported(flow, qa_path, monkeypatch):
    from knowledgeflow.config import Settings
    from knowledgeflow.evaluation.ragas_eval import RagasUnavailable, collect_samples, run_ragas

    items = [i for i in load_qa(qa_path) if i.id in {"q05", "q44"}]  # one answerable, one not
    samples = collect_samples(flow, items)
    assert len(samples) == 1 and set(samples[0]) == {
        "user_input",
        "retrieved_contexts",
        "response",
        "reference",
    }
    assert samples[0]["retrieved_contexts"] and "sick leave" in samples[0]["response"]
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RagasUnavailable):
        run_ragas(samples, Settings())


def test_mlflow_tracker_logs_runs(tmp_path):
    pytest.importorskip("mlflow")
    import mlflow

    tracker = Tracker(
        use_mlflow=True, experiment="kf-test", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}"
    )
    tracker.log_run(
        "E1/demo", {"mode": "hybrid"}, {"mrr": 0.9, "recall@5": 0.8, "label": "x"}, {"group": "E1"}
    )
    runs = mlflow.search_runs(experiment_names=["kf-test"])
    assert (
        len(runs) == 1
        and runs.iloc[0]["metrics.mrr"] == 0.9
        and runs.iloc[0]["metrics.recall_at_5"] == 0.8
        and runs.iloc[0]["params.mode"] == "hybrid"
    )
