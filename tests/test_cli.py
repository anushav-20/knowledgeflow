import json

from knowledgeflow.cli import main


def env(monkeypatch, tmp_path):
    for k, v in {
        "KF_DATA_DIR": str(tmp_path / "s"),
        "KF_QDRANT_PATH": "",
        "KF_EMBEDDING_BACKEND": "lsa",
        "KF_RERANKER_BACKEND": "lexical",
        "KF_LLM_BACKEND": "extractive",
    }.items():
        monkeypatch.setenv(k, v)


def test_ingest_then_ask(monkeypatch, tmp_path, corpus_dir, capsys):
    env(monkeypatch, tmp_path)
    assert main(["ingest", str(corpus_dir / "it_security_policy.md")]) == 0
    assert "indexed" in capsys.readouterr().out
    # the in-memory vector store is rebuilt from the saved registry on the next command
    assert main(["ask", "How long must passwords be?"]) == 0
    out = capsys.readouterr().out
    assert "14 characters" in out and "Sources:" in out and "it_security_policy.md" in out


def test_ask_json_prints_trace(monkeypatch, tmp_path, corpus_dir, capsys):
    env(monkeypatch, tmp_path)
    main(["ingest", str(corpus_dir)])
    capsys.readouterr()
    assert main(["ask", "--json", "What does error code FLW-4290 mean?"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["strategy"] == "lookup" and "rate limit" in body["answer"]
