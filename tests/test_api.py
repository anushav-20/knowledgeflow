import pytest
from fastapi.testclient import TestClient

from conftest import CORPUS, make_flow
from knowledgeflow.api.app import create_app
from knowledgeflow.config import Settings


@pytest.fixture()
def client(settings):
    flow = make_flow(settings)
    with TestClient(create_app(settings, flow)) as c:
        yield c


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["documents"] == 13 and body["llm"] == "extractive"


def test_upload_list_and_delete(client):
    before = len(client.get("/api/documents").json())
    r = client.post(
        "/api/documents",
        files=[
            (
                "files",
                (
                    "notes.md",
                    b"# Notes\n\n## Parking\n\nVisitor parking is free for 2 hours.",
                    "text/markdown",
                ),
            )
        ],
    )
    assert r.status_code == 201 and r.json()["indexed"][0]["n_chunks"] == 1
    docs = client.get("/api/documents").json()
    assert len(docs) == before + 1
    answer = client.post("/api/query", json={"question": "How long is visitor parking free?"}).json()
    assert "2 hours" in answer["answer"] and answer["citations"][0]["doc"] == "notes.md"
    assert client.delete(f"/api/documents/{r.json()['indexed'][0]['doc_id']}").status_code == 200
    assert client.delete("/api/documents/nope").status_code == 404


def test_query_returns_full_trace(client):
    body = client.post(
        "/api/query",
        json={
            "question": "What is the company's leave policy, and how does it differ for employees who have completed one year?",
            "top_k": 5,
        },
    ).json()
    assert body["strategy"] == "comparative" and len(body["sub_queries"]) == 2
    assert body["faithfulness"]["score"] >= 0.5 and body["citations"] and body["timings_ms"]["total"] > 0


def test_query_options_are_applied(client):
    body = client.post(
        "/api/query",
        json={
            "question": "How long must passwords be?",
            "adaptive": False,
            "rerank": False,
            "compress": False,
            "verify": False,
        },
    ).json()
    assert (
        body["strategy"] == "fixed" and body["faithfulness"] is None and body["compression"]["reduction"] == 0
    )


def test_conversation_history_is_used(client):
    body = client.post(
        "/api/query",
        json={
            "question": "and the medical certificate?",
            "history": [{"question": "How many sick days are there?", "answer": "10"}],
        },
    ).json()
    assert "How many sick days" in body["rewritten"]["standalone"]


@pytest.mark.parametrize("payload", [{"question": "x"}, {"question": "ok question", "top_k": 99}, {}])
def test_query_validation(client, payload):
    assert client.post("/api/query", json=payload).status_code == 422


def test_upload_rejects_bad_files(client, settings):
    assert (
        client.post(
            "/api/documents", files=[("files", ("virus.exe", b"MZ", "application/octet-stream"))]
        ).status_code
        == 422
    )
    assert (
        client.post("/api/documents", files=[("files", ("empty.txt", b"   ", "text/plain"))]).status_code
        == 422
    )
    assert (
        client.post(
            "/api/documents", files=[("files", ("broken.pdf", b"not a pdf", "application/pdf"))]
        ).status_code
        == 422
    )


def test_upload_size_limit_and_path_stripping(settings):
    from dataclasses import replace

    small = replace(settings, max_upload_mb=1)
    flow = make_flow(small)
    with TestClient(create_app(small, flow)) as c:
        big = b"word " * 300_000
        assert c.post("/api/documents", files=[("files", ("big.txt", big, "text/plain"))]).status_code == 422
        ok = c.post(
            "/api/documents",
            files=[("files", ("../../etc/evil.md", b"# T\n\n## A\n\nHello there friend.", "text/markdown"))],
        )
        assert ok.status_code == 201 and ok.json()["indexed"][0]["name"] == "evil.md"


def test_api_key_is_enforced_when_configured(settings):
    from dataclasses import replace

    secured = replace(settings, api_key="s3cret")
    flow = make_flow(secured)
    with TestClient(create_app(secured, flow)) as c:
        assert c.get("/api/health").status_code == 200  # health stays open for load balancers
        assert c.post("/api/query", json={"question": "How long must passwords be?"}).status_code == 401
        assert (
            c.post(
                "/api/query", json={"question": "How long must passwords be?"}, headers={"X-API-Key": "wrong"}
            ).status_code
            == 401
        )
        assert (
            c.post(
                "/api/query",
                json={"question": "How long must passwords be?"},
                headers={"X-API-Key": "s3cret"},
            ).status_code
            == 200
        )
        assert c.get("/api/documents").status_code == 401


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("KF_TOP_K", "9")
    monkeypatch.setenv("KF_CHUNKING", "semantic")
    s = Settings.from_env()
    assert s.top_k == 9 and s.chunking == "semantic" and CORPUS.exists()
