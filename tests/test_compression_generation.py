import json

import httpx
import pytest

from knowledgeflow.compression import ContextCompressor, passthrough
from knowledgeflow.config import Settings
from knowledgeflow.generation import (
    AnthropicLLM,
    ExtractiveAnswerer,
    LLMAnswerer,
    OllamaLLM,
    OpenAILLM,
    build_citations,
    build_llm,
    ensure_citations,
)
from knowledgeflow.generation.answerer import NO_ANSWER, build_prompt
from knowledgeflow.retrieval.retriever import Retriever
from knowledgeflow.schemas import Chunk, ContextBlock


def block(n, text, section="S", doc="d.md", page=None):
    return ContextBlock(n, Chunk(f"c{n}", "d", doc, text, section, page, n), text)


# ----------------------------------------------------------------------------- compression
def test_compression_keeps_the_relevant_sentence_and_cuts_tokens(flow):
    query = "How many days of sick leave are included each year?"
    retrieved = Retriever(flow.index).retrieve(query, 5)
    result = ContextCompressor(flow.index.embedder, flow.index.bm25.idf).compress(query, retrieved)
    text = " ".join(b.text for b in result.blocks)
    assert "10 days of paid sick leave" in text
    assert result.tokens_after < result.tokens_before and 0 < result.ratio < 1
    assert [b.n for b in result.blocks] == list(range(1, len(result.blocks) + 1))


def test_compression_drops_irrelevant_chunks_and_handles_empty(flow):
    retrieved = Retriever(flow.index).retrieve("How many days of sick leave are included each year?", 8)
    result = ContextCompressor(flow.index.embedder, flow.index.bm25.idf).compress(
        "sick leave days", retrieved
    )
    assert result.dropped_chunks >= 1 and len(result.blocks) < len(retrieved)
    assert ContextCompressor(flow.index.embedder).compress("q", []).blocks == []


def test_passthrough_changes_nothing(flow):
    retrieved = Retriever(flow.index).retrieve("sick leave", 3)
    result = passthrough(retrieved)
    assert result.tokens_before == result.tokens_after and [b.text for b in result.blocks] == [
        r.chunk.text for r in retrieved
    ]


# ----------------------------------------------------------------------------- citations
def test_build_citations_drops_invented_markers_and_describes_real_ones():
    blocks = [block(1, "Passwords must be 14 characters.", "Passwords", "it.md"), block(2, "Other.", page=3)]
    text, cites = build_citations("Use 14 characters [1]. Something else [7].", blocks)
    assert "[7]" not in text and "[1]" in text
    assert [(c.n, c.doc, c.section) for c in cites] == [(1, "it.md", "Passwords")]
    assert cites[0].to_dict()["snippet"].startswith("Passwords must")


def test_ensure_citations_marks_supported_sentences_only():
    blocks = [block(1, "Employees receive 10 days of paid sick leave per year.")]
    out = ensure_citations("Employees receive 10 days of sick leave. The moon is made of cheese.", blocks)
    assert "leave. [1]" in out.replace(".[1]", ". [1]") or "[1]" in out.split("The moon")[0]
    assert "cheese. [" not in out and not out.rstrip().endswith("[1]")


# ----------------------------------------------------------------------------- answerers
def test_extractive_answerer_cites_every_sentence_and_abstains_without_overlap():
    blocks = [
        block(1, "Passwords must be at least 14 characters long. Rotation happens on suspicion only."),
        block(2, "Laptops use full-disk encryption."),
    ]
    answer = ExtractiveAnswerer().answer("How long must passwords be?", blocks)
    assert answer.text.startswith("Passwords must be at least 14 characters long.") and answer.text.endswith(
        "[1]"
    )
    assert ExtractiveAnswerer().answer("quantum chromodynamics", blocks).text == NO_ANSWER
    assert ExtractiveAnswerer().answer("anything", []).text == NO_ANSWER


class Recorder:
    name = "fake:model"

    def __init__(self):
        self.prompts = []

    def generate(self, system, prompt, max_tokens=600, temperature=0.0):
        from knowledgeflow.generation import LLMResponse

        self.prompts.append((system, prompt))
        return LLMResponse("Passwords must be 14 characters [1].", 120, 9, "fake:model")


def test_llm_answerer_builds_numbered_cited_prompt():
    llm = Recorder()
    blocks = [block(1, "Passwords must be at least 14 characters long.", "Passwords", "it.md", page=2)]
    out = LLMAnswerer(llm).answer("How long?", blocks, history=[("hi?", "hello")])
    system, prompt = llm.prompts[0]
    assert (
        "ONLY the numbered context" in system
        and "[1] (it.md > Passwords, page 2)" in prompt
        and "Previous conversation" in prompt
    )
    assert (out.input_tokens, out.output_tokens) == (120, 9)
    assert LLMAnswerer(llm).answer("q", []).text == NO_ANSWER
    assert "Context passages" in build_prompt("q", blocks)


# ----------------------------------------------------------------------------- LLM HTTP clients (mocked transport)
def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_anthropic_request_and_response_shape():
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), headers=request.headers, body=json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "hello [1]"}],
                "usage": {"input_tokens": 11, "output_tokens": 3},
            },
        )

    out = AnthropicLLM("sk-test", "claude-sonnet-5-5", client=mock_client(handler)).generate(
        "sys", "prompt", 50
    )
    assert seen["url"].endswith("/v1/messages") and seen["headers"]["x-api-key"] == "sk-test"
    assert (
        seen["body"]["system"] == "sys"
        and seen["body"]["messages"][0]["content"] == "prompt"
        and seen["body"]["max_tokens"] == 50
    )
    assert (out.text, out.input_tokens, out.output_tokens) == ("hello [1]", 11, 3)


def test_openai_request_and_response_shape():
    def handler(request):
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer k" and body["messages"][0]["role"] == "system"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    out = OpenAILLM("k", "gpt-4o-mini", client=mock_client(handler)).generate("s", "p")
    assert (out.text, out.input_tokens, out.output_tokens) == ("ok", 5, 2)


def test_ollama_request_and_response_shape():
    def handler(request):
        body = json.loads(request.content)
        assert request.url.path == "/api/chat" and body["stream"] is False and body["model"] == "llama3.1"
        return httpx.Response(
            200, json={"message": {"content": "local answer"}, "prompt_eval_count": 40, "eval_count": 7}
        )

    out = OllamaLLM("llama3.1", client=mock_client(handler)).generate("s", "p")
    assert (out.text, out.input_tokens, out.output_tokens) == ("local answer", 40, 7)


def test_llm_client_retries_transient_errors_then_raises(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        return (
            httpx.Response(503)
            if calls["n"] < 3
            else httpx.Response(200, json={"message": {"content": "recovered"}})
        )

    assert OllamaLLM(client=mock_client(flaky)).generate("s", "p").text == "recovered" and calls["n"] == 3
    with pytest.raises(httpx.HTTPStatusError):
        OllamaLLM(client=mock_client(lambda r: httpx.Response(400))).generate("s", "p")


def test_build_llm_selection(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("knowledgeflow.generation.llm._ollama_reachable", lambda url: False)
    assert build_llm(Settings(llm_backend="extractive")) is None
    assert build_llm(Settings(llm_backend="auto")) is None
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert isinstance(build_llm(Settings(llm_backend="auto")), OpenAILLM)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "y")
    assert isinstance(build_llm(Settings(llm_backend="auto")), AnthropicLLM)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(RuntimeError):
        build_llm(Settings(llm_backend="anthropic"))
    assert isinstance(build_llm(Settings(llm_backend="ollama")), OllamaLLM)
    with pytest.raises(ValueError):
        build_llm(Settings(llm_backend="bogus"))
