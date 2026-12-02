from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from knowledgeflow.config import Settings  # noqa: E402
from knowledgeflow.embeddings import LSAEmbedder  # noqa: E402
from knowledgeflow.pipeline import KnowledgeFlow  # noqa: E402
from knowledgeflow.retrieval import KnowledgeIndex, LexicalReranker, QdrantStore  # noqa: E402

CORPUS = ROOT / "data" / "sample_corpus"
QA = ROOT / "data" / "eval" / "qa.jsonl"


@pytest.fixture(scope="session")
def corpus_dir() -> Path:
    return CORPUS


@pytest.fixture(scope="session")
def qa_path() -> Path:
    return QA


@pytest.fixture()
def settings(tmp_path) -> Settings:
    return replace(
        Settings(),
        data_dir=tmp_path / "storage",
        qdrant_path="",
        embedding_backend="lsa",
        reranker_backend="lexical",
        llm_backend="extractive",
    )


def make_flow(settings: Settings) -> KnowledgeFlow:
    index = KnowledgeIndex(settings, embedder=LSAEmbedder(), store=QdrantStore(settings.collection))
    flow = KnowledgeFlow(settings, index=index, reranker=LexicalReranker(), use_llm_from_settings=False)
    flow.reranker = LexicalReranker(index.bm25.idf)
    flow.ingest_directory(CORPUS)
    return flow


@pytest.fixture(scope="session")
def flow(tmp_path_factory) -> KnowledgeFlow:
    """One indexed copy of the sample corpus, shared by read-only tests (LSA + lexical reranker + extractive)."""
    settings = replace(
        Settings(),
        data_dir=tmp_path_factory.mktemp("kf"),
        qdrant_path="",
        embedding_backend="lsa",
        reranker_backend="lexical",
        llm_backend="extractive",
    )
    return make_flow(settings)
