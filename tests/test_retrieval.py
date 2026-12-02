import pytest

from knowledgeflow.chunking import RecursiveChunker
from knowledgeflow.embeddings import HashingEmbedder
from knowledgeflow.ingestion import load_directory, load_path
from knowledgeflow.retrieval import KnowledgeIndex, LexicalReranker, NoReranker, QdrantStore, build_reranker
from knowledgeflow.retrieval.retriever import RetrievalParams, Retriever
from knowledgeflow.schemas import Retrieved


def test_index_adds_searches_and_removes(settings, corpus_dir):
    index = KnowledgeIndex(
        settings, embedder=HashingEmbedder(), chunker=RecursiveChunker(), store=QdrantStore("t1")
    )
    docs = load_directory(corpus_dir)
    records = index.add_documents(docs)
    assert len(records) == 13 and len(index) == index.store.count() == sum(r.n_chunks for r in records)
    top_chunk, _ = index.search_vector("sick leave medical certificate", 1)[0]
    assert (
        top_chunk.section in {"Sick leave", "Probation", "Annual leave"} or "sick" in top_chunk.text.lower()
    )
    bm_chunk, _ = index.search_bm25("FLW-4290", 1)[0]
    assert "FLW-4290" in bm_chunk.text

    doc = next(d for d in docs if d.name == "flow_api_reference.md")
    assert index.remove_document(doc.doc_id) and not index.remove_document(doc.doc_id)
    assert all(c.doc_id != doc.doc_id for c in index.chunks) and len(index) == index.store.count()
    assert index.search_bm25("FLW-4290", 1) == []


def test_reingesting_same_document_is_idempotent(settings, corpus_dir):
    index = KnowledgeIndex(
        settings, embedder=HashingEmbedder(), chunker=RecursiveChunker(), store=QdrantStore("t2")
    )
    doc = load_path(corpus_dir / "benefits_guide.docx")
    index.add_documents([doc])
    n = len(index)
    index.add_documents([doc])
    assert len(index) == n == index.store.count() and len(index.docs) == 1


def test_lsa_index_refits_and_stays_consistent(flow):
    assert len(flow.index) == flow.index.store.count() > 50
    assert flow.index.embedder.requires_fit


def test_persistence_roundtrip(settings, corpus_dir):
    first = KnowledgeIndex(
        settings, embedder=HashingEmbedder(), chunker=RecursiveChunker(), store=QdrantStore("t3")
    )
    first.add_documents(load_directory(corpus_dir))
    first.save()
    second = KnowledgeIndex(
        settings, embedder=HashingEmbedder(), chunker=RecursiveChunker(), store=QdrantStore("t4")
    )
    assert second.load() == len(first)
    assert second.store.count() == len(first) and set(second.docs) == set(first.docs)
    assert (
        second.search_bm25("passwords 14 characters", 1)[0][0].text
        == first.search_bm25("passwords 14 characters", 1)[0][0].text
    )


def test_load_without_registry_is_a_noop(settings):
    assert KnowledgeIndex(settings, embedder=HashingEmbedder(), store=QdrantStore("t5")).load() == 0


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_retriever_modes_return_ranked_results(flow, mode):
    results = Retriever(flow.index).retrieve("How long must passwords be?", 5, RetrievalParams(mode=mode))
    assert 0 < len(results) <= 5
    assert any("14 characters" in r.chunk.text for r in results)
    assert all(r.source == ("hybrid" if mode == "hybrid" else mode) for r in results)


def test_hybrid_records_per_retriever_ranks(flow):
    results = Retriever(flow.index).retrieve("error code FLW-4290", 3)
    assert set(results[0].ranks) <= {"vector", "bm25"} and "FLW-4290" in results[0].chunk.text


def test_weighted_fusion_mode(flow):
    results = Retriever(flow.index).retrieve("sick leave", 3, RetrievalParams(fusion="weighted", alpha=0.3))
    assert results and results[0].score >= results[-1].score


def test_retrieve_many_merges_sub_queries(flow):
    results = Retriever(flow.index).retrieve_many(["revenue Q2 2026", "headcount Q3 2026"], 6)
    docs = {r.chunk.doc_name for r in results}
    assert "financial_report_q2_2026.pdf" in docs and "financial_report_q3_2026.pdf" in docs


def test_lexical_reranker_prefers_exact_phrase_and_blends_first_stage(flow):
    retriever = Retriever(flow.index)
    candidates = retriever.retrieve("daily meal allowance Tier 1 cities", 15)
    pure = LexicalReranker(flow.index.bm25.idf, first_stage_weight=0.0).rerank(
        "daily meal allowance Tier 1 cities", candidates, 3
    )
    assert "meal allowance" in pure[0].chunk.text and pure[0].source == "rerank"
    assert LexicalReranker().score("anything", ["x"]) == [0.0]
    assert LexicalReranker().rerank("q", [], 3) == []


def test_reranker_factory(flow):
    from knowledgeflow.config import Settings

    assert isinstance(build_reranker(Settings(reranker_backend="none")), NoReranker)
    assert isinstance(build_reranker(Settings(reranker_backend="lexical")), LexicalReranker)
    with pytest.raises(ValueError):
        build_reranker(Settings(reranker_backend="nope"))
    cands = [Retrieved(flow.index.chunks[i], 1.0 - i / 10) for i in range(3)]
    assert NoReranker().rerank("q", cands, 2) == cands[:2]


def test_proximity_rewards_tight_matches():
    reranker = LexicalReranker()
    tight, loose = (
        "meal allowance tier cities",
        "meal " + "filler " * 30 + "allowance " + "filler " * 30 + "tier cities",
    )
    s = reranker.score("meal allowance tier", [tight, loose])
    assert s[0] > s[1]
