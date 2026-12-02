from dataclasses import replace

from knowledgeflow.generation.answerer import NO_ANSWER
from knowledgeflow.pipeline import CHITCHAT_REPLY, EMPTY_REPLY, KnowledgeFlow, PipelineConfig


def test_end_to_end_answer_with_citation_and_trace(flow):
    result = flow.query("How many days of sick leave are included each year?")
    assert "10 days of paid sick leave" in result.answer
    assert (
        result.citations
        and result.citations[0].doc == "employee_handbook.md"
        and result.citations[0].section == "Sick leave"
    )
    assert result.faithfulness and result.faithfulness.score == 1.0
    d = result.to_dict()
    assert d["strategy"] == "lookup" and set(d["timings_ms"]) >= {
        "analyze",
        "rewrite",
        "retrieve",
        "rerank",
        "compress",
        "generate",
        "verify",
        "total",
    }
    assert d["tokens"]["context"] > 0 and d["analysis"]["reasons"]


def test_pdf_citation_includes_page_number(flow):
    result = flow.query("What is the daily meal allowance in a Tier 1 city?")
    assert any(c.doc == "expense_policy.pdf" and c.page == 2 for c in result.citations)


def test_headline_comparative_question_is_decomposed_and_cites_both_levels(flow):
    q = "What is the company's leave policy, and how does it differ for employees who have completed one year?"
    result = flow.query(q)
    assert result.outcome.plan.name == "comparative" and len(result.outcome.sub_queries) == 2
    assert "20 days of annual leave" in result.answer
    assert {c.doc for c in result.citations} >= {"employee_handbook.md"}


def test_cross_document_comparison_retrieves_both_quarters(flow):
    result = flow.query("How did revenue and headcount change between Q2 and Q3 2026?")
    assert {c.doc for c in result.citations} == {
        "financial_report_q2_2026.pdf",
        "financial_report_q3_2026.pdf",
    }
    assert "46.8 million" in result.answer and "41.2 million" in result.answer


def test_chitchat_skips_retrieval(flow):
    result = flow.query("hello")
    assert (
        result.answer == CHITCHAT_REPLY and result.outcome.retrieved == [] and result.tokens["context"] == 0
    )


def test_off_topic_question_abstains(flow):
    result = flow.query("zebra quantum xylophone astrophysics")
    assert result.abstained and result.answer == NO_ANSWER and result.citations == []


def test_empty_index_replies_gracefully(settings):
    from knowledgeflow.embeddings import HashingEmbedder
    from knowledgeflow.retrieval import KnowledgeIndex, QdrantStore

    kf = KnowledgeFlow(
        settings,
        index=KnowledgeIndex(settings, embedder=HashingEmbedder(), store=QdrantStore("empty")),
        use_llm_from_settings=False,
    )
    result = kf.query("What is the leave policy?")
    assert result.answer == EMPTY_REPLY and result.abstained


def test_config_switches_change_the_pipeline(flow):
    base = dict(adaptive=False, verify=False, top_k=4)
    plain = flow.query(
        "How long must passwords be?", config=PipelineConfig(**base, rerank=False, compress=False)
    )
    full = flow.query(
        "How long must passwords be?", config=PipelineConfig(**base, rerank=True, compress=True)
    )
    assert "rerank" not in {r.source for r in plain.outcome.retrieved} and {
        r.source for r in full.outcome.retrieved
    } == {"rerank"}
    assert full.compression.tokens_after <= plain.compression.tokens_after
    assert plain.faithfulness is None and plain.outcome.plan.name == "fixed"


def test_retrieval_modes_via_config(flow):
    for mode in ("vector", "bm25", "hybrid"):
        outcome = flow.retrieve(
            "FLW-4290 error",
            config=PipelineConfig(adaptive=False, mode=mode, rewrite=False, rerank=False, top_k=3),
        )
        # BM25 only returns chunks that share a term with the query, so it may return fewer than top_k
        assert (1 <= len(outcome.retrieved) <= 3) if mode == "bm25" else len(outcome.retrieved) == 3
        assert "FLW-4290" in outcome.retrieved[0].chunk.text


def test_follow_up_uses_history(flow):
    history = [("How many days of sick leave are included each year?", "10 days.")]
    result = flow.query("and when do I need a medical certificate?", history)
    assert "medical certificate" in result.answer
    assert "How many days of sick leave" in result.outcome.rewritten.standalone


def test_strip_unsupported_removes_hallucinated_sentences(flow):
    class Liar:
        def answer(self, question, blocks, history=None):
            from knowledgeflow.generation import GeneratedAnswer

            return GeneratedAnswer(
                "All employees receive 10 days of paid sick leave per year [1]. Employees also get a free yacht [1]."
            )

    original = flow.answerer
    flow.answerer = Liar()
    try:
        flagged = flow.query("How many sick days?", config=PipelineConfig(strip_unsupported=False))
        stripped = flow.query("How many sick days?", config=PipelineConfig(strip_unsupported=True))
    finally:
        flow.answerer = original
    assert flagged.faithfulness.score < 1.0 and "yacht" in flagged.answer
    assert "yacht" not in stripped.answer and "10 days" in stripped.answer


def test_llm_answer_gets_citations_enforced(settings, flow):
    class FakeLLM:
        name = "fake"

        def generate(self, system, prompt, max_tokens=600, temperature=0.0):
            from knowledgeflow.generation import LLMResponse

            return LLMResponse("All employees receive 10 days of paid sick leave per year.", 300, 12, "fake")

    kf = KnowledgeFlow(replace(settings), index=flow.index, llm=FakeLLM(), reranker=flow.reranker)
    result = kf.query("How many days of sick leave are included each year?")
    assert result.model == "fake" and result.tokens["input"] == 300 and result.tokens["output"] == 12
    assert result.citations and "[1]" in result.answer
