from knowledgeflow.adaptive import AdaptivePlanner
from knowledgeflow.query import QueryAnalyzer, QueryRewriter, QueryType, decompose

analyzer = QueryAnalyzer()


def test_chitchat():
    a = analyzer.analyze("Hello there!")
    assert a.query_type is QueryType.CHITCHAT
    assert not AdaptivePlanner().plan(a).retrieve


def test_identifier_is_lookup_with_sparse_boost():
    a = analyzer.analyze("What does error code FLW-4290 mean?")
    assert a.query_type is QueryType.LOOKUP and a.features["identifiers"]
    plan = AdaptivePlanner().plan(a)
    assert plan.params.sparse_weight > 1.0 and not plan.rerank


def test_short_single_fact_is_lookup():
    assert analyzer.analyze("How long must passwords be?").query_type is QueryType.LOOKUP


def test_headline_question_is_complex_and_decomposed():
    a = analyzer.analyze(
        "What is the company's leave policy, and how does it differ for employees who have completed one year?"
    )
    assert a.query_type is QueryType.COMPARATIVE and a.complexity > 0.4
    plan = AdaptivePlanner().plan(a)
    assert plan.decompose and plan.rerank and plan.top_k >= 8
    assert a.reasons


def test_multi_part_question():
    a = analyzer.analyze("How long do I have to file an expense report and how fast will I be paid back?")
    assert a.query_type is QueryType.MULTI_PART


def test_decompose_resolves_pronoun_from_first_clause():
    subs = decompose(
        "What is the company's leave policy, and how does it differ for employees who completed one year?"
    )
    assert subs[0] == "What is the company's leave policy"
    assert "company's leave policy" in subs[1] and " it " not in f" {subs[1]} "


def test_decompose_between_pattern_shares_year():
    subs = decompose("How did revenue and headcount change between Q2 and Q3 2026?")
    assert subs == [
        "How did revenue and headcount change Q2 2026",
        "How did revenue and headcount change Q3 2026",
    ]


def test_decompose_versus_pattern():
    subs = decompose("What share of revenue came from enterprise customers in Q2 versus Q3?")
    assert len(subs) == 2 and subs[0].endswith("Q2") and subs[1].endswith("Q3")


def test_decompose_differ_in_aspects():
    subs = decompose(
        "How do the Standard and Enterprise plans differ in rate limits and audit log retention?"
    )
    assert subs == [
        "the Standard and Enterprise plans rate limits",
        "the Standard and Enterprise plans audit log retention",
    ]


def test_decompose_leaves_simple_questions_alone():
    assert decompose("How long must passwords be?") == ["How long must passwords be?"]


def test_rewriter_strips_filler_and_expands_glossary():
    r = QueryRewriter().rewrite("Could you please tell me how many vacation days new hires get?")
    assert r.standalone.lower().startswith("how many vacation")
    assert "annual leave" in r.expansions and "annual leave" in r.search_query


def test_rewriter_resolves_follow_ups_from_history():
    r = QueryRewriter().rewrite(
        "and for contractors?", history=[("How many sick days do employees get?", "10 days")]
    )
    assert "How many sick days" in r.standalone


def test_rewriter_custom_glossary_and_off_switch():
    r = QueryRewriter(glossary={"remote work": ("wfh",)}).rewrite("Is wfh allowed?")
    assert r.expansions == ["remote work"]
    assert QueryRewriter(glossary={}).rewrite("Is wfh allowed?").expansions == []


class FakeLLM:
    name = "fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def generate(self, system, prompt, max_tokens=600, temperature=0.0):
        from knowledgeflow.generation import LLMResponse

        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return LLMResponse(self.reply)


def test_rewriter_uses_llm_when_it_returns_valid_json():
    llm = FakeLLM('Sure! {"query": "parental leave for secondary caregivers"}')
    r = QueryRewriter(llm).rewrite("what about the other parent?", [("parental leave?", "18 weeks")])
    assert r.used_llm and r.standalone == "parental leave for secondary caregivers"


def test_rewriter_falls_back_when_llm_fails_or_rambles():
    for reply in (RuntimeError("down"), "no json at all"):
        r = QueryRewriter(FakeLLM(reply)).rewrite("How long is sick leave?")
        assert not r.used_llm and r.standalone == "How long is sick leave?"
