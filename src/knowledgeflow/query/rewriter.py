"""Query transformation: rewriting, expansion, follow-up resolution and decomposition."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..generation.llm import LLM
from ..textutils import stem, tokenize

# Generic office / IT / finance vocabulary. Each entry maps trigger phrases to the terms a document is more likely
# to use. It is a configurable glossary, not a model: pass your own to ``QueryRewriter(glossary=...)``.
DEFAULT_GLOSSARY: dict[str, tuple[str, ...]] = {
    "annual leave": (
        "vacation",
        "holiday",
        "holidays",
        "pto",
        "time off",
        "days off",
        "paid out",
        "paid for",
    ),
    "first year of service": ("brand-new", "brand new", "new hire", "new hires", "newcomer", "new joiner"),
    "leave encashment": ("paid for unused", "paid out for unused", "cash out"),
    "medical certificate": ("doctor's note", "doctors note", "sick note"),
    "remote work": ("work from home", "working from home", "wfh", "telework"),
    "meal allowance": ("food allowance", "food", "meals", "lunch"),
    "lost or stolen device": ("laptop is stolen", "stolen laptop", "lost laptop", "lost my laptop"),
    "phishing": ("suspicious email", "spam email", "scam email"),
    "requests per minute rate limit": ("api calls", "calls per minute", "throttling", "throttle"),
    "guidance outlook": ("forecast", "projection", "projected"),
    "learning budget": ("training budget", "education budget", "training allowance"),
    "deployment production": (
        "ship to production",
        "ship to prod",
        "push to production",
        "release to production",
    ),
    "line manager": ("boss", "supervisor", "direct manager"),
    "price per seat": ("how much does", "pricing", "cost per user"),
    "second quarter": ("q2",),
    "third quarter": ("q3",),
    "first quarter": ("q1",),
    "fourth quarter": ("q4",),
    "security keys authentication": ("authentication",),
}

_FILLER = re.compile(
    r"^(?:please\s+)?(?:(?:can|could|would) you (?:please )?(?:tell|show|explain|help)(?: me)?(?: with)?|"
    r"i(?:'d| would) like to know|i want to know|tell me|do you know|i was wondering|i need to know)\s+",
    re.I,
)
_FOLLOW_UP = re.compile(r"^(?:and|also|what about|how about|why|so)\b", re.I)
_PRONOUN = re.compile(r"\b(it|they|them|that|this|those|these|its|their)\b", re.I)
_WH_PREFIX = re.compile(
    r"^(?:what|which|how|who|when|where|why)\s+(?:(?:is|are|was|were|does|do|did)\s+)?", re.I
)
_SPLIT_CLAUSES = re.compile(
    r",?\s+(?:and|as well as|also)\s+(?=(?:how|what|when|who|which|where|why|does|do|is|are|can|should)\b)|;\s*",
    re.I,
)
_BETWEEN = re.compile(r"^(?P<prefix>.+?)\s+between\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)\s*\??$", re.I)
_VERSUS = re.compile(
    r"^(?P<prefix>.+?)\s+(?:in\s+)?(?P<a>\w+(?:\s\d{4})?)\s+(?:versus|vs\.?|compared (?:to|with))\s+(?P<b>\w+(?:\s\d{4})?)\s*\??$",
    re.I,
)
_DIFFER = re.compile(
    r"^(?P<lead>.+?)\s+differ\s+(?:in|on|for|regarding|with respect to)\s+(?P<aspects>.+?)\s*\??$", re.I
)
_YEAR = re.compile(r"\b(20\d\d)\b")


@dataclass
class RewrittenQuery:
    original: str
    standalone: str
    search_query: str
    expansions: list[str] = field(default_factory=list)
    used_llm: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "original": self.original,
            "standalone": self.standalone,
            "search_query": self.search_query,
            "expansions": self.expansions,
            "used_llm": self.used_llm,
        }


def decompose(query: str) -> list[str]:
    """Split a multi-part or comparative question into sub-questions using rules. Returns ``[query]`` if it can't."""
    text = query.strip().rstrip("?").strip()

    # "how do X and Y differ in A and B" -> one sub-question per aspect
    differ = _DIFFER.match(text)
    if differ:
        aspects = [a.strip() for a in re.split(r",\s*|\s+and\s+", differ.group("aspects")) if a.strip()]
        subject = re.sub(r"^(?:how|what)\s+(?:do|does|did|is|are)\s+", "", differ.group("lead"), flags=re.I)
        if len(aspects) > 1:
            return [f"{subject} {aspect}" for aspect in aspects]

    between = _BETWEEN.match(text) or _VERSUS.match(text)
    if between:
        prefix, a, b = between.group("prefix"), between.group("a").strip(), between.group("b").strip()
        year = _YEAR.search(b)
        if year and not _YEAR.search(a):
            a = f"{a} {year.group(1)}"
        return [f"{prefix} {a}", f"{prefix} {b}"]

    clauses = [c.strip() for c in _SPLIT_CLAUSES.split(text) if c and c.strip()]
    if len(clauses) < 2:
        return [query.strip()]

    topic = _WH_PREFIX.sub("", clauses[0]).strip()
    resolved = [clauses[0]]
    for clause in clauses[1:]:
        if _PRONOUN.search(clause):
            clause = _PRONOUN.sub(topic, clause, count=1)
        elif len(clause.split()) <= 8:
            clause = f"{clause} ({topic})"
        resolved.append(clause)
    return resolved


class QueryRewriter:
    """Turns a raw user question into a better search query.

    Rule-based by default: strip filler, resolve follow-ups from chat history, expand with a glossary.
    With an LLM it asks for a standalone rewrite instead, falling back to the rules if the reply is unusable.
    """

    def __init__(self, llm: LLM | None = None, glossary: dict[str, tuple[str, ...]] | None = None) -> None:
        self.llm = llm
        self.glossary = DEFAULT_GLOSSARY if glossary is None else glossary

    def rewrite(self, query: str, history: list[tuple[str, str]] | None = None) -> RewrittenQuery:
        original = query.strip()
        standalone = _FILLER.sub("", original).strip() or original
        used_llm = False

        if self.llm is not None:
            llm_rewrite = self._llm_rewrite(standalone, history or [])
            if llm_rewrite:
                standalone, used_llm = llm_rewrite, True
        if not used_llm and history:
            last_question = history[-1][0]
            if len(standalone.split()) <= 7 or _FOLLOW_UP.match(standalone) or _PRONOUN.search(standalone):
                standalone = f"{standalone} (context: {last_question})"

        expansions = self._expansions(standalone)
        search_query = f"{standalone} {' '.join(expansions)}".strip()
        return RewrittenQuery(original, standalone, search_query, expansions, used_llm)

    def _expansions(self, text: str) -> list[str]:
        lowered = f" {' '.join(tokenize(text))} "
        stems = {stem(t) for t in tokenize(text)}
        found: list[str] = []
        for canonical, triggers in self.glossary.items():
            for trigger in triggers:
                trigger_tokens = tokenize(trigger)
                phrase = f" {' '.join(trigger_tokens)} "
                if phrase in lowered or (len(trigger_tokens) == 1 and stem(trigger_tokens[0]) in stems):
                    if canonical not in found:
                        found.append(canonical)
                    break
        return found

    def _llm_rewrite(self, query: str, history: list[tuple[str, str]]) -> str | None:
        assert self.llm is not None
        transcript = (
            "\n".join(f"User: {q}\nAssistant: {a[:200]}" for q, a in history[-3:]) or "(no previous turns)"
        )
        prompt = (
            "Rewrite the user's latest question as a standalone search query for a document search engine. "
            "Resolve pronouns using the conversation. Keep identifiers and numbers exactly. "
            'Reply with JSON only: {"query": "..."}\n\n'
            f"Conversation:\n{transcript}\n\nLatest question: {query}"
        )
        try:
            reply = self.llm.generate("You rewrite search queries.", prompt, max_tokens=120).text
            match = re.search(r"\{.*\}", reply, re.S)
            value = json.loads(match.group(0))["query"] if match else None
            return value.strip() if isinstance(value, str) and value.strip() else None
        except Exception:
            return None
