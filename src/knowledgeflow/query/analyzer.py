"""Query analysis: how hard is this question, and what kind of retrieval does it need?"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

_CHITCHAT = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|thx|good (morning|afternoon|evening)|bye|goodbye|ok|okay)\b[\s\w!.,]*$",
    re.I,
)
_IDENTIFIER = re.compile(r"\b[A-Z]{2,}[A-Z0-9]*(?:-[A-Z0-9]+)*-\d+[A-Z0-9]*\b|\b[A-Z]{2,5}-[A-Z]{2,}-\d+\b")
_COMPARATIVE = re.compile(
    r"\b(differ(?:s|ent|ence|ences)?|compare[sd]?|comparison|versus|vs\.?|compared (?:to|with)|than|"
    r"change[ds]? (?:from|between)|how did .{1,60}? change|between .{1,60}? and )\b",
    re.I,
)
_WH_AFTER_AND = re.compile(
    r",?\s+(?:and|as well as|also)\s+(?=(?:how|what|when|who|which|where|why|does|do|is|are|can|should)\b)",
    re.I,
)
_WH_WORDS = re.compile(r"\b(what|how|when|who|which|where|why)\b", re.I)
_PERIOD = re.compile(r"\b(?:q[1-4]|20\d\d|first|second|third|fourth)\b", re.I)


class QueryType(str, Enum):
    CHITCHAT = "chitchat"
    LOOKUP = "lookup"
    STANDARD = "standard"
    COMPARATIVE = "comparative"
    MULTI_PART = "multi_part"


@dataclass
class QueryAnalysis:
    query_type: QueryType
    complexity: float
    features: dict[str, object] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "query_type": self.query_type.value,
            "complexity": round(self.complexity, 2),
            "features": self.features,
            "reasons": self.reasons,
        }


class QueryAnalyzer:
    """Rule-based complexity classifier. It is instant, free and explainable (every decision lists its reasons).

    Optionally pass an LLM to override the label for borderline queries; the rules remain the fallback.
    """

    def analyze(self, query: str) -> QueryAnalysis:
        text = query.strip()
        words = text.split()
        if _CHITCHAT.match(text) and "?" not in text and len(words) <= 6:
            return QueryAnalysis(
                QueryType.CHITCHAT, 0.0, {"words": len(words)}, ["greeting or acknowledgement"]
            )

        identifiers = _IDENTIFIER.findall(text)
        comparative = bool(_COMPARATIVE.search(text))
        clauses = [c for c in _WH_AFTER_AND.split(text) if c.strip()]
        multi_clause = len(clauses) > 1
        question_marks = text.count("?")
        and_count = len(re.findall(r"\band\b", text, re.I))
        periods = len(_PERIOD.findall(text))

        complexity = 0.1
        reasons: list[str] = []
        if comparative:
            complexity += 0.35
            reasons.append("asks for a comparison or difference")
        if multi_clause or question_marks > 1:
            complexity += 0.3
            reasons.append("contains more than one question")
        if and_count >= 2:
            complexity += 0.1
            reasons.append("several joined topics")
        if periods >= 2:
            complexity += 0.1
            reasons.append("mentions several time periods")
        if len(words) > 18:
            complexity += 0.1
            reasons.append("long question")
        complexity = min(1.0, complexity)

        if comparative:
            qtype = QueryType.COMPARATIVE
        elif multi_clause or question_marks > 1 or (and_count >= 1 and len(_WH_WORDS.findall(text)) >= 2):
            qtype = QueryType.MULTI_PART
            if "contains more than one question" not in reasons:
                reasons.append("several question words joined by 'and'")
        elif identifiers:
            qtype = QueryType.LOOKUP
            reasons.append(f"contains an identifier ({identifiers[0]}): exact-match terms matter")
        elif complexity < 0.25 and len(words) <= 12:
            qtype = QueryType.LOOKUP
            reasons.append("short, single-fact question")
        else:
            qtype = QueryType.STANDARD
            reasons.append("single question needing some context")

        features = {
            "words": len(words),
            "identifiers": identifiers,
            "comparative": comparative,
            "clauses": len(clauses),
        }
        return QueryAnalysis(qtype, complexity, features, reasons)
