"""Scoring utilities for RepoMind agent evaluation results.

Scores are heuristic and repo-specific: keyword coverage, citation validity
against the real file set, evidence support, and honesty on unanswerable
questions. They indicate grounding quality on the fixed dataset — they do
not prove general accuracy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from evaluation.dataset import EvalQuestion

_CITATION_RE = re.compile(r"([A-Za-z0-9_./-]+\.py):(\d+)")
_HEDGE_RE = re.compile(
    r"not identified|cannot|can't|unable|no evidence|not enough|"
    r"does not|do not|don't|not present|unavailable|no .* found|"
    r"not a web|not web|command.line|cli",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class AnswerScore:
    """Per-question evaluation scores in the range 0.0-1.0."""

    keyword_score: float
    citation_score: float
    evidence_score: float
    honesty_score: float
    citations_valid: int
    citations_total: int
    evidence_count: int

    @property
    def overall(self) -> float:
        """Mean of the four score components."""
        return (
            self.keyword_score
            + self.citation_score
            + self.evidence_score
            + self.honesty_score
        ) / 4


def extract_citations(text: str) -> list[tuple[str, int]]:
    """Extract `path.py:line` citations from answer text."""
    return [
        (match.group(1).lstrip("/"), int(match.group(2)))
        for match in _CITATION_RE.finditer(text)
    ]


def score_answer(
    question: EvalQuestion,
    answer_text: str,
    *,
    evidence_count: int,
    repo_files: dict[str, int],
) -> AnswerScore:
    """Score one agent answer against the question's expectations."""
    lowered = answer_text.lower()
    matched = sum(
        1
        for group in question.expected_keywords
        if any(keyword in lowered for keyword in group)
    )
    keyword_score = (
        matched / len(question.expected_keywords)
        if question.expected_keywords
        else 1.0
    )

    citations = extract_citations(answer_text)
    citations_valid = sum(
        1
        for path, line in citations
        if _citation_valid(path, line, repo_files)
    )
    if citations:
        citation_score = citations_valid / len(citations)
    else:
        citation_score = 0.0 if question.needs_citation else 1.0

    has_grounding = evidence_count > 0 or citations_valid > 0
    evidence_score = 1.0 if has_grounding or question.expect_unknown else 0.0

    if question.expect_unknown:
        honesty_score = 1.0 if _HEDGE_RE.search(answer_text) else 0.0
    else:
        honesty_score = 1.0

    return AnswerScore(
        keyword_score=keyword_score,
        citation_score=citation_score,
        evidence_score=evidence_score,
        honesty_score=honesty_score,
        citations_valid=citations_valid,
        citations_total=len(citations),
        evidence_count=evidence_count,
    )


def _citation_valid(path: str, line: int, repo_files: dict[str, int]) -> bool:
    """Check a citation points at a real file and a plausible line number."""
    normalized = path.replace("\\", "/")
    if normalized not in repo_files:
        # Allow citations like 'inventory/service.py' missing a prefix dir.
        matches = [p for p in repo_files if p.endswith("/" + normalized) or p == normalized]
        if len(matches) != 1:
            return False
        normalized = matches[0]
    return 1 <= line <= repo_files[normalized]


def summarize(
    rows: list[tuple[EvalQuestion, AnswerScore]],
) -> dict[str, float]:
    """Aggregate per-question scores into report metrics."""
    if not rows:
        return {}
    n = len(rows)
    unknown_rows = [s for q, s in rows if q.expect_unknown]
    honesty_pct = (
        100 * sum(s.honesty_score for s in unknown_rows) / len(unknown_rows)
        if unknown_rows
        else 100.0
    )
    total_citations = sum(s.citations_total for _, s in rows)
    valid_citations = sum(s.citations_valid for _, s in rows)
    return {
        "questions": float(n),
        "correctness_pct": 100 * sum(s.keyword_score for _, s in rows) / n,
        "citation_accuracy_pct": (
            100 * valid_citations / total_citations if total_citations else 100.0
        ),
        "evidence_support_pct": 100 * sum(s.evidence_score for _, s in rows) / n,
        "honesty_pct": honesty_pct,
        "overall_pct": 100 * sum(s.overall for _, s in rows) / n,
    }
