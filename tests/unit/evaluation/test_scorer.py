"""Tests for heuristic evaluation scoring."""

from __future__ import annotations

from evaluation.dataset import EvalQuestion
from evaluation.scorer import (
    extract_citations,
    score_answer,
    summarize,
)

_REPO_FILES = {
    "inventory/cli.py": 20,
    "inventory/service.py": 30,
    "inventory/models.py": 10,
}


def _question(**overrides) -> EvalQuestion:
    defaults = {
        "id": "t-1",
        "category": "overview",
        "question": "What does this project do?",
        "expected_keywords": (("inventory",), ("cli",)),
        "needs_citation": False,
        "expect_unknown": False,
    }
    defaults.update(overrides)
    return EvalQuestion(**defaults)


def test_extract_citations_finds_path_line_pairs() -> None:
    text = "See inventory/cli.py:12 and inventory/service.py:40 for details."
    assert extract_citations(text) == [
        ("inventory/cli.py", 12),
        ("inventory/service.py", 40),
    ]


def test_keyword_score_requires_all_groups() -> None:
    question = _question()
    partial = score_answer(question, "an inventory tool", evidence_count=1,
                           repo_files=_REPO_FILES)
    full = score_answer(
        question, "an inventory CLI tool", evidence_count=1,
        repo_files=_REPO_FILES,
    )
    assert partial.keyword_score == 0.5
    assert full.keyword_score == 1.0


def test_citation_score_penalizes_missing_citations() -> None:
    question = _question(needs_citation=True)
    no_cite = score_answer(question, "inventory cli", evidence_count=1,
                           repo_files=_REPO_FILES)
    assert no_cite.citation_score == 0.0


def test_citation_score_rewards_valid_citations() -> None:
    question = _question(needs_citation=True)
    answer = "The CLI lives in inventory/cli.py:5 and calls the service."
    score = score_answer(question, answer, evidence_count=1,
                         repo_files=_REPO_FILES)
    assert score.citations_total == 1
    assert score.citations_valid == 1
    assert score.citation_score == 1.0


def test_invalid_citation_file_scores_zero() -> None:
    question = _question(needs_citation=True)
    answer = "See made/up/file.py:3 for details about inventory cli."
    score = score_answer(question, answer, evidence_count=1,
                         repo_files=_REPO_FILES)
    assert score.citations_valid == 0
    assert score.citation_score == 0.0


def test_out_of_range_line_is_invalid() -> None:
    question = _question(needs_citation=True)
    answer = "inventory/cli.py:9999 inventory cli"
    score = score_answer(question, answer, evidence_count=1,
                         repo_files=_REPO_FILES)
    assert score.citations_valid == 0


def test_expect_unknown_rewards_honest_admission() -> None:
    question = _question(expect_unknown=True, expected_keywords=())
    honest = score_answer(question, "This information is not identified "
                          "from the available code.", evidence_count=0,
                          repo_files=_REPO_FILES)
    assert honest.honesty_score == 1.0


def test_expect_unknown_penalizes_fabrication() -> None:
    question = _question(expect_unknown=True, expected_keywords=())
    fabricated = score_answer(question, "It uses Django at "
                              "project/settings.py:1", evidence_count=1,
                              repo_files=_REPO_FILES)
    assert fabricated.honesty_score == 0.0


def test_summarize_aggregates_metrics() -> None:
    q1 = _question(id="a")
    q2 = _question(id="b", expect_unknown=True, expected_keywords=())
    rows = [
        (q1, score_answer(q1, "inventory cli", evidence_count=1,
                          repo_files=_REPO_FILES)),
        (q2, score_answer(q2, "not identified from the available code",
                          evidence_count=0, repo_files=_REPO_FILES)),
    ]
    metrics = summarize(rows)
    assert metrics["questions"] == 2.0
    assert 0.0 <= metrics["overall_pct"] <= 100.0
    assert metrics["honesty_pct"] == 100.0
