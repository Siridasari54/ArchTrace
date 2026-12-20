"""Tests for agent answer citation extraction, sanitizing, and tool caching."""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage

from repository_intelligence.agent.citations import (
    citations_to_evidence,
    extract_citations,
    sanitize_answer_text,
)
from repository_intelligence.agent.repo_agent import RepositoryInvestigationAgent
from repository_intelligence.agent.schemas import AgentAnswer, AgentEvidenceItem
from repository_intelligence.config.settings import RepositorySettings

from .test_repo_agent import _FakeToolCallingLLM
from .test_tools import _create_tool_context


def _counts(mapping: dict[str, int | None]):
    def count(path: str) -> int | None:
        return mapping.get(path)

    return count


def test_extract_citations_finds_unique_path_line_pairs() -> None:
    text = (
        "See services/auth.py:3 and app.py:5. "
        "Again services/auth.py:3 and missing.py:9."
    )
    citations = extract_citations(text)
    assert [(c.file_path, c.line_number) for c in citations] == [
        ("services/auth.py", 3),
        ("app.py", 5),
        ("missing.py", 9),
    ]


def test_sanitize_keeps_valid_and_marks_bad_citations() -> None:
    counts = _counts({"real.py": 10})
    cleaned, valid, unverified = sanitize_answer_text(
        "Auth is in real.py:4. Bad line real.py:99. Ghost ghost.py:2.",
        line_count=counts,
    )
    assert "real.py:4" in cleaned
    assert "real.py:99 (unverified)" in cleaned
    assert "ghost.py:2 (unverified)" in cleaned
    assert unverified == 2
    assert [(c.file_path, c.line_number) for c in valid] == [("real.py", 4)]


def test_sanitize_returns_evidence_dicts() -> None:
    evidence = citations_to_evidence(extract_citations("See a.py:2."))
    assert evidence == [
        {
            "file_path": "a.py",
            "line_number": 2,
            "symbol": None,
            "detail": "Cited location verified against the repository.",
        }
    ]


def test_agent_marks_invalid_citations_and_fills_evidence(
    tmp_path: Path,
) -> None:
    ctx = _create_tool_context(tmp_path)
    answer = AgentAnswer(
        direct_answer=(
            "Auth lives in services/auth.py:4. "
            "Also see fake/module.py:1 which does not exist."
        ),
        investigation_summary="Checked services/auth.py:4.",
        evidence=[],
        limitations="",
    )
    fake_llm = _FakeToolCallingLLM(script=[], final_answer=answer)
    agent = RepositoryInvestigationAgent(RepositorySettings(), llm=fake_llm)

    result = agent.ask("Where is auth?", context=ctx)

    assert "services/auth.py:4" in result.answer.direct_answer
    assert "fake/module.py:1 (unverified)" in result.answer.direct_answer
    assert "marked as unverified" in result.answer.limitations
    assert result.answer.evidence[0].file_path == "services/auth.py"
    assert result.answer.evidence[0].line_number == 4


def test_agent_drops_evidence_for_missing_files(tmp_path: Path) -> None:
    ctx = _create_tool_context(tmp_path)
    answer = AgentAnswer(
        direct_answer="Done.",
        investigation_summary="Done.",
        evidence=[
            AgentEvidenceItem(
                file_path="services/auth.py",
                line_number=4,
                detail="real",
            ),
            AgentEvidenceItem(
                file_path="nope/missing.py",
                line_number=1,
                detail="fake",
            ),
            AgentEvidenceItem(
                file_path="services/auth.py",
                line_number=9999,
                detail="bad line",
            ),
        ],
        limitations="",
    )
    fake_llm = _FakeToolCallingLLM(script=[], final_answer=answer)
    agent = RepositoryInvestigationAgent(RepositorySettings(), llm=fake_llm)

    result = agent.ask("Q", context=ctx)

    assert result.answer.evidence[0].file_path == "services/auth.py"
    assert result.answer.evidence[0].line_number == 4
    assert all(e.file_path != "nope/missing.py" for e in result.answer.evidence)
    assert all(e.line_number != 9999 for e in result.answer.evidence)


def test_repeated_identical_tool_calls_are_served_from_cache(
    tmp_path: Path,
) -> None:
    ctx = _create_tool_context(tmp_path)
    answer = AgentAnswer(
        direct_answer="Done.", investigation_summary="Done.", evidence=[]
    )
    fake_llm = _FakeToolCallingLLM(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "search_symbol", "args": {"query": "auth"}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c2", "name": "search_symbol", "args": {"query": "auth"}}
                ],
            ),
            AIMessage(content="done"),
        ],
        final_answer=answer,
    )
    agent = RepositoryInvestigationAgent(RepositorySettings(), llm=fake_llm)

    result = agent.ask("Q", context=ctx)

    assert len(result.steps) == 2
    assert result.steps[0].result_summary == result.steps[1].result_summary
    # Cache hit should be effectively free.
    assert (result.steps[1].duration_ms or 0) < 1.0
