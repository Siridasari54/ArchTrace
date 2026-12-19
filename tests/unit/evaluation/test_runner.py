"""Tests for the evaluation runner with a stubbed agent (no live LLM)."""

from __future__ import annotations

from pathlib import Path

import pytest

from evaluation.runner import DEFAULT_REPO, build_ingestion_result, run_evaluation
from repository_intelligence.agent.schemas import (
    AgentAnswer,
    AgentEvidenceItem,
    AgentRunResult,
)


class _FakeAgent:
    """Agent stub returning a fixed grounded answer for every question."""

    def ask(self, question: str, *, context, chat_history=None) -> AgentRunResult:
        return AgentRunResult(
            repository_slug=context.repository_slug,
            steps=[],
            answer=AgentAnswer(
                direct_answer=(
                    "This is an inventory CLI tool. Execution starts at "
                    "inventory/cli.py:5 in main()."
                ),
                investigation_summary="Stubbed answer for evaluation tests.",
                evidence=[
                    AgentEvidenceItem(
                        file_path="inventory/cli.py",
                        line_number=5,
                        symbol="main",
                        detail="Entry point.",
                    )
                ],
                limitations="",
            ),
        )


def test_fixture_repo_is_collectable() -> None:
    ingestion = build_ingestion_result(DEFAULT_REPO)
    paths = {f.relative_path for f in ingestion.files}
    assert "inventory/cli.py" in paths
    assert "inventory/service.py" in paths


def test_run_evaluation_scores_rows_and_report() -> None:
    report = run_evaluation(DEFAULT_REPO, agent=_FakeAgent(), limit=3)

    assert len(report.rows) == 3
    assert report.metrics["questions"] == 3.0
    assert 0.0 <= report.metrics["overall_pct"] <= 100.0
    markdown = report.to_markdown()
    assert "RepoMind Agent Evaluation" in markdown
    assert "| ov-1 |" in markdown or "| fi-1 |" in markdown


def test_run_evaluation_records_agent_errors() -> None:
    class _FailingAgent:
        def ask(self, question, *, context, chat_history=None):
            raise RuntimeError("boom")

    report = run_evaluation(DEFAULT_REPO, agent=_FailingAgent(), limit=1)

    assert report.rows[0].error == "boom"
    assert report.rows[0].score.overall == 0.0


def test_run_evaluation_rejects_missing_repo(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_evaluation(tmp_path / "does-not-exist", agent=_FakeAgent())
