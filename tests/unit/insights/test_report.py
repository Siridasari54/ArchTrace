"""Unit tests for Markdown report generation."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.core.models import (
    RepositoryAnalysisResult,
    RepositoryCodeStats,
    RepositoryIngestionResult,
    RepositoryRef,
    RepositoryTree,
    TreeNode,
)
from repository_intelligence.impact.models import (
    ChangeImpactReport,
    RiskAssessment,
)
from repository_intelligence.insights.hotspots import FileHotspot
from repository_intelligence.insights.report import build_markdown_report


def _make_ingestion() -> RepositoryIngestionResult:
    repo = RepositoryRef(
        raw_url="https://github.com/octocat/sample",
        normalized_url="https://github.com/octocat/sample",
        owner="octocat",
        name="sample",
    )
    tree = RepositoryTree(
        root_name="sample",
        root=TreeNode(name="sample", relative_path="", is_dir=True),
        rendered="sample/",
    )
    return RepositoryIngestionResult(
        repository=repo,
        local_path=Path("data/repositories/octocat__sample"),
        files=(),
        tree=tree,
        skipped_files_count=2,
    )


def _make_analysis() -> RepositoryAnalysisResult:
    stats = RepositoryCodeStats(
        total_files=3,
        parsed_files=3,
        empty_files=0,
        syntax_error_files=0,
        total_functions=4,
        total_classes=1,
        total_methods=2,
        total_imports=5,
    )
    return RepositoryAnalysisResult(
        repository_slug="octocat__sample",
        repo_path=Path("data/repositories/octocat__sample"),
        files=(),
        stats=stats,
    )


def test_report_includes_repo_stats_and_hotspots() -> None:
    report = build_markdown_report(
        ingestion=_make_ingestion(),
        analysis=_make_analysis(),
        hotspots=(
            FileHotspot(file_path="app.py", commit_count=7, last_commit_date="2024-01-01"),
        ),
    )

    assert "# ArchTrace Report — octocat/sample" in report
    assert "Functions: 4" in report
    assert "| 7 | 2024-01-01 | `app.py` |" in report
    assert "Change Impact Analysis" not in report


def test_report_includes_impact_summary_when_provided() -> None:
    impact = ChangeImpactReport(
        baseline_source="git_working_tree",
        baseline_note="Compared working tree against HEAD.",
        risk=RiskAssessment(score=42, level="Medium", reasons=("2 callers affected",)),
    )
    report = build_markdown_report(
        ingestion=_make_ingestion(), impact_report=impact
    )

    assert "## Change Impact Analysis" in report
    assert "**Medium** (score 42/100)" in report
    assert "2 callers affected" in report
