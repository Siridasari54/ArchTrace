"""Integration tests for Phase 5 ChangeImpactService and Git diff detection."""

from __future__ import annotations

import subprocess
from pathlib import Path

from langchain_core.messages import AIMessage

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.impact.git_diff import detect_git_changes
from repository_intelligence.services.change_impact_service import ChangeImpactService
from repository_intelligence.services.code_intelligence_service import (
    CodeIntelligenceService,
)
from repository_intelligence.services.dependency_service import DependencyService


class _FakeExplanationLLM:
    def invoke(self, messages: list[object]) -> AIMessage:
        assert messages
        return AIMessage(
            content=(
                "Changed Function: `calculate_salary()`\n"
                "Potentially Affected: `employee_service.py`, `api.py`, `tests/test_payroll.py`."
            )
        )


def _seed_payroll_repo(repo: Path) -> None:
    (repo / "tests").mkdir(parents=True)
    (repo / "payroll.py").write_text(
        "def calculate_salary(base: float, bonus: float = 0.0) -> float:\n"
        "    return base + bonus\n",
        encoding="utf-8",
    )
    (repo / "employee_service.py").write_text(
        "from payroll import calculate_salary\n\n"
        "def get_employee_pay(base: float) -> float:\n"
        "    return calculate_salary(base)\n",
        encoding="utf-8",
    )
    (repo / "api.py").write_text(
        "from employee_service import get_employee_pay\n\n"
        "def pay_endpoint() -> float:\n"
        "    return get_employee_pay(1000.0)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_payroll.py").write_text(
        "from payroll import calculate_salary\n\n"
        "def test_calculate_salary() -> None:\n"
        "    assert calculate_salary(100.0, 20.0) == 120.0\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_unrelated.py").write_text(
        "def test_other() -> None:\n    assert 1 + 1 == 2\n",
        encoding="utf-8",
    )


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def test_git_diff_and_full_change_impact_with_breaking_changes(tmp_path: Path) -> None:
    repo = tmp_path / "payroll-repo"
    _seed_payroll_repo(repo)

    # Without .git -> graceful no_git_baseline message
    no_git = detect_git_changes(repo)
    assert no_git.baseline_source == "no_git_baseline"

    # Initialize real git repo, commit baseline, then modify calculate_salary
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Initial baseline")

    # Shallow single-commit clean state
    clean_diff = detect_git_changes(repo)
    assert clean_diff.baseline_source == "single_commit_shallow"

    # Modify payroll.py in working tree with a breaking required parameter
    (repo / "payroll.py").write_text(
        "def calculate_salary(base: float, bonus: float, tax_rate: float) -> float:\n"
        "    return (base + bonus) * (1 - tax_rate)\n",
        encoding="utf-8",
    )

    settings = RepositorySettings(metadata_db_path=tmp_path / "repomind.db")
    code_service = CodeIntelligenceService(settings)
    dep_service = DependencyService(settings)
    impact_service = ChangeImpactService(
        settings, dependency_service=dep_service, llm=_FakeExplanationLLM()
    )

    analysis = code_service.analyze_repository(repo, repository_slug="payroll")
    file_graph = dep_service.build_file_dependency_graph(analysis)
    call_graph, _ = dep_service.build_call_graph(repo, analysis)

    report = impact_service.analyze_git_changes(
        repo,
        analysis,
        file_graph,
        call_graph,
        include_ai_explanation=True,
    )

    assert report.baseline_source == "git_working_tree"
    assert report.changed_files == ("payroll.py",)
    assert [c.name for c in report.changed_functions] == ["calculate_salary"]

    direct_files = {f.file_path for f in report.affected_files if f.impact_level == "direct"}
    indirect_files = {f.file_path for f in report.affected_files if f.impact_level == "indirect"}
    assert "employee_service.py" in direct_files
    assert "tests/test_payroll.py" in direct_files
    assert "api.py" in indirect_files
    assert "tests/test_unrelated.py" not in direct_files | indirect_files

    assert len(report.caller_warnings) >= 1
    assert any("employee_service.py" == w.caller_file for w in report.caller_warnings)
    assert report.risk.level == "High"
    assert [t.test_file for t in report.recommended_tests] == ["tests/test_payroll.py"]
    assert "pytest tests/test_payroll.py" in report.recommended_tests[0].suggested_command
    assert "calculate_salary()" in report.ai_explanation


def test_manual_selection_and_source_comparison_work_without_git(tmp_path: Path) -> None:
    repo = tmp_path / "plain-repo"
    _seed_payroll_repo(repo)

    settings = RepositorySettings(metadata_db_path=tmp_path / "repomind.db")
    code_service = CodeIntelligenceService(settings)
    dep_service = DependencyService(settings)
    impact_service = ChangeImpactService(settings, dependency_service=dep_service)

    analysis = code_service.analyze_repository(repo, repository_slug="plain")
    file_graph = dep_service.build_file_dependency_graph(analysis)
    call_graph, _ = dep_service.build_call_graph(repo, analysis)

    report = impact_service.analyze_manual_selection(
        repo,
        analysis,
        file_graph,
        call_graph,
        file_path="payroll.py",
        function_qnames=["calculate_salary"],
        include_ai_explanation=False,
    )

    assert report.baseline_source == "manual_selection"
    assert [c.name for c in report.direct_callers] == [
        "get_employee_pay",
        "test_calculate_salary",
    ]
    assert [c.name for c in report.indirect_callers] == ["pay_endpoint"]
    assert [t.test_file for t in report.recommended_tests] == ["tests/test_payroll.py"]
