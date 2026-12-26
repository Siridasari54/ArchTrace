"""Tests for the RepoMind Streamlit application across Phases 1-5."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from repository_intelligence.agent.schemas import (
    AgentAnswer,
    AgentEvidenceItem,
    AgentRunResult,
    AgentToolStep,
)
from repository_intelligence.explainer import ProjectExplanation
from repository_intelligence.ingestion.repository_cloner import RepositoryCloner
from repository_intelligence.storage.analysis_cache import SQLiteAnalysisCache
from repository_intelligence.storage.explanation_store import (
    SQLiteExplanationStore,
)
from repository_intelligence.storage.sqlite_store import SQLiteMetadataStore

APP_PATH = Path(__file__).resolve().parents[2] / "app.py"


def _seed_sample_repo(repo_dir: Path) -> None:
    (repo_dir / "services").mkdir(parents=True)
    (repo_dir / "models").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "models" / "user.py").write_text(
        "class User:\n"
        "    def display_name(self) -> str:\n"
        "        return 'user'\n",
        encoding="utf-8",
    )
    (repo_dir / "services" / "auth.py").write_text(
        "from models.user import User\n\n"
        "def authenticate() -> bool:\n"
        "    return True\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text(
        "from services.auth import authenticate\n\n"
        "print('hello repomind')\n"
        "authenticate()\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_auth.py").write_text(
        "from services.auth import authenticate\n\n"
        "def test_authenticate() -> None:\n"
        "    assert authenticate() is True\n",
        encoding="utf-8",
    )


def _patch_repo_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    seed_repo = tmp_path / "seed"
    _seed_sample_repo(seed_repo)
    clone_base = tmp_path / "cloned"
    db_path = tmp_path / "repomind.db"

    st.cache_resource.clear()
    monkeypatch.setattr(
        RepositoryCloner,
        "resolve_target_path",
        lambda self, repo_ref: (clone_base / repo_ref.slug).resolve(),
    )
    # All SQLite-backed services must use the tmp database — never the
    # developer's real data/repomind.db.
    monkeypatch.setattr(
        "repository_intelligence.services.code_intelligence_service."
        "SQLiteMetadataStore",
        lambda _path: SQLiteMetadataStore(db_path),
    )
    monkeypatch.setattr(
        "repository_intelligence.services.code_intelligence_service."
        "SQLiteAnalysisCache",
        lambda _path: SQLiteAnalysisCache(db_path),
    )
    monkeypatch.setattr(
        "repository_intelligence.services.project_explainer_service."
        "SQLiteExplanationStore",
        lambda _path: SQLiteExplanationStore(db_path),
    )
    monkeypatch.setattr("shutil.which", lambda _: "git")

    def fake_clone(
        cmd: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        target_dir = Path(cmd[-1])
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(seed_repo, target_dir)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_clone)

    def fake_explain_guide(
        self,
        repo_result,
        analysis,
        *,
        file_graph=None,
        call_graph=None,
        call_sites=(),
        entry_report=None,
        force_refresh=False,
    ) -> ProjectExplanation:
        return ProjectExplanation(
            markdown=(
                "## What is this project?\nA small demo app.\n"
                "## Who uses it and what can they do?\nDevelopers explore it.\n"
                "## How does it work?\nIt authenticates users.\n"
                "## Technologies and why they are used\nPython.\n"
                "## Limitations and unfinished parts\nNone detected.\n"
            )
        )

    monkeypatch.setattr(
        "repository_intelligence.services.project_explainer_service."
        "ProjectExplainerService.explain_guide",
        fake_explain_guide,
    )

    def fake_explain_modules(self, *args, **kwargs) -> ProjectExplanation:
        return ProjectExplanation(
            markdown=(
                "## services\nHandles authentication.\n"
                "## models\nDefines data structures.\n"
            )
        )

    monkeypatch.setattr(
        "repository_intelligence.services.project_explainer_service."
        "ProjectExplainerService.explain_module_responsibilities",
        fake_explain_modules,
    )
    return seed_repo, db_path


def test_app_initial_render_and_navigation() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()

    assert not at.exception
    assert any("ArchTrace" in md.value for md in at.sidebar.markdown)
    assert at.sidebar.radio[0].value == "🏠  Overview"

    for section in (
        "🧩  Project Parts",
        "✨  Feature Understanding",
        "📄  Code Explorer",
        "🔀  Execution Flow",
        "💬  Ask ArchTrace",
        "⚠️  Change Impact",
        "📊  Reports",
    ):
        at.sidebar.radio[0].set_value(section).run()
        assert not at.exception
        assert any("Connect Repository" in info.value for info in at.info)


def test_app_rejects_invalid_url_gracefully() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()

    at.sidebar.text_input[0].input("https://gitlab.com/org/repo")
    at.sidebar.button[0].click().run()

    assert not at.exception
    assert any("Unsupported repository host" in err.value for err in at.sidebar.error)


def test_app_connects_repository_and_views_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_repo_clone(tmp_path, monkeypatch)

    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    at.sidebar.text_input[0].input("https://github.com/octocat/sample-app")
    at.sidebar.button[0].click().run()

    assert not at.exception
    assert any(
        "octocat/sample-app" in md.value for md in at.sidebar.markdown
    )

    at.sidebar.radio[0].set_value("📄  Code Explorer").run()
    assert any("print('hello repomind')" in code.value for code in at.code)

    auth_button = next(b for b in at.button if b.label == "auth.py")
    auth_button.click().run()
    assert not at.exception
    assert any("def authenticate()" in code.value for code in at.code)
    st.cache_resource.clear()


def test_app_runs_phases_2_to_5_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_repo_clone(tmp_path, monkeypatch)

    def fake_ask(self, question: str, *, context, chat_history=None) -> AgentRunResult:
        return AgentRunResult(
            repository_slug=context.repository_slug,
            steps=[
                AgentToolStep(
                    tool_name="search_symbol",
                    arguments={"query": "authenticate"},
                    result_summary="Found authenticate in services/auth.py:3",
                )
            ],
            answer=AgentAnswer(
                direct_answer="Authentication is implemented in services/auth.py.",
                investigation_summary="Searched symbols and inspected services/auth.py.",
                evidence=[
                    AgentEvidenceItem(
                        file_path="services/auth.py",
                        line_number=3,
                        symbol="authenticate",
                        detail="Returns True.",
                    )
                ],
                limitations="Static best-effort analysis.",
            ),
        )

    monkeypatch.setattr(
        "repository_intelligence.agent.repo_agent.RepositoryInvestigationAgent.ask",
        fake_ask,
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.sidebar.text_input[0].input("https://github.com/octocat/sample-app")
    at.sidebar.button[0].click().run()

    # Overview: only the Project Guide — sections render as expanders
    assert not at.exception
    subheaders = [h.value for h in at.subheader]
    assert subheaders == ["Project Guide"]
    assert not at.metric
    expander_labels = [e.label for e in at.expander]
    assert "What is this project?" in expander_labels
    assert "Limitations and unfinished parts" in expander_labels
    assert any(b.label == "Regenerate guide" for b in at.button)

    # Execution Flow: workflows + call trace + code relationships
    at.sidebar.radio[0].set_value("🔀  Execution Flow").run()
    assert not at.exception
    flow_subheaders = [h.value for h in at.subheader]
    assert "Application Workflows" in flow_subheaders
    assert "Workflow Details" in flow_subheaders
    assert "Technical Call Trace" in flow_subheaders
    assert "Advanced Code Relationships" in flow_subheaders
    assert any(s.key == "flow_target_fn" for s in at.selectbox)

    # Code Explorer: file browser and source viewer
    at.sidebar.radio[0].set_value("📄  Code Explorer").run()
    assert not at.exception
    auth_button = next(b for b in at.button if b.label == "auth.py")
    auth_button.click().run()
    assert not at.exception
    assert any("def authenticate()" in code.value for code in at.code)

    # Project Parts: readable journey/feature diagrams + coverage + module guide
    at.sidebar.radio[0].set_value("🧩  Project Parts").run()
    assert not at.exception
    parts_subheaders = [h.value for h in at.subheader]
    assert "Project Overview" in parts_subheaders
    assert "Application Workflows" in parts_subheaders
    assert "Individual Feature Flows" in parts_subheaders
    assert "Coverage" in parts_subheaders
    assert "Limitations & disabled functionality" in parts_subheaders
    assert "Module Responsibilities" in parts_subheaders

    # Feature Understanding renders without errors
    at.sidebar.radio[0].set_value("✨  Feature Understanding").run()
    assert not at.exception

    # Ask ArchTrace: agent Q&A plus per-symbol AI explanation
    at.sidebar.radio[0].set_value("💬  Ask ArchTrace").run()
    assert not at.exception
    assert any(
        b.label == "Explain this symbol with AI" for b in at.button
    )
    at.chat_input[0].set_value("Where is authentication implemented?").run()
    assert not at.exception
    assert any(
        "Authentication is implemented in services/auth.py." in md.value
        for md in at.markdown
    )

    suggestion = next(
        b for b in at.button if b.label.startswith("Explain this entire project")
    )
    suggestion.click().run()
    assert not at.exception
    assert any(
        "Explain this entire project in simple terms." in md.value
        for md in at.markdown
    )

    # Change Impact (Manual Mode) + hotspots tab
    at.sidebar.radio[0].set_value("⚠️  Change Impact").run()
    assert not at.exception
    mode_radio = next(r for r in at.radio if r.key == "impact_analysis_mode")
    mode_radio.set_value("Manual File / Function Impact").run()
    file_box = next(s for s in at.selectbox if s.key == "impact_manual_file")
    file_box.set_value("services/auth.py").run()
    analyze_btn = next(b for b in at.button if b.label == "Analyze Impact")
    analyze_btn.click().run()
    assert not at.exception
    impact_metrics = {m.label: m.value for m in at.metric}
    assert impact_metrics["Risk Level"] in ("Low", "Medium", "High")
    assert any("pytest tests/test_auth.py" in code.value for code in at.code)

    # Reports
    at.sidebar.radio[0].set_value("📊  Reports").run()
    assert not at.exception
    assert any(
        b.label == "Download Markdown Report" for b in at.download_button
    )

    st.cache_resource.clear()
