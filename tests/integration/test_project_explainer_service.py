"""Integration tests for ProjectExplainerService caching and error handling."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import AgentConfigurationError
from repository_intelligence.explainer import ProjectEvidence
from repository_intelligence.services.project_explainer_service import (
    ProjectExplainerService,
)
from repository_intelligence.storage.explanation_store import (
    SQLiteExplanationStore,
)

from tests.unit.explainer.conftest import (
    build_analysis,
    build_ingestion_result,
    seed_repo,
)

_MARKDOWN = "## A. Project Overview\nA demo app.\n"


class _FakeExplainer:
    """Explainer stub that counts invocations and returns canned markdown."""

    def __init__(self, content: str = _MARKDOWN, error: Exception | None = None):
        self._content = content
        self._error = error
        self.calls = 0
        self.evidence_seen: list[ProjectEvidence] = []

    def explain(self, evidence: ProjectEvidence) -> str:
        self.calls += 1
        self.evidence_seen.append(evidence)
        if self._error is not None:
            raise self._error
        return self._content


def _service(tmp_path: Path, explainer) -> ProjectExplainerService:
    settings = RepositorySettings(metadata_db_path=tmp_path / "meta.db")
    return ProjectExplainerService(
        settings=settings,
        explainer=explainer,
        explanation_store=SQLiteExplanationStore(tmp_path / "expl.db"),
    )


def _fixtures(tmp_path: Path):
    repo_dir = tmp_path / "sample-app"
    seed_repo(repo_dir)
    return (
        build_ingestion_result(repo_dir),
        build_analysis(repo_dir),
    )


def test_generates_and_caches_explanation(tmp_path: Path) -> None:
    ingestion, analysis = _fixtures(tmp_path)
    explainer = _FakeExplainer()
    service = _service(tmp_path, explainer)

    first = service.explain_project(ingestion, analysis)
    second = service.explain_project(ingestion, analysis)

    assert first.ok and first.markdown == _MARKDOWN and not first.from_cache
    assert second.ok and second.from_cache
    assert explainer.calls == 1
    assert explainer.evidence_seen[0].repository_slug == "octocat__sample-app"


def test_force_refresh_regenerates(tmp_path: Path) -> None:
    ingestion, analysis = _fixtures(tmp_path)
    explainer = _FakeExplainer()
    service = _service(tmp_path, explainer)

    service.explain_project(ingestion, analysis)
    refreshed = service.explain_project(ingestion, analysis, force_refresh=True)

    assert not refreshed.from_cache
    assert explainer.calls == 2


def test_file_change_invalidates_cached_explanation(tmp_path: Path) -> None:
    ingestion, analysis = _fixtures(tmp_path)
    explainer = _FakeExplainer()
    service = _service(tmp_path, explainer)
    service.explain_project(ingestion, analysis)

    repo_dir = Path(ingestion.local_path)
    (repo_dir / "extra.py").write_text("def extra() -> int:\n    return 1\n")
    changed_analysis = build_analysis(repo_dir)
    second = service.explain_project(ingestion, changed_analysis)

    assert not second.from_cache
    assert explainer.calls == 2


def test_onboarding_cached_separately_from_overview(tmp_path: Path) -> None:
    ingestion, analysis = _fixtures(tmp_path)
    explainer = _FakeExplainer()
    service = _service(tmp_path, explainer)

    overview = service.explain_project(ingestion, analysis)
    guide = service.explain_onboarding(ingestion, analysis)

    # Both kinds generate once each and are cached under their own kind.
    assert explainer.calls == 2
    assert overview.ok and not overview.from_cache
    assert guide.ok and not guide.from_cache

    again_overview = service.explain_project(ingestion, analysis)
    again_guide = service.explain_onboarding(ingestion, analysis)
    assert again_overview.from_cache and again_guide.from_cache
    assert explainer.calls == 2


def test_project_guide_cached_separately_from_other_kinds(tmp_path: Path) -> None:
    ingestion, analysis = _fixtures(tmp_path)
    explainer = _FakeExplainer()
    service = _service(tmp_path, explainer)

    guide = service.explain_guide(ingestion, analysis)
    again = service.explain_guide(ingestion, analysis)
    overview = service.explain_project(ingestion, analysis)

    assert guide.ok and not guide.from_cache
    assert again.from_cache
    assert overview.ok and not overview.from_cache
    assert explainer.calls == 2


def test_explanation_citations_are_verified_against_repo_files(
    tmp_path: Path,
) -> None:
    ingestion, analysis = _fixtures(tmp_path)
    markdown = (
        "## Guide\n"
        "Entry is app.py:3.\n"
        "Bad line app.py:999.\n"
        "Missing ghost.py:1.\n"
        "Basename auth.py:2 resolves uniquely.\n"
    )
    explainer = _FakeExplainer(content=markdown)
    service = _service(tmp_path, explainer)

    result = service.explain_project(ingestion, analysis)

    assert result.ok
    assert "app.py:3" in result.markdown
    assert "app.py:999 (unverified)" in result.markdown
    assert "ghost.py:1 (unverified)" in result.markdown
    # services/auth.py is the only auth.py — the bare citation verifies.
    assert "auth.py:2" in result.markdown
    assert "auth.py:2 (unverified)" not in result.markdown


def test_cached_explanation_is_reverified(tmp_path: Path) -> None:
    ingestion, analysis = _fixtures(tmp_path)
    markdown = "See app.py:3 and ghost.py:1.\n"
    explainer = _FakeExplainer(content=markdown)
    service = _service(tmp_path, explainer)
    service.explain_project(ingestion, analysis)

    # Cached results are re-verified on every read, so citations stay honest.
    second = service.explain_project(ingestion, analysis)
    assert second.from_cache
    assert "app.py:3" in second.markdown
    assert "ghost.py:1 (unverified)" in second.markdown


def test_llm_configuration_error_is_returned_not_raised(tmp_path: Path) -> None:
    ingestion, analysis = _fixtures(tmp_path)
    explainer = _FakeExplainer(
        error=AgentConfigurationError("Missing GROQ_API_KEY.")
    )
    service = _service(tmp_path, explainer)

    result = service.explain_project(ingestion, analysis)

    assert not result.ok
    assert "GROQ_API_KEY" in result.error


def test_generic_llm_failure_is_returned_not_raised(tmp_path: Path) -> None:
    ingestion, analysis = _fixtures(tmp_path)
    explainer = _FakeExplainer(error=RuntimeError("rate limited"))
    service = _service(tmp_path, explainer)

    result = service.explain_project(ingestion, analysis)

    assert not result.ok
    assert "rate limited" in result.error

    # Failures must not poison the cache: a retry can succeed later.
    explainer._error = None
    retry = service.explain_project(ingestion, analysis)
    assert retry.ok and not retry.from_cache


def test_guide_marks_unverified_technologies_and_adds_details(
    tmp_path: Path,
) -> None:
    """A technology claim with no reachable-code evidence is marked."""
    repo_dir = tmp_path / "dead-graph-app"
    (repo_dir / "dead").mkdir(parents=True)
    (repo_dir / "dead" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "dead" / "agent.py").write_text(
        "from langgraph.graph import StateGraph\n\n"
        "def build() -> object:\n"
        "    return StateGraph(dict)\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text(
        "def main() -> None:\n    print('hi')\n\n"
        "if __name__ == '__main__':\n    main()\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__dead-graph-svc")

    from repository_intelligence.config.settings import RepositorySettings
    from repository_intelligence.services.dependency_service import (
        DependencyService,
    )

    settings = RepositorySettings(metadata_db_path=tmp_path / "dep.db")
    dep = DependencyService(settings=settings)
    call_graph, call_sites = dep.build_call_graph(repo_dir, analysis)

    explainer = _FakeExplainer(
        "## What is this project?\nIt uses LangGraph for agents.\n"
    )
    service = _service(tmp_path, explainer)

    result = service.explain_guide(
        ingestion,
        analysis,
        call_graph=call_graph,
        call_sites=call_sites,
        force_refresh=True,
    )

    assert "*(unverified)*" in result.markdown
    assert result.details_markdown
    assert "app.py" in result.details_markdown
