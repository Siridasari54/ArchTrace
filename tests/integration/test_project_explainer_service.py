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
