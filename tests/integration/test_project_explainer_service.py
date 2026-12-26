"""Integration tests for ProjectExplainerService caching and error handling."""

from __future__ import annotations

import json
from pathlib import Path

from repository_intelligence.analysis.user_features import FeatureEvidence
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import AgentConfigurationError
from repository_intelligence.explainer import ProjectEvidence
from repository_intelligence.ingestion.file_collector import FileCollector
from repository_intelligence.services.project_explainer_service import (
    ProjectExplainerService,
)
from repository_intelligence.storage.analysis_cache import (
    compute_analysis_fingerprint,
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

_GUIDE_MD = (
    "## What is this project?\nA demo app.\n\n"
    "## Who uses it and what can they do?\nDevelopers use it.\n\n"
    "## How does it work?\nIt processes requests.\n\n"
    "## Technologies and why they are used\nPython and SQLite.\n\n"
    "## Limitations and unfinished parts\nNone detected.\n"
)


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


def test_feature_cache_uses_versioned_evidence_response(tmp_path: Path) -> None:
    ingestion, analysis = _fixtures(tmp_path)
    feature = FeatureEvidence(feature_id="route-status", title_hint="Status")

    class FeatureExplainer:
        calls = 0

        def explain_user_features(self, features) -> str:
            self.calls += 1
            return json.dumps(
                [{"feature_id": item.feature_id, "summary": None} for item in features]
            )

    explainer = FeatureExplainer()
    store = SQLiteExplanationStore(tmp_path / "expl.db")
    settings = RepositorySettings(metadata_db_path=tmp_path / "meta.db")
    service = ProjectExplainerService(
        settings=settings,
        explainer=explainer,
        explanation_store=store,
    )
    files = FileCollector(settings).collect(ingestion.local_path)
    old_key = compute_analysis_fingerprint(ingestion.local_path, files)
    store.save(ingestion.repository.slug, old_key, "legacy markdown", kind="features")

    first = service.explain_user_features(
        ingestion, analysis, features=(feature,)
    )
    second = service.explain_user_features(
        ingestion, analysis, features=(feature,)
    )

    assert json.loads(first.markdown) == [
        {"feature_id": "route-status", "summary": None}
    ]
    assert not first.from_cache
    assert second.from_cache
    assert explainer.calls == 1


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
    explainer = _FakeExplainer(content=_GUIDE_MD)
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
        "## What is this project?\nIt uses LangGraph for agents.\n\n"
        "## Who uses it and what can they do?\nDevelopers.\n\n"
        "## How does it work?\nIt processes requests.\n\n"
        "## Technologies and why they are used\nPython.\n\n"
        "## Limitations and unfinished parts\nNone detected.\n"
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


def test_stale_legacy_seven_section_guide_cache_is_bypassed(
    tmp_path: Path,
) -> None:
    """A pre-versioned 7-section row keyed by raw repo fingerprint is ignored."""
    from repository_intelligence.ingestion.file_collector import FileCollector
    from repository_intelligence.storage.analysis_cache import (
        compute_analysis_fingerprint,
    )

    ingestion, analysis = _fixtures(tmp_path)
    store = SQLiteExplanationStore(tmp_path / "expl.db")
    settings = RepositorySettings(metadata_db_path=tmp_path / "meta.db")
    root = Path(ingestion.local_path).resolve()
    raw_fp = compute_analysis_fingerprint(root, FileCollector(settings).collect(root))

    legacy_md = (
        "## 1. What This Project Does\nOld.\n"
        "## 2. Main Features\nOld.\n"
        "## 3. Technology Stack\nOld.\n"
        "## 4. Important Folders & Files\nOld.\n"
        "## 5. How It Works\nOld.\n"
        "## 6. Where To Start Reading\nOld.\n"
        "## 7. Recommended Reading Order\nOld.\n"
    )
    store.save(ingestion.repository.slug, raw_fp, legacy_md, kind="guide")

    fresh_md = (
        "## What is this project?\nFresh.\n"
        "## Who uses it and what can they do?\nFresh.\n"
        "## How does it work?\nFresh.\n"
        "## Technologies and why they are used\nFresh.\n"
        "## Limitations and unfinished parts\nFresh.\n"
    )
    explainer = _FakeExplainer(content=fresh_md)
    service = ProjectExplainerService(
        settings=settings, explainer=explainer, explanation_store=store
    )

    result = service.explain_guide(ingestion, analysis)

    assert result.ok
    assert not result.from_cache
    assert result.generation_id and not result.generation_id.startswith("cache-")
    assert explainer.calls == 1
    assert "What is this project?" in result.markdown
    assert "Where To Start Reading" not in result.markdown


def test_guide_without_sections_fails_honestly_and_is_not_cached(
    tmp_path: Path,
) -> None:
    ingestion, analysis = _fixtures(tmp_path)
    explainer = _FakeExplainer(content="Just a plain fallback sentence.")
    service = _service(tmp_path, explainer)

    result = service.explain_guide(ingestion, analysis)

    assert not result.ok
    assert "incomplete" in result.error.lower()
    assert result.generation_id

    explainer._content = _GUIDE_MD
    retry = service.explain_guide(ingestion, analysis)
    assert retry.ok and not retry.from_cache
    assert explainer.calls == 2


def test_guide_with_placeholder_section_body_is_rejected(
    tmp_path: Path,
) -> None:
    """All five headings but a stub body still fails validation."""
    ingestion, analysis = _fixtures(tmp_path)
    stub_md = (
        "## What is this project?\nA demo app.\n\n"
        "## Who uses it and what can they do?\nDevelopers.\n\n"
        "## How does it work?\nTBD\n\n"
        "## Technologies and why they are used\nPython.\n\n"
        "## Limitations and unfinished parts\nNone detected.\n"
    )
    explainer = _FakeExplainer(content=stub_md)
    service = _service(tmp_path, explainer)

    result = service.explain_guide(ingestion, analysis)

    assert not result.ok
    assert "How does it work?" in result.error


def test_invalid_cached_guide_is_not_served(tmp_path: Path) -> None:
    """A cached row that fails the five-section contract is bypassed."""
    from repository_intelligence.ingestion.file_collector import FileCollector
    from repository_intelligence.services.project_explainer_service import (
        _guide_cache_fingerprint,
    )
    from repository_intelligence.storage.analysis_cache import (
        compute_analysis_fingerprint,
    )

    ingestion, analysis = _fixtures(tmp_path)
    store = SQLiteExplanationStore(tmp_path / "expl.db")
    settings = RepositorySettings(metadata_db_path=tmp_path / "meta.db")
    root = Path(ingestion.local_path).resolve()
    fingerprint = compute_analysis_fingerprint(
        root, FileCollector(settings).collect(root)
    )
    store.save(
        ingestion.repository.slug,
        _guide_cache_fingerprint(fingerprint),
        "## Only one section\nstub\n",
        kind="guide",
    )

    explainer = _FakeExplainer(content=_GUIDE_MD)
    service = ProjectExplainerService(
        settings=settings, explainer=explainer, explanation_store=store
    )

    result = service.explain_guide(ingestion, analysis)

    assert result.ok
    assert not result.from_cache
    assert explainer.calls == 1
