"""Orchestration service for the AI Project Explainer with fingerprint caching."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import networkx as nx

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import AgentConfigurationError
from repository_intelligence.core.models import (
    CollectedFile,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)
from repository_intelligence.explainer.evidence import collect_project_evidence
from repository_intelligence.explainer.explainer import ProjectExplainer
from repository_intelligence.explainer.models import (
    ProjectEvidence,
    ProjectExplanation,
)
from repository_intelligence.ingestion.file_collector import FileCollector
from repository_intelligence.storage.analysis_cache import (
    compute_analysis_fingerprint,
)
from repository_intelligence.storage.explanation_store import (
    SQLiteExplanationStore,
)

logger = logging.getLogger(__name__)


class ProjectExplainerService:
    """Coordinate evidence collection, LLM explanation, and result caching."""

    def __init__(
        self,
        settings: RepositorySettings | None = None,
        *,
        file_collector: FileCollector | None = None,
        explainer: ProjectExplainer | None = None,
        explanation_store: SQLiteExplanationStore | None = None,
    ) -> None:
        self._settings = settings or RepositorySettings()
        self._file_collector = file_collector or FileCollector(self._settings)
        self._explainer = explainer or ProjectExplainer(self._settings)
        self._store = explanation_store or SQLiteExplanationStore(
            self._settings.metadata_db_path
        )

    def explain_project(
        self,
        repo_result: RepositoryIngestionResult,
        analysis: RepositoryAnalysisResult,
        *,
        file_graph: nx.DiGraph | None = None,
        force_refresh: bool = False,
    ) -> ProjectExplanation:
        """Return a cached or freshly generated project overview explanation."""
        return self._generate(
            repo_result,
            analysis,
            file_graph=file_graph,
            force_refresh=force_refresh,
            kind="overview",
            generate=self._explainer.explain,
        )

    def explain_onboarding(
        self,
        repo_result: RepositoryIngestionResult,
        analysis: RepositoryAnalysisResult,
        *,
        file_graph: nx.DiGraph | None = None,
        force_refresh: bool = False,
    ) -> ProjectExplanation:
        """Return a cached or freshly generated onboarding guide."""
        return self._generate(
            repo_result,
            analysis,
            file_graph=file_graph,
            force_refresh=force_refresh,
            kind="onboarding",
            generate=getattr(
                self._explainer, "explain_onboarding", self._explainer.explain
            ),
        )

    def explain_guide(
        self,
        repo_result: RepositoryIngestionResult,
        analysis: RepositoryAnalysisResult,
        *,
        file_graph: nx.DiGraph | None = None,
        force_refresh: bool = False,
    ) -> ProjectExplanation:
        """Return a cached or freshly generated merged project guide."""
        return self._generate(
            repo_result,
            analysis,
            file_graph=file_graph,
            force_refresh=force_refresh,
            kind="guide",
            generate=getattr(
                self._explainer, "explain_guide", self._explainer.explain
            ),
        )

    def _generate(
        self,
        repo_result: RepositoryIngestionResult,
        analysis: RepositoryAnalysisResult,
        *,
        file_graph: nx.DiGraph | None,
        force_refresh: bool,
        kind: str,
        generate: Callable[[ProjectEvidence], str],
    ) -> ProjectExplanation:
        """Shared cache-check → evidence → LLM → store pipeline."""
        root = Path(repo_result.local_path).resolve()
        collected = self._collect_files(root)
        fingerprint = compute_analysis_fingerprint(root, collected)
        slug = repo_result.repository.slug

        if not force_refresh:
            cached = self._store.get(slug, fingerprint, kind=kind)
            if cached is not None:
                logger.info("Reusing cached %s for %s", kind, slug)
                return ProjectExplanation(markdown=cached, from_cache=True)

        evidence = collect_project_evidence(
            repo_result,
            analysis,
            settings=self._settings,
            file_graph=file_graph,
        )
        try:
            markdown = generate(evidence)
        except AgentConfigurationError as exc:
            return ProjectExplanation(error=str(exc))
        except Exception as exc:
            logger.warning("%s generation failed: %s", kind, exc)
            return ProjectExplanation(error=f"Generation failed: {exc}")

        self._store.save(slug, fingerprint, markdown, kind=kind)
        return ProjectExplanation(markdown=markdown)

    def _collect_files(self, root: Path) -> list[CollectedFile]:
        """Collect repository files for fingerprint computation."""
        return self._file_collector.collect(root)
