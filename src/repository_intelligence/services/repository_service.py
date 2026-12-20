"""Orchestration service for Phase 1 repository understanding workflow."""

from __future__ import annotations

import logging
from pathlib import Path

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.models import (
    FileContent,
    RepositoryIngestionResult,
)
from repository_intelligence.ingestion.file_collector import FileCollector
from repository_intelligence.ingestion.file_reader import SafeFileReader
from repository_intelligence.ingestion.repository_cloner import RepositoryCloner
from repository_intelligence.ingestion.repository_tree import RepositoryTreeGenerator

logger = logging.getLogger(__name__)


class RepositoryService:
    """Coordinate URL validation, cloning, file collection, tree building, and reading."""

    def __init__(
        self,
        settings: RepositorySettings | None = None,
        *,
        cloner: RepositoryCloner | None = None,
        file_collector: FileCollector | None = None,
        tree_generator: RepositoryTreeGenerator | None = None,
        file_reader: SafeFileReader | None = None,
    ) -> None:
        self._settings = settings or RepositorySettings()
        self._cloner = cloner or RepositoryCloner(self._settings)
        self._file_collector = file_collector or FileCollector(self._settings)
        self._tree_generator = tree_generator or RepositoryTreeGenerator()
        self._file_reader = file_reader or SafeFileReader(self._settings)

    def ingest_repository(
        self,
        repo_url: str,
        *,
        reuse_existing: bool = False,
    ) -> RepositoryIngestionResult:
        """Execute the full Phase 1 ingestion pipeline for a GitHub repository URL."""
        repo_ref = self._cloner.validate_url(repo_url)
        local_path = self._cloner.clone(repo_ref, reuse_existing=reuse_existing)
        files, skipped_count, coverage = self._file_collector.collect_with_coverage(
            local_path
        )
        tree = self._tree_generator.build_from_paths(
            repo_ref.name,
            [item.relative_path for item in files],
        )

        logger.info(
            "Ingested repository %s/%s: %d files collected, %d skipped",
            repo_ref.owner,
            repo_ref.name,
            len(files),
            skipped_count,
        )
        return RepositoryIngestionResult(
            repository=repo_ref,
            local_path=local_path,
            files=tuple(files),
            tree=tree,
            skipped_files_count=skipped_count,
            coverage=coverage,
        )

    def read_file(self, repo_path: Path | str, relative_path: str | Path) -> FileContent:
        """Safely read a repository-relative file from a cloned repository."""
        return self._file_reader.read_file(Path(repo_path), relative_path)
