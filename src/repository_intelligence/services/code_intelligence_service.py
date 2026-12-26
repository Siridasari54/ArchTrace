"""Orchestration service for Phase 2 Python code intelligence workflows."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from repository_intelligence.analysis.ast_parser import PythonASTParser
from repository_intelligence.analysis.reference_finder import ReferenceFinder
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import (
    FileReadError,
    RepositoryNotFoundError,
)
from repository_intelligence.core.models import (
    FileParseResult,
    RepositoryAnalysisResult,
    RepositoryCodeStats,
    SymbolMatch,
    SymbolReference,
)
from repository_intelligence.ingestion.file_collector import FileCollector
from repository_intelligence.ingestion.file_reader import SafeFileReader
from repository_intelligence.storage.analysis_cache import (
    SQLiteAnalysisCache,
    compute_analysis_fingerprint,
)
from repository_intelligence.storage.sqlite_store import (
    SQLiteMetadataStore,
    compute_repository_stats,
)

logger = logging.getLogger(__name__)


class CodeIntelligenceService:
    """Coordinate AST parsing, SQLite metadata persistence, symbol search, and references."""

    def __init__(
        self,
        settings: RepositorySettings | None = None,
        *,
        file_collector: FileCollector | None = None,
        file_reader: SafeFileReader | None = None,
        ast_parser: PythonASTParser | None = None,
        reference_finder: ReferenceFinder | None = None,
        metadata_store: SQLiteMetadataStore | None = None,
        analysis_cache: SQLiteAnalysisCache | None = None,
    ) -> None:
        self._settings = settings or RepositorySettings()
        self._file_collector = file_collector or FileCollector(self._settings)
        self._file_reader = file_reader or SafeFileReader(self._settings)
        self._ast_parser = ast_parser or PythonASTParser()
        self._reference_finder = reference_finder or ReferenceFinder()
        self._metadata_store = metadata_store or SQLiteMetadataStore(
            self._settings.metadata_db_path
        )
        self._analysis_cache = analysis_cache or SQLiteAnalysisCache(
            self._settings.metadata_db_path
        )

    @property
    def settings(self) -> RepositorySettings:
        """Return the active repository settings."""
        return self._settings

    def analyze_repository(
        self,
        repo_path: Path | str,
        *,
        repository_slug: str | None = None,
        force_refresh: bool = False,
    ) -> RepositoryAnalysisResult:
        """Collect Python files, parse AST metadata, and persist results to SQLite."""
        root_path = Path(repo_path)
        if not root_path.exists() or not root_path.is_dir():
            raise RepositoryNotFoundError(
                f"Repository directory does not exist: {root_path}"
            )

        resolved_root = root_path.resolve()
        slug = repository_slug or resolved_root.name
        collected_files = self._file_collector.collect(resolved_root)

        fingerprint = compute_analysis_fingerprint(resolved_root, collected_files)
        if not force_refresh:
            cached_analysis = self._load_cached_analysis(slug, resolved_root, fingerprint)
            if cached_analysis is not None:
                logger.info("Reusing cached analysis for repository %s", slug)
                return cached_analysis

        parsed_files: list[FileParseResult] = []
        for item in collected_files:
            try:
                file_data = self._file_reader.read_file(
                    resolved_root, item.relative_path
                )
            except FileReadError as exc:
                logger.warning("Skipping unreadable file %s: %s", item.relative_path, exc)
                parsed_files.append(
                    FileParseResult(
                        file_path=item.relative_path,
                        syntax_error=f"FileReadError: {exc}",
                    )
                )
                continue

            parsed_files.append(
                self._ast_parser.parse_source(
                    file_data.content,
                    file_path=file_data.relative_path,
                )
            )

        file_tuple = tuple(parsed_files)
        stats = compute_repository_stats(file_tuple)
        analysis = RepositoryAnalysisResult(
            repository_slug=slug,
            repo_path=resolved_root,
            files=file_tuple,
            stats=stats,
        )
        self._metadata_store.save_analysis(analysis)
        self._analysis_cache.set_fingerprint(slug, fingerprint)

        logger.info(
            "Analyzed repository %s: %d files, %d functions, %d classes, %d methods",
            slug,
            stats.total_files,
            stats.total_functions,
            stats.total_classes,
            stats.total_methods,
        )
        return analysis

    def _load_cached_analysis(
        self,
        repository_slug: str,
        repo_path: Path,
        fingerprint: str,
    ) -> RepositoryAnalysisResult | None:
        """Return stored analysis when the repository fingerprint is unchanged."""
        if self._analysis_cache.get_fingerprint(repository_slug) != fingerprint:
            return None
        stored = self._metadata_store.get_analysis(repository_slug)
        if stored is None or stored.repo_path != repo_path:
            return None
        return stored

    def get_stored_analysis(
        self, repository_slug: str
    ) -> RepositoryAnalysisResult | None:
        """Load previously persisted code intelligence metadata from SQLite."""
        return self._metadata_store.get_analysis(repository_slug)

    def get_repository_stats(
        self, repository_slug: str
    ) -> RepositoryCodeStats | None:
        """Return stored code statistics for a repository slug."""
        return self._metadata_store.get_stats(repository_slug)

    def search_symbols(
        self,
        repository_slug: str,
        query: str,
        *,
        symbol_type: str | None = None,
    ) -> list[SymbolMatch]:
        """Search stored functions, classes, and methods by name."""
        return self._metadata_store.search_symbols(
            repository_slug,
            query,
            symbol_type=symbol_type,
        )

    def find_references(
        self,
        repo_path: Path | str,
        symbol_name: str,
        *,
        file_paths: Sequence[str] | None = None,
        class_name: str | None = None,
    ) -> list[SymbolReference]:
        """Find best-effort static AST references to a symbol across repository files."""
        root_path = Path(repo_path)
        if not root_path.exists() or not root_path.is_dir():
            raise RepositoryNotFoundError(
                f"Repository directory does not exist: {root_path}"
            )

        target = symbol_name.strip()
        if not target:
            return []

        resolved_root = root_path.resolve()
        candidate_paths = (
            list(file_paths)
            if file_paths is not None
            else [item.relative_path for item in self._file_collector.collect(resolved_root)]
        )

        references: list[SymbolReference] = []
        for rel_path in candidate_paths:
            try:
                file_data = self._file_reader.read_file(resolved_root, rel_path)
            except FileReadError as exc:
                logger.debug("Skipping unreadable file %s during reference search: %s", rel_path, exc)
                continue

            references.extend(
                self._reference_finder.find_references_in_source(
                    file_data.content,
                    symbol_name=target,
                    file_path=file_data.relative_path,
                    class_name=class_name,
                )
            )

        kind_priority = {
            "call": 0,
            "base_class": 1,
            "import": 2,
            "attribute": 3,
            "name": 4,
        }

        def _ref_rank(item: SymbolReference) -> tuple[int, int, str, int]:
            parts = item.file_path.replace("\\", "/").split("/")
            fname = parts[-1]
            is_test = int(
                fname.startswith("test_")
                or fname.endswith("_test.py")
                or "tests" in parts
            )
            return (
                is_test,
                kind_priority.get(item.reference_kind, 5),
                item.file_path,
                item.line_number,
            )

        references.sort(key=_ref_rank)
        return references
