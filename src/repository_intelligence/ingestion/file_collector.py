"""Source file collection and filtering for cloned repositories."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import RepositoryNotFoundError
from repository_intelligence.core.models import AnalysisCoverage, CollectedFile

logger = logging.getLogger(__name__)

_BINARY_SNIFF_BYTES = 8192


class FileCollector:
    """Traverse a repository and collect supported, non-ignored source files."""

    def __init__(self, settings: RepositorySettings | None = None) -> None:
        self._settings = settings or RepositorySettings()

    def collect(self, repo_root: Path) -> list[CollectedFile]:
        """Collect supported files under repo_root in deterministic order."""
        files, _ = self.collect_with_stats(repo_root)
        return files

    def collect_with_stats(self, repo_root: Path) -> tuple[list[CollectedFile], int]:
        """Collect supported files and return (files, skipped_files_count)."""
        files, skipped_count, _ = self.collect_with_coverage(repo_root)
        return files, skipped_count

    def collect_with_coverage(
        self, repo_root: Path
    ) -> tuple[list[CollectedFile], int, AnalysisCoverage]:
        """Collect supported files and return (files, skipped_count, coverage)."""
        root_path = Path(repo_root)
        if not root_path.exists() or not root_path.is_dir():
            raise RepositoryNotFoundError(
                f"Repository directory does not exist: {root_path}"
            )

        repo_root_resolved = root_path.resolve()
        collected: list[CollectedFile] = []
        visited_dirs: set[Path] = {repo_root_resolved}
        ext_counts: Counter[str] = Counter()
        counters: dict[str, int] = {
            "binary_or_large": 0,
            "blocked": 0,
            "unreadable": 0,
        }

        skipped_count = self._walk_directory(
            current_dir=repo_root_resolved,
            repo_root_resolved=repo_root_resolved,
            visited_dirs=visited_dirs,
            collected=collected,
            ext_counts=ext_counts,
            counters=counters,
        )
        collected.sort(key=lambda item: item.relative_path)
        total_scanned = (
            len(collected)
            + sum(ext_counts.values())
            + counters["binary_or_large"]
            + counters["blocked"]
            + counters["unreadable"]
        )
        coverage = AnalysisCoverage(
            total_files_scanned=total_scanned,
            analyzed_python_files=len(collected),
            skipped_by_extension=tuple(ext_counts.most_common(12)),
            skipped_binary_or_large_count=counters["binary_or_large"],
            skipped_blocked_count=counters["blocked"],
            skipped_unreadable_count=counters["unreadable"],
        )
        return collected, skipped_count, coverage

    def _walk_directory(
        self,
        *,
        current_dir: Path,
        repo_root_resolved: Path,
        visited_dirs: set[Path],
        collected: list[CollectedFile],
        ext_counts: Counter[str],
        counters: dict[str, int],
    ) -> int:
        skipped_count = 0
        try:
            entries = sorted(current_dir.iterdir(), key=lambda item: item.name)
        except OSError as exc:
            logger.warning("Skipping inaccessible directory %s: %s", current_dir, exc)
            return skipped_count

        for entry in entries:
            resolved = self._resolve_within_repo(entry, repo_root_resolved)
            if resolved is None:
                counters["unreadable"] += 1
                skipped_count += 1
                continue

            if resolved.is_dir():
                if entry.name in self._settings.ignored_dirs:
                    continue
                if resolved in visited_dirs:
                    continue
                visited_dirs.add(resolved)
                skipped_count += self._walk_directory(
                    current_dir=entry,
                    repo_root_resolved=repo_root_resolved,
                    visited_dirs=visited_dirs,
                    collected=collected,
                    ext_counts=ext_counts,
                    counters=counters,
                )
                continue

            if resolved.is_file():
                collected_file = self._inspect_file(
                    entry=entry,
                    resolved=resolved,
                    repo_root_resolved=repo_root_resolved,
                    ext_counts=ext_counts,
                    counters=counters,
                )
                if collected_file is None:
                    skipped_count += 1
                else:
                    collected.append(collected_file)

        return skipped_count

    @staticmethod
    def _resolve_within_repo(entry: Path, repo_root_resolved: Path) -> Path | None:
        """Resolve an entry and reject symlinks or paths escaping the repo root."""
        try:
            resolved = entry.resolve(strict=True)
        except OSError as exc:
            logger.warning("Skipping inaccessible path %s: %s", entry, exc)
            return None

        if not resolved.is_relative_to(repo_root_resolved):
            logger.warning(
                "Skipping path outside repository root: %s",
                entry,
            )
            return None
        return resolved

    def _inspect_file(
        self,
        *,
        entry: Path,
        resolved: Path,
        repo_root_resolved: Path,
        ext_counts: Counter[str],
        counters: dict[str, int],
    ) -> CollectedFile | None:
        """Apply extension, size, and binary filters to a candidate file."""
        relative_path = entry.relative_to(repo_root_resolved).as_posix()
        if self._settings.is_blocked_file(relative_path):
            logger.debug("Skipping sensitive file %s", entry)
            counters["blocked"] += 1
            return None

        suffix = entry.suffix.lower()
        if suffix not in self._settings.supported_extensions:
            ext_label = suffix if suffix else "(no ext)"
            ext_counts[ext_label] += 1
            return None

        try:
            size_bytes = resolved.stat().st_size
        except OSError as exc:
            logger.warning("Skipping unreadable file %s: %s", entry, exc)
            counters["unreadable"] += 1
            return None

        if size_bytes > self._settings.max_file_size_bytes:
            logger.debug(
                "Skipping oversized file %s (%d bytes)",
                entry,
                size_bytes,
            )
            counters["binary_or_large"] += 1
            return None

        if self._is_binary_file(resolved):
            logger.debug("Skipping binary file %s", entry)
            counters["binary_or_large"] += 1
            return None

        return CollectedFile(relative_path=relative_path, size_bytes=size_bytes)

    @staticmethod
    def _is_binary_file(file_path: Path) -> bool:
        """Check whether the initial bytes of a file contain null bytes."""
        try:
            with file_path.open("rb") as handle:
                chunk = handle.read(_BINARY_SNIFF_BYTES)
        except OSError as exc:
            logger.warning("Skipping unreadable file %s: %s", file_path, exc)
            return True
        return b"\x00" in chunk
