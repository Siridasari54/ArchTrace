"""Source file collection and filtering for cloned repositories."""

from __future__ import annotations

import logging
from pathlib import Path

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import RepositoryNotFoundError
from repository_intelligence.core.models import CollectedFile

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
        root_path = Path(repo_root)
        if not root_path.exists() or not root_path.is_dir():
            raise RepositoryNotFoundError(
                f"Repository directory does not exist: {root_path}"
            )

        repo_root_resolved = root_path.resolve()
        collected: list[CollectedFile] = []
        visited_dirs: set[Path] = {repo_root_resolved}

        skipped_count = self._walk_directory(
            current_dir=repo_root_resolved,
            repo_root_resolved=repo_root_resolved,
            visited_dirs=visited_dirs,
            collected=collected,
        )
        collected.sort(key=lambda item: item.relative_path)
        return collected, skipped_count

    def _walk_directory(
        self,
        *,
        current_dir: Path,
        repo_root_resolved: Path,
        visited_dirs: set[Path],
        collected: list[CollectedFile],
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
                )
                continue

            if resolved.is_file():
                collected_file = self._inspect_file(
                    entry=entry,
                    resolved=resolved,
                    repo_root_resolved=repo_root_resolved,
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
    ) -> CollectedFile | None:
        """Apply extension, size, and binary filters to a candidate file."""
        if entry.suffix.lower() not in self._settings.supported_extensions:
            return None

        try:
            size_bytes = resolved.stat().st_size
        except OSError as exc:
            logger.warning("Skipping unreadable file %s: %s", entry, exc)
            return None

        if size_bytes > self._settings.max_file_size_bytes:
            logger.debug(
                "Skipping oversized file %s (%d bytes)",
                entry,
                size_bytes,
            )
            return None

        if self._is_binary_file(resolved):
            logger.debug("Skipping binary file %s", entry)
            return None

        relative_path = entry.relative_to(repo_root_resolved).as_posix()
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
