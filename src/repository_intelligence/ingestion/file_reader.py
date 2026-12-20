"""Safe file reading within a cloned repository boundary."""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import (
    FileEncodingError,
    FileReadError,
    FileSizeLimitError,
    InvalidRepositoryPathError,
    RepositoryFileNotFoundError,
    RepositoryNotFoundError,
)
from repository_intelligence.core.models import FileContent


class SafeFileReader:
    """Read repository-relative files safely without allowing path traversal."""

    def __init__(self, settings: RepositorySettings | None = None) -> None:
        self._settings = settings or RepositorySettings()

    def read_file(self, repo_root: Path, relative_path: str | Path) -> FileContent:
        """Safely read a text file inside repo_root using a repository-relative path."""
        root_path = Path(repo_root)
        if not root_path.exists() or not root_path.is_dir():
            raise RepositoryNotFoundError(
                f"Repository directory does not exist: {root_path}"
            )

        repo_root_resolved = root_path.resolve()
        resolved_target = self._resolve_safe_file_path(
            repo_root_resolved, relative_path
        )

        normalized_rel = resolved_target.relative_to(repo_root_resolved).as_posix()
        if self._settings.is_blocked_file(normalized_rel):
            raise InvalidRepositoryPathError(
                f"Access to sensitive file '{relative_path}' is blocked."
            )

        if not resolved_target.exists():
            raise RepositoryFileNotFoundError(
                f"File does not exist in repository: {relative_path}"
            )
        if not resolved_target.is_file():
            raise FileReadError(
                f"Requested path is not a regular file: {relative_path}"
            )

        try:
            size_bytes = resolved_target.stat().st_size
        except OSError as exc:
            raise FileReadError(
                f"Unable to inspect file metadata for '{relative_path}': {exc}"
            ) from exc

        if size_bytes > self._settings.max_file_size_bytes:
            raise FileSizeLimitError(
                f"File '{relative_path}' ({size_bytes} bytes) exceeds "
                f"maximum size limit ({self._settings.max_file_size_bytes} bytes)."
            )

        try:
            raw_bytes = resolved_target.read_bytes()
        except OSError as exc:
            raise FileReadError(
                f"Unable to read file '{relative_path}': {exc}"
            ) from exc

        if b"\x00" in raw_bytes:
            raise FileEncodingError(
                f"File '{relative_path}' appears to be binary and cannot be decoded."
            )

        try:
            content = raw_bytes.decode(self._settings.default_encoding, errors="strict")
        except UnicodeDecodeError as exc:
            raise FileEncodingError(
                f"Unable to decode '{relative_path}' as "
                f"{self._settings.default_encoding}: {exc}"
            ) from exc

        return FileContent(
            relative_path=normalized_rel,
            content=content,
            size_bytes=size_bytes,
            encoding=self._settings.default_encoding,
            line_count=len(content.splitlines()),
        )

    @staticmethod
    def _resolve_safe_file_path(
        repo_root_resolved: Path,
        relative_path: str | Path,
    ) -> Path:
        raw_path = str(relative_path).strip() if isinstance(relative_path, Path) else (
            relative_path.strip() if isinstance(relative_path, str) else ""
        )
        if not raw_path:
            raise InvalidRepositoryPathError("Relative file path must not be empty.")
        if "\x00" in raw_path:
            raise InvalidRepositoryPathError(
                "Relative file path must not contain null bytes."
            )

        win_path = PureWindowsPath(raw_path)
        posix_path = PurePosixPath(raw_path.replace("\\", "/"))
        if (
            raw_path.startswith(("/", "\\"))
            or win_path.is_absolute()
            or posix_path.is_absolute()
            or bool(win_path.drive)
        ):
            raise InvalidRepositoryPathError(
                f"Absolute paths are not allowed: '{raw_path}'"
            )

        if ".." in posix_path.parts or ".." in win_path.parts:
            raise InvalidRepositoryPathError(
                f"Path traversal is not allowed: '{raw_path}'"
            )

        candidate = repo_root_resolved.joinpath(*posix_path.parts)
        try:
            resolved_target = candidate.resolve()
        except OSError as exc:
            raise InvalidRepositoryPathError(
                f"Invalid repository path '{raw_path}': {exc}"
            ) from exc

        if (
            resolved_target == repo_root_resolved
            or not resolved_target.is_relative_to(repo_root_resolved)
        ):
            raise InvalidRepositoryPathError(
                f"Resolved path escapes repository root: '{raw_path}'"
            )
        return resolved_target
