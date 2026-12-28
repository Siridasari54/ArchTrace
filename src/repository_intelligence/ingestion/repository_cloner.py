"""GitHub URL validation and safe repository cloning."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import (
    InvalidRepositoryURLError,
    RepositoryAlreadyExistsError,
    RepositoryCloneError,
)
from repository_intelligence.core.models import RepositoryRef

logger = logging.getLogger(__name__)

_GITHUB_OWNER_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
_GITHUB_REPO_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
_CREDENTIAL_IN_URL_PATTERN = re.compile(r"(https?://)([^/@\s]+)@", re.IGNORECASE)
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _sanitize_text(text: str) -> str:
    """Redact potential embedded credentials from URLs in logs or error messages."""
    return _CREDENTIAL_IN_URL_PATTERN.sub(r"\1***@", text)


class RepositoryCloner:
    """Validate GitHub repository URLs and clone them safely via Git."""

    def __init__(self, settings: RepositorySettings | None = None) -> None:
        self._settings = settings or RepositorySettings()

    def validate_url(self, repo_url: str) -> RepositoryRef:
        """Validate a public GitHub HTTPS URL and return parsed metadata."""
        if not isinstance(repo_url, str):
            raise InvalidRepositoryURLError("Repository URL must be a string.")

        cleaned = repo_url.strip()
        if not cleaned:
            raise InvalidRepositoryURLError("Repository URL must not be empty.")
        if any(char.isspace() for char in cleaned):
            raise InvalidRepositoryURLError(
                "Repository URL must not contain whitespace."
            )

        parsed = urlsplit(cleaned)
        if parsed.scheme.lower() != "https":
            raise InvalidRepositoryURLError(
                "Only HTTPS GitHub repository URLs are supported."
            )
        if parsed.username is not None or parsed.password is not None:
            raise InvalidRepositoryURLError(
                "Repository URL must not contain embedded credentials."
            )
        if parsed.port is not None:
            raise InvalidRepositoryURLError(
                "Repository URL must not specify a custom port."
            )

        hostname = (parsed.hostname or "").lower()
        if hostname not in self._settings.allowed_hosts:
            raise InvalidRepositoryURLError(
                f"Unsupported repository host '{hostname or 'unknown'}'."
            )

        if parsed.query or parsed.fragment:
            raise InvalidRepositoryURLError(
                "Repository URL must not contain query parameters or fragments."
            )

        path_parts = [part for part in parsed.path.strip("/").split("/") if part]
        if len(path_parts) != 2:
            raise InvalidRepositoryURLError(
                "GitHub repository URL must follow https://github.com/<owner>/<repo>."
            )

        owner, raw_repo = path_parts
        if not _GITHUB_OWNER_PATTERN.match(owner):
            raise InvalidRepositoryURLError(
                f"Invalid GitHub repository owner '{owner}'."
            )

        repo_name = raw_repo[:-4] if raw_repo.endswith(".git") else raw_repo
        if (
            not repo_name
            or repo_name in {".", ".."}
            or ".." in repo_name
            or not _GITHUB_REPO_PATTERN.match(repo_name)
        ):
            raise InvalidRepositoryURLError(
                f"Invalid GitHub repository name '{raw_repo}'."
            )

        normalized_url = f"https://{hostname}/{owner}/{repo_name}.git"
        return RepositoryRef(
            raw_url=normalized_url,
            normalized_url=normalized_url,
            owner=owner,
            name=repo_name,
            host=hostname,
        )

    def resolve_target_path(self, repo_ref: RepositoryRef) -> Path:
        """Compute and validate the local clone directory for a repository."""
        base_dir = self._settings.clone_base_dir.resolve()
        if base_dir == _PACKAGE_ROOT or base_dir.is_relative_to(_PACKAGE_ROOT):
            raise RepositoryCloneError(
                "Clone directory must not be located inside the source-code package."
            )

        target_dir = (base_dir / repo_ref.slug).resolve()
        if target_dir == base_dir or not target_dir.is_relative_to(base_dir):
            raise RepositoryCloneError(
                "Resolved repository clone path escapes the configured base directory."
            )
        return target_dir

    def clone(
        self,
        repo_ref: RepositoryRef,
        *,
        reuse_existing: bool = False,
    ) -> Path:
        """Clone the validated repository into the configured local directory."""
        target_dir = self.resolve_target_path(repo_ref)
        base_dir = target_dir.parent

        existed_before = target_dir.exists()
        if existed_before:
            if not target_dir.is_dir():
                raise RepositoryCloneError(
                    f"Clone target exists and is not a directory: {target_dir}"
                )
            if any(target_dir.iterdir()):
                if reuse_existing:
                    self._verify_existing_repo_origin(target_dir, repo_ref)
                    logger.info(
                        "Reusing existing local repository at %s",
                        target_dir,
                    )
                    return target_dir
                raise RepositoryAlreadyExistsError(
                    f"Repository directory already exists: {target_dir}"
                )

        git_executable = shutil.which("git")
        if git_executable is None:
            raise RepositoryCloneError("Git executable was not found on PATH.")

        base_dir.mkdir(parents=True, exist_ok=True)
        command = [
            git_executable,
            "-c",
            "protocol.file.allow=never",
            "-c",
            "core.hooksPath=/dev/null",
            "clone",
            "--no-recurse-submodules",
            "--depth",
            str(max(1, self._settings.clone_depth)),
            "--",
            repo_ref.normalized_url,
            str(target_dir),
        ]
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}

        logger.info("Cloning repository %s into %s", repo_ref.normalized_url, target_dir)
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self._settings.clone_timeout_seconds,
                check=False,
                shell=False,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            self._cleanup_partial_clone(target_dir, existed_before)
            raise RepositoryCloneError(
                f"Timed out after {self._settings.clone_timeout_seconds}s "
                f"while cloning {repo_ref.normalized_url}."
            ) from exc
        except (OSError, subprocess.SubprocessError) as exc:
            self._cleanup_partial_clone(target_dir, existed_before)
            raise RepositoryCloneError(
                f"Failed to execute git clone: {_sanitize_text(str(exc))}"
            ) from exc

        if completed.returncode != 0:
            self._cleanup_partial_clone(target_dir, existed_before)
            stderr = _sanitize_text(completed.stderr.strip())
            lowered = stderr.lower()
            if "rate limit" in lowered or "429" in lowered or "too many requests" in lowered:
                raise RepositoryCloneError(
                    "GitHub rate limit reached while cloning "
                    f"{repo_ref.normalized_url}. Wait a few minutes and try "
                    "again, or authenticate Git to raise the limit."
                )
            if (
                "not found" in lowered
                or "repository not found" in lowered
                or "does not exist" in lowered
                or "authentication failed" in lowered
            ):
                raise RepositoryCloneError(
                    f"Repository not found or not accessible: "
                    f"{repo_ref.normalized_url}. Check the URL and that the "
                    "repository is public."
                )
            detail = f": {stderr}" if stderr else ""
            raise RepositoryCloneError(
                f"Git clone failed with exit code {completed.returncode}{detail}"
            )

        return target_dir

    @staticmethod
    def _verify_existing_repo_origin(target_dir: Path, repo_ref: RepositoryRef) -> None:
        """If target_dir is a Git repository, ensure its origin matches repo_ref."""
        if not (target_dir / ".git").exists():
            return
        git_executable = shutil.which("git")
        if git_executable is None:
            return
        try:
            completed = subprocess.run(
                [git_executable, "-C", str(target_dir), "config", "--get", "remote.origin.url"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                check=False,
                timeout=10,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
        except (OSError, subprocess.SubprocessError):
            return
        if completed.returncode != 0:
            return
        existing = completed.stdout.strip().rstrip("/")
        if not existing:
            return
        existing_norm = existing if existing.endswith(".git") else f"{existing}.git"
        if existing_norm.lower() != repo_ref.normalized_url.lower():
            raise RepositoryCloneError(
                "Existing local clone remote URL does not match the requested "
                f"repository ({_sanitize_text(existing)} != {repo_ref.normalized_url})."
            )

    @staticmethod
    def _cleanup_partial_clone(target_dir: Path, existed_before: bool) -> None:
        """Remove a partially created clone directory after a failed attempt."""
        if not existed_before and target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
