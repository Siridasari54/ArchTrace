"""Centralized configuration for repository ingestion and code analysis."""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

DEFAULT_CLONE_BASE_DIR = Path("data") / "repositories"
DEFAULT_METADATA_DB_PATH = Path("data") / "repomind.db"
DEFAULT_MAX_FILE_SIZE_BYTES = 1 * 1024 * 1024  # 1 MiB
DEFAULT_CLONE_TIMEOUT_SECONDS = 120
DEFAULT_CLONE_DEPTH = 20
DEFAULT_ENCODING = "utf-8"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_API_KEY_ENV = "GROQ_API_KEY"
DEFAULT_AGENT_MAX_STEPS = 5

DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset({"github.com"})
DEFAULT_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".py"})
DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".idea",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".eggs",
        "site-packages",
        "dist",
        "build",
    }
)

# File names/patterns that must never be read into the application, even if a
# caller asks for them explicitly (agent tools, file browser, explainers).
DEFAULT_BLOCKED_FILE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.keystore",
    "*.jks",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "credentials*.json",
    "service-account*.json",
    "secrets*.json",
    "secrets*.yaml",
    "secrets*.yml",
)


@dataclass(frozen=True, slots=True)
class RepositorySettings:
    """Centralized settings controlling cloning, filtering, and file reading."""

    clone_base_dir: Path = DEFAULT_CLONE_BASE_DIR
    metadata_db_path: Path = DEFAULT_METADATA_DB_PATH
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS
    blocked_file_patterns: tuple[str, ...] = DEFAULT_BLOCKED_FILE_PATTERNS
    supported_extensions: frozenset[str] = DEFAULT_SUPPORTED_EXTENSIONS
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES
    clone_timeout_seconds: int = DEFAULT_CLONE_TIMEOUT_SECONDS
    clone_depth: int = DEFAULT_CLONE_DEPTH
    allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS
    default_encoding: str = DEFAULT_ENCODING
    groq_model: str = DEFAULT_GROQ_MODEL
    groq_api_key_env: str = DEFAULT_GROQ_API_KEY_ENV
    agent_max_steps: int = DEFAULT_AGENT_MAX_STEPS

    def __post_init__(self) -> None:
        if self.max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be a positive integer.")
        if self.clone_timeout_seconds <= 0:
            raise ValueError("clone_timeout_seconds must be a positive integer.")
        if not self.default_encoding.strip():
            raise ValueError("default_encoding must be a non-empty string.")
        if self.agent_max_steps <= 0:
            raise ValueError("agent_max_steps must be a positive integer.")

        normalized_exts = frozenset(
            ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            for ext in self.supported_extensions
            if ext.strip()
        )
        if not normalized_exts:
            raise ValueError("supported_extensions must contain at least one extension.")

        normalized_hosts = frozenset(
            host.strip().lower() for host in self.allowed_hosts if host.strip()
        )
        if not normalized_hosts:
            raise ValueError("allowed_hosts must contain at least one host.")

        object.__setattr__(self, "clone_base_dir", Path(self.clone_base_dir))
        object.__setattr__(self, "metadata_db_path", Path(self.metadata_db_path))
        object.__setattr__(self, "supported_extensions", normalized_exts)
        object.__setattr__(self, "allowed_hosts", normalized_hosts)
        object.__setattr__(self, "ignored_dirs", frozenset(self.ignored_dirs))
        object.__setattr__(
            self,
            "blocked_file_patterns",
            tuple(p for p in self.blocked_file_patterns if p.strip()),
        )

    def is_blocked_file(self, relative_path: str | Path) -> bool:
        """Return True when a repo-relative path matches a sensitive-file pattern."""
        if not self.blocked_file_patterns:
            return False
        posix = PurePosixPath(str(relative_path).replace("\\", "/"))
        name = posix.name.lower()
        rel = posix.as_posix().lower()
        for pattern in self.blocked_file_patterns:
            pat = pattern.lower()
            if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel, pat):
                return True
        return False
