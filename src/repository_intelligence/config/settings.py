"""Centralized configuration for repository ingestion and code analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_CLONE_BASE_DIR = Path("data") / "repositories"
DEFAULT_METADATA_DB_PATH = Path("data") / "repomind.db"
DEFAULT_MAX_FILE_SIZE_BYTES = 1 * 1024 * 1024  # 1 MiB
DEFAULT_CLONE_TIMEOUT_SECONDS = 120
DEFAULT_ENCODING = "utf-8"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GROQ_API_KEY_ENV = "GROQ_API_KEY"
DEFAULT_AGENT_MAX_STEPS = 8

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
        "dist",
        "build",
    }
)


@dataclass(frozen=True, slots=True)
class RepositorySettings:
    """Centralized settings controlling cloning, filtering, and file reading."""

    clone_base_dir: Path = DEFAULT_CLONE_BASE_DIR
    metadata_db_path: Path = DEFAULT_METADATA_DB_PATH
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS
    supported_extensions: frozenset[str] = DEFAULT_SUPPORTED_EXTENSIONS
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES
    clone_timeout_seconds: int = DEFAULT_CLONE_TIMEOUT_SECONDS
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
