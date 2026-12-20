"""Configuration package for repository intelligence."""

from repository_intelligence.config.settings import (
    DEFAULT_ALLOWED_HOSTS,
    DEFAULT_IGNORED_DIRS,
    DEFAULT_MAX_FILE_SIZE_BYTES,
    DEFAULT_SUPPORTED_EXTENSIONS,
    RepositorySettings,
)

__all__ = [
    "DEFAULT_ALLOWED_HOSTS",
    "DEFAULT_IGNORED_DIRS",
    "DEFAULT_MAX_FILE_SIZE_BYTES",
    "DEFAULT_SUPPORTED_EXTENSIONS",
    "RepositorySettings",
]
