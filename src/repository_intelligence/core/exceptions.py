"""Custom exceptions for Phase 1 repository understanding."""


class RepositoryIntelligenceError(Exception):
    """Base exception for all repository intelligence errors."""


class InvalidRepositoryURLError(RepositoryIntelligenceError):
    """Raised when a supplied repository URL is invalid or unsupported."""


class RepositoryCloneError(RepositoryIntelligenceError):
    """Raised when cloning a repository fails."""


class RepositoryAlreadyExistsError(RepositoryCloneError):
    """Raised when the target clone directory already exists."""


class RepositoryNotFoundError(RepositoryIntelligenceError):
    """Raised when a local repository directory does not exist."""


class InvalidRepositoryPathError(RepositoryIntelligenceError):
    """Raised when a path escapes or is invalid within a repository."""


class FileReadError(RepositoryIntelligenceError):
    """Base exception for errors raised while reading a repository file."""


class RepositoryFileNotFoundError(FileReadError):
    """Raised when a requested file does not exist in the repository."""


class FileSizeLimitError(FileReadError):
    """Raised when a file exceeds the configured maximum size limit."""


class FileEncodingError(FileReadError):
    """Raised when a file cannot be decoded as text."""


class CodeAnalysisError(RepositoryIntelligenceError):
    """Raised when analyzing repository code fails."""


class MetadataStorageError(RepositoryIntelligenceError):
    """Raised when storing or retrieving code metadata in SQLite fails."""


class DependencyAnalysisError(RepositoryIntelligenceError):
    """Raised when building dependency or call graphs fails."""


class AgentConfigurationError(RepositoryIntelligenceError):
    """Raised when Groq LLM configuration or API key is missing or invalid."""


class AgentExecutionError(RepositoryIntelligenceError):
    """Raised when the LangGraph investigation agent fails to run."""


class ChangeImpactError(RepositoryIntelligenceError):
    """Raised when change impact analysis encounters an unrecoverable error."""
