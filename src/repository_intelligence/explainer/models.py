"""Data models for the AI Project Explainer."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ImportantFile:
    """A repository file worth highlighting, with the reason it matters."""

    file_path: str
    reason: str


@dataclass(frozen=True, slots=True)
class KeyFunction:
    """A notable function/method with its location, for onboarding guidance."""

    name: str
    file_path: str
    line_number: int
    signature: str = ""


@dataclass(frozen=True, slots=True)
class ProjectEvidence:
    """Structured, repository-grounded facts used to explain a project."""

    repository_slug: str
    repo_url: str
    total_files: int
    total_functions: int
    total_classes: int
    total_methods: int
    total_imports: int
    top_level_dirs: tuple[tuple[str, int], ...] = field(default_factory=tuple)
    top_imports: tuple[tuple[str, int], ...] = field(default_factory=tuple)
    dependency_files: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    readme_excerpt: str = ""
    entry_point_candidates: tuple[str, ...] = field(default_factory=tuple)
    entry_points: tuple[str, ...] = field(default_factory=tuple)
    key_functions: tuple[KeyFunction, ...] = field(default_factory=tuple)
    important_files: tuple[ImportantFile, ...] = field(default_factory=tuple)
    module_dependency_edges: int = 0


@dataclass(frozen=True, slots=True)
class ProjectExplanation:
    """Result of a project explanation attempt (cached or freshly generated)."""

    markdown: str = ""
    error: str = ""
    from_cache: bool = False

    @property
    def ok(self) -> bool:
        """Return True when a non-empty explanation was produced."""
        return bool(self.markdown.strip()) and not self.error
