"""Data models for the AI Project Explainer."""

from __future__ import annotations

from dataclasses import dataclass, field

from repository_intelligence.analysis.user_features import FeatureEvidence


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
class KeyClass:
    """A notable class with its location and method count."""

    name: str
    file_path: str
    line_number: int
    method_count: int = 0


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
    key_classes: tuple[KeyClass, ...] = field(default_factory=tuple)
    execution_flows: tuple[str, ...] = field(default_factory=tuple)
    module_connections: tuple[str, ...] = field(default_factory=tuple)
    notable_imports: tuple[tuple[str, int], ...] = field(default_factory=tuple)
    user_features: tuple[FeatureEvidence, ...] = field(default_factory=tuple)
    technology_usage: tuple[tuple[str, tuple[str, ...]], ...] = field(
        default_factory=tuple
    )
    integration_calls: tuple[str, ...] = field(default_factory=tuple)
    code_excerpts: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    placeholder_signals: tuple[str, ...] = field(default_factory=tuple)
    docstrings: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    reachable_technology_usage: tuple[tuple[str, tuple[str, ...]], ...] = field(
        default_factory=tuple
    )
    unreachable_technologies: tuple[tuple[str, tuple[str, ...]], ...] = field(
        default_factory=tuple
    )
    unreachable_entry_points: tuple[str, ...] = field(default_factory=tuple)
    disabled_feature_terms: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ModuleFunction:
    """A key function inside a module, with location and signature."""

    name: str
    file_path: str
    line_number: int
    signature: str = ""
    reachable: bool | None = None  # None = reachability unknown


@dataclass(frozen=True, slots=True)
class ModuleEvidence:
    """Verified facts about one repository module for responsibility text."""

    name: str
    files: tuple[str, ...] = field(default_factory=tuple)
    functions: tuple[ModuleFunction, ...] = field(default_factory=tuple)
    classes: tuple[str, ...] = field(default_factory=tuple)
    imports: tuple[str, ...] = field(default_factory=tuple)
    entry_points: tuple[str, ...] = field(default_factory=tuple)
    external_calls: tuple[str, ...] = field(default_factory=tuple)
    entry_kinds: tuple[str, ...] = field(default_factory=tuple)
    role: str = ""
    status: str = ""  # active | unreachable | unverified
    flags: tuple[str, ...] = field(default_factory=tuple)
    unreachable_files: tuple[str, ...] = field(default_factory=tuple)
    placeholder_paths: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ProjectExplanation:
    """Result of a project explanation attempt (cached or freshly generated)."""

    markdown: str = ""
    error: str = ""
    from_cache: bool = False
    details_markdown: str = ""
    generation_id: str = ""

    @property
    def ok(self) -> bool:
        """Return True when a non-empty explanation was produced."""
        return bool(self.markdown.strip()) and not self.error
