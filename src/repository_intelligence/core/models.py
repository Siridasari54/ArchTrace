"""Shared data models for Phase 1 repository ingestion and inspection."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RepositoryRef:
    """Validated metadata identifying a GitHub repository."""

    raw_url: str
    normalized_url: str
    owner: str
    name: str
    host: str = "github.com"

    @property
    def slug(self) -> str:
        """Return a filesystem-safe directory slug for the repository."""
        return f"{self.owner}__{self.name}"


@dataclass(frozen=True, slots=True)
class CollectedFile:
    """Metadata for a collected source file within a repository."""

    relative_path: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class TreeNode:
    """Structured representation of a directory or file node in a repository."""

    name: str
    relative_path: str
    is_dir: bool
    children: tuple[TreeNode, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class RepositoryTree:
    """Both structured and rendered representations of a repository tree."""

    root_name: str
    root: TreeNode
    rendered: str


@dataclass(frozen=True, slots=True)
class FileContent:
    """Result of safely reading a repository file."""

    relative_path: str
    content: str
    size_bytes: int
    encoding: str
    line_count: int


@dataclass(frozen=True, slots=True)
class AnalysisCoverage:
    """Honest accounting of analyzed vs skipped files across a repository."""

    total_files_scanned: int = 0
    analyzed_python_files: int = 0
    skipped_by_extension: tuple[tuple[str, int], ...] = field(default_factory=tuple)
    skipped_binary_or_large_count: int = 0
    skipped_blocked_count: int = 0
    skipped_unreadable_count: int = 0

    @property
    def non_python_file_count(self) -> int:
        return sum(count for _, count in self.skipped_by_extension)

    @property
    def python_share_pct(self) -> float:
        denom = self.analyzed_python_files + self.non_python_file_count
        if denom == 0:
            return 100.0 if self.total_files_scanned == 0 else 0.0
        return round(100.0 * self.analyzed_python_files / denom, 1)


@dataclass(frozen=True, slots=True)
class RepositoryIngestionResult:
    """Structured output produced by the Phase 1 repository workflow."""

    repository: RepositoryRef
    local_path: Path
    files: tuple[CollectedFile, ...]
    tree: RepositoryTree
    skipped_files_count: int = 0
    coverage: AnalysisCoverage = field(default_factory=AnalysisCoverage)

    @property
    def file_paths(self) -> list[str]:
        """Return repository-relative paths for all collected files."""
        return [item.relative_path for item in self.files]

    @property
    def total_files(self) -> int:
        """Return the number of collected source files."""
        return len(self.files)


@dataclass(frozen=True, slots=True)
class FunctionInfo:
    """Extracted metadata for a Python function or class method."""

    name: str
    file_path: str
    start_line: int
    end_line: int
    parameters: tuple[str, ...] = field(default_factory=tuple)
    return_annotation: str | None = None
    return_expressions: tuple[str, ...] = field(default_factory=tuple)
    is_async: bool = False
    class_name: str | None = None

    @property
    def signature(self) -> str:
        """Return a readable signature string for display and search."""
        prefix = "async def" if self.is_async else "def"
        qualified_name = (
            f"{self.class_name}.{self.name}" if self.class_name else self.name
        )
        params = ", ".join(self.parameters)
        ret = f" -> {self.return_annotation}" if self.return_annotation else ""
        return f"{prefix} {qualified_name}({params}){ret}"


@dataclass(frozen=True, slots=True)
class ClassInfo:
    """Extracted metadata for a Python class and its methods."""

    name: str
    file_path: str
    start_line: int
    end_line: int
    bases: tuple[str, ...] = field(default_factory=tuple)
    methods: tuple[FunctionInfo, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ImportInfo:
    """Extracted metadata for a Python import or from-import statement."""

    module: str
    file_path: str
    start_line: int
    end_line: int
    name: str | None = None
    alias: str | None = None
    is_from_import: bool = False

    @property
    def display_statement(self) -> str:
        """Return a readable representation of the import statement."""
        alias_suffix = f" as {self.alias}" if self.alias else ""
        if self.is_from_import:
            imported = self.name or "*"
            return f"from {self.module} import {imported}{alias_suffix}"
        return f"import {self.module}{alias_suffix}"


@dataclass(frozen=True, slots=True)
class FileParseResult:
    """AST extraction result for a single Python source file."""

    file_path: str
    functions: tuple[FunctionInfo, ...] = field(default_factory=tuple)
    classes: tuple[ClassInfo, ...] = field(default_factory=tuple)
    imports: tuple[ImportInfo, ...] = field(default_factory=tuple)
    is_empty: bool = False
    syntax_error: str | None = None


@dataclass(frozen=True, slots=True)
class SymbolMatch:
    """A function, class, or method returned by symbol search."""

    name: str
    symbol_type: str
    file_path: str
    start_line: int
    end_line: int
    class_name: str | None = None
    signature: str = ""


@dataclass(frozen=True, slots=True)
class SymbolReference:
    """A best-effort static AST reference to a symbol in a Python file."""

    symbol_name: str
    file_path: str
    line_number: int
    end_line: int
    reference_kind: str
    context: str = ""


@dataclass(frozen=True, slots=True)
class RepositoryCodeStats:
    """Summary counts for analyzed Python code in a repository."""

    total_files: int
    parsed_files: int
    empty_files: int
    syntax_error_files: int
    total_functions: int
    total_classes: int
    total_methods: int
    total_imports: int


@dataclass(frozen=True, slots=True)
class RepositoryAnalysisResult:
    """Complete Phase 2 AST analysis output for a repository."""

    repository_slug: str
    repo_path: Path
    files: tuple[FileParseResult, ...]
    stats: RepositoryCodeStats


@dataclass(frozen=True, slots=True)
class FileDependencyInfo:
    """Direct internal imports and reverse dependents for a repository file."""

    file_path: str
    imports: tuple[str, ...] = field(default_factory=tuple)
    imported_by: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class FunctionCallSite:
    """Best-effort AST call site extracted from a Python file."""

    caller_id: str
    caller_name: str
    caller_file: str
    callee_expression: str
    callee_name: str
    line_number: int
    callee_id: str | None = None
    callee_file: str | None = None


@dataclass(frozen=True, slots=True)
class FunctionCallRelation:
    """Caller or callee summary for a selected function."""

    function_id: str
    name: str
    file_path: str
    start_line: int
    call_line: int
    class_name: str | None = None


@dataclass(frozen=True, slots=True)
class ExecutionFlowResult:
    """Multi-level caller and callee traversal result for a function."""

    start_function_id: str
    direction: str
    max_depth: int
    caller_paths: tuple[tuple[str, ...], ...] = field(default_factory=tuple)
    callee_paths: tuple[tuple[str, ...], ...] = field(default_factory=tuple)
    related_node_ids: tuple[str, ...] = field(default_factory=tuple)
    has_cycles: bool = False
