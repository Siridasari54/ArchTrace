"""Data models for Phase 5 change impact analysis."""

from __future__ import annotations

from dataclasses import dataclass, field

from repository_intelligence.core.models import FunctionCallRelation


@dataclass(frozen=True, slots=True)
class GitDiffEntry:
    """Changed Python file discovered from Git or manual baseline comparison."""

    file_path: str
    status: str  # "modified", "added", "deleted"
    old_content: str | None = None
    new_content: str | None = None


@dataclass(frozen=True, slots=True)
class GitDiffReport:
    """Collection of changed files and baseline source information."""

    baseline_source: str
    entries: tuple[GitDiffEntry, ...] = field(default_factory=tuple)
    note: str = ""


@dataclass(frozen=True, slots=True)
class SignatureChange:
    """Detected difference between old and new function signatures."""

    change_kind: str
    detail: str
    is_breaking: bool


@dataclass(frozen=True, slots=True)
class ChangedFunctionInfo:
    """Function or method added, removed, or modified in a change set."""

    name: str
    qualified_name: str
    file_path: str
    change_type: str  # "added", "removed", "modified"
    old_start_line: int | None = None
    new_start_line: int | None = None
    old_parameters: tuple[str, ...] = field(default_factory=tuple)
    new_parameters: tuple[str, ...] = field(default_factory=tuple)
    signature_changes: tuple[SignatureChange, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class CallerCompatibilityWarning:
    """Potential incompatibility at an existing call site after a signature change."""

    caller_id: str
    caller_file: str
    call_line: int
    callee_name: str
    reason: str
    verified: bool = True


@dataclass(frozen=True, slots=True)
class AffectedFileItem:
    """Potentially affected file classified as direct or indirect impact."""

    file_path: str
    impact_level: str  # "direct" or "indirect"
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class TestRecommendation:
    """Recommended pytest test file supported by static analysis evidence."""

    __test__ = False

    test_file: str
    reasons: tuple[str, ...] = field(default_factory=tuple)
    suggested_command: str = ""


@dataclass(frozen=True, slots=True)
class RiskAssessment:
    """Explainable rule-based change risk assessment."""

    score: int
    level: str  # "Low", "Medium", "High"
    reasons: tuple[str, ...] = field(default_factory=tuple)
    disclaimer: str = (
        "Rule-based static analysis estimate; not a guaranteed prediction of runtime failures."
    )


@dataclass(frozen=True, slots=True)
class ChangeImpactReport:
    """Complete Phase 5 change impact report."""

    baseline_source: str
    baseline_note: str
    changed_files: tuple[str, ...] = field(default_factory=tuple)
    changed_functions: tuple[ChangedFunctionInfo, ...] = field(default_factory=tuple)
    direct_callers: tuple[FunctionCallRelation, ...] = field(default_factory=tuple)
    indirect_callers: tuple[FunctionCallRelation, ...] = field(default_factory=tuple)
    affected_files: tuple[AffectedFileItem, ...] = field(default_factory=tuple)
    breaking_changes: tuple[str, ...] = field(default_factory=tuple)
    caller_warnings: tuple[CallerCompatibilityWarning, ...] = field(
        default_factory=tuple
    )
    risk: RiskAssessment = field(
        default_factory=lambda: RiskAssessment(score=0, level="Low")
    )
    recommended_tests: tuple[TestRecommendation, ...] = field(default_factory=tuple)
    ai_explanation: str = ""
