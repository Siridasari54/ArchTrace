"""Phase 5 change impact analysis package."""

from repository_intelligence.impact.git_diff import detect_git_changes
from repository_intelligence.impact.impact_analyzer import (
    assess_change_risk,
    check_caller_compatibility,
    compare_function_signatures,
    detect_changed_functions,
    identify_affected_files_and_tests,
)
from repository_intelligence.impact.models import (
    AffectedFileItem,
    CallerCompatibilityWarning,
    ChangeImpactReport,
    ChangedFunctionInfo,
    GitDiffEntry,
    GitDiffReport,
    RiskAssessment,
    SignatureChange,
    TestRecommendation,
)

__all__ = [
    "AffectedFileItem",
    "CallerCompatibilityWarning",
    "ChangeImpactReport",
    "ChangedFunctionInfo",
    "GitDiffEntry",
    "GitDiffReport",
    "RiskAssessment",
    "SignatureChange",
    "TestRecommendation",
    "assess_change_risk",
    "check_caller_compatibility",
    "compare_function_signatures",
    "detect_changed_functions",
    "detect_git_changes",
    "identify_affected_files_and_tests",
]
