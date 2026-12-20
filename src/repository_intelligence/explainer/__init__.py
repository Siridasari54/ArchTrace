"""Project Explainer: evidence collection and Groq-powered explanations."""

from repository_intelligence.explainer.evidence import (
    collect_project_evidence,
)
from repository_intelligence.explainer.explainer import ProjectExplainer
from repository_intelligence.explainer.models import (
    ImportantFile,
    KeyFunction,
    ProjectEvidence,
    ProjectExplanation,
)
from repository_intelligence.explainer.symbol_explainer import explain_symbol

__all__ = [
    "ImportantFile",
    "KeyFunction",
    "ProjectEvidence",
    "ProjectExplanation",
    "ProjectExplainer",
    "collect_project_evidence",
    "explain_symbol",
]
