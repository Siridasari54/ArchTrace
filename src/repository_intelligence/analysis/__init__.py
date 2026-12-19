"""Code analysis components for AST parsing, reference discovery, and graphs."""

from repository_intelligence.analysis.ast_parser import PythonASTParser
from repository_intelligence.analysis.call_graph import CallGraphBuilder
from repository_intelligence.analysis.dependency_graph import (
    FileDependencyGraphBuilder,
    resolve_internal_import,
)
from repository_intelligence.analysis.graph_visualizer import build_dependency_figure
from repository_intelligence.analysis.reference_finder import ReferenceFinder

__all__ = [
    "CallGraphBuilder",
    "FileDependencyGraphBuilder",
    "PythonASTParser",
    "ReferenceFinder",
    "build_dependency_figure",
    "resolve_internal_import",
]
