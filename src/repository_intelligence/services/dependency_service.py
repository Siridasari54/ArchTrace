"""Orchestration service for Phase 3 dependency and execution flow analysis."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from repository_intelligence.analysis.call_graph import CallGraphBuilder
from repository_intelligence.analysis.dependency_graph import (
    FileDependencyGraphBuilder,
)
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import (
    FileReadError,
    RepositoryNotFoundError,
)
from repository_intelligence.core.models import (
    ExecutionFlowResult,
    FileDependencyInfo,
    FunctionCallRelation,
    FunctionCallSite,
    RepositoryAnalysisResult,
)
from repository_intelligence.ingestion.file_reader import SafeFileReader


class DependencyService:
    """Coordinate Phase 3 file dependency, function call graph, and execution flow."""

    def __init__(
        self,
        settings: RepositorySettings | None = None,
        *,
        file_reader: SafeFileReader | None = None,
        file_graph_builder: FileDependencyGraphBuilder | None = None,
        call_graph_builder: CallGraphBuilder | None = None,
    ) -> None:
        self._settings = settings or RepositorySettings()
        self._file_reader = file_reader or SafeFileReader(self._settings)
        self._file_graph_builder = file_graph_builder or FileDependencyGraphBuilder()
        self._call_graph_builder = call_graph_builder or CallGraphBuilder()

    def build_file_dependency_graph(
        self, analysis: RepositoryAnalysisResult
    ) -> nx.DiGraph:
        """Build a directed internal file dependency graph from AST imports."""
        return self._file_graph_builder.build_graph(analysis)

    def get_file_dependencies(
        self, graph: nx.DiGraph, file_path: str
    ) -> FileDependencyInfo:
        """Return direct internal imports and reverse dependents for file_path."""
        return self._file_graph_builder.get_file_dependencies(graph, file_path)

    def get_transitive_dependents(
        self, graph: nx.DiGraph, file_path: str
    ) -> list[str]:
        """Return files that directly or indirectly depend on file_path."""
        return self._file_graph_builder.get_transitive_dependents(graph, file_path)

    def find_circular_dependencies(self, graph: nx.DiGraph) -> list[list[str]]:
        """Return circular file dependency chains if present."""
        return self._file_graph_builder.find_circular_dependencies(graph)

    def build_call_graph(
        self,
        repo_path: Path | str,
        analysis: RepositoryAnalysisResult,
    ) -> tuple[nx.DiGraph, list[FunctionCallSite]]:
        """Extract function calls and build a directed NetworkX function call graph."""
        root_path = Path(repo_path)
        if not root_path.exists() or not root_path.is_dir():
            raise RepositoryNotFoundError(
                f"Repository directory does not exist: {root_path}"
            )

        resolved_root = root_path.resolve()
        sources_by_file: dict[str, str] = {}
        for parsed_file in analysis.files:
            try:
                content = self._file_reader.read_file(
                    resolved_root, parsed_file.file_path
                )
                sources_by_file[parsed_file.file_path] = content.content
            except FileReadError:
                continue

        return self._call_graph_builder.build_graph(analysis, sources_by_file)

    def get_callers(
        self, call_graph: nx.DiGraph, function_identifier: str
    ) -> list[FunctionCallRelation]:
        """Return functions that directly call the selected function."""
        return self._call_graph_builder.get_callers(call_graph, function_identifier)

    def get_callees(
        self, call_graph: nx.DiGraph, function_identifier: str
    ) -> list[FunctionCallRelation]:
        """Return internal functions called by the selected function."""
        return self._call_graph_builder.get_callees(call_graph, function_identifier)

    def trace_execution_flow(
        self,
        call_graph: nx.DiGraph,
        function_identifier: str,
        *,
        direction: str = "both",
        max_depth: int = 3,
    ) -> ExecutionFlowResult:
        """Trace multi-level callers and callees safely with cycle protection."""
        return self._call_graph_builder.trace_execution_flow(
            call_graph,
            function_identifier,
            direction=direction,
            max_depth=max_depth,
        )
