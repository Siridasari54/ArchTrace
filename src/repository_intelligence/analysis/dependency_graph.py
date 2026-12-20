"""Internal Python file dependency identification and NetworkX graph construction."""

from __future__ import annotations

from pathlib import PurePosixPath

import networkx as nx

from repository_intelligence.core.models import (
    FileDependencyInfo,
    ImportInfo,
    RepositoryAnalysisResult,
)


def resolve_internal_import(
    imp: ImportInfo,
    *,
    importing_file: str,
    known_files: set[str],
) -> str | None:
    """Resolve an AST ImportInfo to a repository-relative Python file path, or None."""
    module = imp.module.strip()
    if not module:
        return None

    candidates: list[str] = []
    if module.startswith("."):
        level = len(module) - len(module.lstrip("."))
        remainder = module.lstrip(".")
        current_dir = PurePosixPath(importing_file).parent
        base_dir = current_dir
        for _ in range(level - 1):
            if str(base_dir) in ("", "."):
                return None
            base_dir = base_dir.parent

        base_prefix = "" if str(base_dir) in ("", ".") else base_dir.as_posix()
        rel_mod = remainder.replace(".", "/") if remainder else ""
        if rel_mod:
            candidates.append(f"{base_prefix}/{rel_mod}.py" if base_prefix else f"{rel_mod}.py")
        if imp.is_from_import and imp.name and imp.name != "*":
            sub_mod = f"{rel_mod}/{imp.name}" if rel_mod else imp.name
            candidates.extend(_module_file_candidates(base_prefix, sub_mod))
        if rel_mod:
            candidates.append(
                f"{base_prefix}/{rel_mod}/__init__.py"
                if base_prefix
                else f"{rel_mod}/__init__.py"
            )
    else:
        mod_path = module.replace(".", "/")
        candidates.extend([f"{mod_path}.py", f"src/{mod_path}.py"])
        if imp.is_from_import and imp.name and imp.name != "*":
            sub_mod = f"{mod_path}/{imp.name}"
            candidates.extend(_module_file_candidates("", sub_mod))
            candidates.extend(_module_file_candidates("src", sub_mod))
        candidates.extend([f"{mod_path}/__init__.py", f"src/{mod_path}/__init__.py"])

    for candidate in candidates:
        if candidate in known_files:
            return candidate
    return None


def _module_file_candidates(prefix: str, module_rel_path: str) -> list[str]:
    """Return candidate .py and package __init__.py paths for a module path."""
    if not module_rel_path:
        return []
    full = f"{prefix}/{module_rel_path}" if prefix else module_rel_path
    return [f"{full}.py", f"{full}/__init__.py"]


class FileDependencyGraphBuilder:
    """Build and query a directed NetworkX graph of internal file dependencies."""

    def build_graph(self, analysis: RepositoryAnalysisResult) -> nx.DiGraph:
        """Construct a directed file dependency graph from extracted AST imports."""
        graph = nx.DiGraph()
        known_files = {item.file_path for item in analysis.files}

        for parsed_file in analysis.files:
            graph.add_node(
                parsed_file.file_path,
                label=parsed_file.file_path,
                functions_count=len(parsed_file.functions),
                classes_count=len(parsed_file.classes),
                imports_count=len(parsed_file.imports),
            )

        for parsed_file in analysis.files:
            source_file = parsed_file.file_path
            for imp in parsed_file.imports:
                target_file = resolve_internal_import(
                    imp,
                    importing_file=source_file,
                    known_files=known_files,
                )
                if target_file is None or target_file == source_file:
                    continue

                if graph.has_edge(source_file, target_file):
                    edge_imports: list[str] = graph[source_file][target_file]["imports"]
                    if imp.display_statement not in edge_imports:
                        edge_imports.append(imp.display_statement)
                else:
                    graph.add_edge(
                        source_file,
                        target_file,
                        imports=[imp.display_statement],
                    )

        return graph

    @staticmethod
    def get_file_dependencies(
        graph: nx.DiGraph,
        file_path: str,
    ) -> FileDependencyInfo:
        """Return direct internal imports and reverse dependents for a file."""
        if file_path not in graph:
            return FileDependencyInfo(file_path=file_path)
        imports = tuple(sorted(graph.successors(file_path)))
        imported_by = tuple(sorted(graph.predecessors(file_path)))
        return FileDependencyInfo(
            file_path=file_path,
            imports=imports,
            imported_by=imported_by,
        )

    @staticmethod
    def get_transitive_dependents(
        graph: nx.DiGraph,
        file_path: str,
    ) -> list[str]:
        """Return all files that directly or indirectly depend on file_path."""
        if file_path not in graph:
            return []
        return sorted(nx.ancestors(graph, file_path))

    @staticmethod
    def find_circular_dependencies(graph: nx.DiGraph) -> list[list[str]]:
        """Return deterministic list of circular dependency cycles if any exist."""
        cycles = [list(cycle) for cycle in nx.simple_cycles(graph)]
        cycles.sort(key=lambda c: (len(c), c))
        return cycles
