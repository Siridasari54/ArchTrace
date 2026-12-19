"""Module-level architecture overview built from the file dependency graph."""

from __future__ import annotations

from pathlib import PurePosixPath

import networkx as nx


def module_key(file_path: str) -> str:
    """Map a repository file path to its top-level module or package name."""
    parts = PurePosixPath(file_path).parts
    if len(parts) <= 1:
        name = parts[0] if parts else file_path
        return name.removesuffix(".py") or name
    return parts[0]


def build_module_dependency_graph(file_graph: nx.DiGraph) -> nx.DiGraph:
    """Aggregate file-level dependencies into a module-level directed graph."""
    module_graph = nx.DiGraph()
    file_modules: dict[str, str] = {}

    for node in file_graph.nodes():
        key = module_key(str(node))
        file_modules[str(node)] = key
        module_graph.add_node(key, label=key, file_count=0)

    file_counts: dict[str, int] = {}
    for node in file_graph.nodes():
        key = file_modules[str(node)]
        file_counts[key] = file_counts.get(key, 0) + 1
    for key, count in file_counts.items():
        module_graph.nodes[key]["file_count"] = count

    for src, dst in file_graph.edges():
        src_mod = file_modules[str(src)]
        dst_mod = file_modules[str(dst)]
        if src_mod == dst_mod:
            continue
        if module_graph.has_edge(src_mod, dst_mod):
            module_graph[src_mod][dst_mod]["weight"] += 1
        else:
            module_graph.add_edge(src_mod, dst_mod, weight=1)

    return module_graph
