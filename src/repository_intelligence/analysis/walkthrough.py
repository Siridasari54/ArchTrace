"""Entry-point execution walkthrough: link detected entry points to call-graph
nodes and render callee traces as readable steps.

This module only connects existing pieces — entry-point detection
(``entry_points.py``) and call-graph tracing (``call_graph.py``). It never
invents steps: unresolved entry points and empty traces produce empty results.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from repository_intelligence.analysis.call_graph import CallGraphBuilder
from repository_intelligence.analysis.entry_points import EntryPoint

_MODULE_QNAME = "<module>"
_CYCLE_SUFFIX = " (cycle)"


@dataclass(frozen=True, slots=True)
class WalkthroughStep:
    """One readable step in an execution path."""

    name: str
    file_path: str
    line_number: int


@dataclass(frozen=True, slots=True)
class EntryPointWalkthrough:
    """Callee trace paths for a single detected entry point."""

    entry: EntryPoint
    paths: tuple[tuple[WalkthroughStep, ...], ...] = ()


def resolve_entry_point_nodes(
    entry: EntryPoint, graph: nx.DiGraph
) -> tuple[str, ...]:
    """Map an EntryPoint to call-graph node IDs without bare-name ambiguity.

    Function-level entry points match nodes in the *same file* by qualified
    or short name. Module-level entry points (``__main__`` guards, framework
    app objects, scripts) fall back to the file's ``<module>`` pseudo-node.
    """
    file_path = entry.file_path
    matches: list[str] = []
    targets = tuple(getattr(entry, "target_functions", ()))
    if targets:
        target_set = set(targets)
        for node_id, data in graph.nodes(data=True):
            qualified = str(data.get("qualified_name", ""))
            name = str(data.get("name", ""))
            if str(data.get("file_path", "")) == file_path and (
                qualified in target_set or name in target_set
            ):
                matches.append(node_id)
        if not matches:
            for node_id, data in graph.nodes(data=True):
                if str(data.get("name", "")) in target_set:
                    matches.append(node_id)
        if matches:
            return tuple(sorted(set(matches)))

    for node_id, data in graph.nodes(data=True):
        if str(data.get("file_path", "")) != file_path:
            continue
        qualified = str(data.get("qualified_name", ""))
        name = str(data.get("name", ""))
        if entry.name in (qualified, name):
            matches.append(node_id)
    if matches:
        return tuple(sorted(matches))

    module_id = f"{file_path}::{_MODULE_QNAME}"
    return (module_id,) if module_id in graph else ()


def build_entry_point_walkthroughs(
    entries: tuple[EntryPoint, ...] | list[EntryPoint],
    graph: nx.DiGraph,
    *,
    max_depth: int = 3,
    max_paths: int = 8,
) -> tuple[EntryPointWalkthrough, ...]:
    """Trace callees from each entry point into readable step paths."""
    builder = CallGraphBuilder()
    results: list[EntryPointWalkthrough] = []
    for entry in entries:
        paths: list[tuple[WalkthroughStep, ...]] = []
        for node_id in resolve_entry_point_nodes(entry, graph):
            flow = builder.trace_execution_flow(
                graph,
                node_id,
                direction="callees",
                max_depth=max_depth,
                max_paths=max_paths,
            )
            for raw_path in flow.callee_paths:
                steps = _path_to_steps(raw_path, graph)
                if steps:
                    paths.append(steps)
                if len(paths) >= max_paths:
                    break
            if len(paths) >= max_paths:
                break
        results.append(
            EntryPointWalkthrough(entry=entry, paths=tuple(paths[:max_paths]))
        )
    return tuple(results)


def format_node_label(graph: nx.DiGraph, node_id: str) -> str:
    """Return a readable ``name (file:line)`` label for a call-graph node ID.

    Handles ``(cycle)`` markers and ``<module>`` pseudo-nodes; falls back to
    the raw ID only when the node is missing from the graph.
    """
    clean_id = node_id.removesuffix(_CYCLE_SUFFIX)
    data = graph.nodes.get(clean_id)
    if data is None:
        return node_id
    return (
        f"{_step_name(data)} "
        f"({data.get('file_path', '?')}:{data.get('start_line', 1)})"
    )


def _path_to_steps(
    raw_path: tuple[str, ...], graph: nx.DiGraph
) -> tuple[WalkthroughStep, ...]:
    """Convert raw node IDs (with optional cycle markers) into readable steps."""
    steps: list[WalkthroughStep] = []
    for node_id in raw_path:
        clean_id = node_id.removesuffix(_CYCLE_SUFFIX)
        data = graph.nodes.get(clean_id)
        if data is None:
            continue
        steps.append(
            WalkthroughStep(
                name=_step_name(data),
                file_path=str(data.get("file_path", "")),
                line_number=int(data.get("start_line", 1)),
            )
        )
    return tuple(steps)


def _step_name(data: dict) -> str:
    """Return a human-readable label for a call-graph node."""
    qualified = str(data.get("qualified_name", ""))
    if qualified == _MODULE_QNAME:
        return f"{data.get('file_path', '?')} (top-level)"
    return qualified or str(data.get("name", "?"))
