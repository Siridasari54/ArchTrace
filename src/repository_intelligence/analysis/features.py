"""Feature mapping: turn detected entry points into evidence-backed features.

A "feature" here is a concrete, statically detected unit of functionality —
a route handler, CLI/``__main__`` script, web app, or workflow node — linked
to the functions it calls via the existing call graph. Nothing is invented:
every feature cites a real ``file_path:line_number`` and only lists functions
that were actually traced.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from repository_intelligence.analysis.call_graph import CallGraphBuilder
from repository_intelligence.analysis.entry_points import EntryPoint
from repository_intelligence.analysis.walkthrough import resolve_entry_point_nodes

_CYCLE_SUFFIX = " (cycle)"
_MODULE_QNAME = "<module>"

_KIND_LABELS = {
    "route_handler": "Route",
    "script_main": "Script",
    "framework_app": "Web app",
    "streamlit_app": "App",
    "wsgi_app": "WSGI app",
    "asgi_app": "ASGI app",
    "django_app": "Django app",
    "django_urls": "Route config",
    "django_management": "CLI",
    "django_settings": "Config",
    "cli_command": "CLI",
    "langgraph_workflow": "Workflow",
    "script_candidate": "Script candidate",
}


@dataclass(frozen=True, slots=True)
class Feature:
    """A detected feature with the code evidence backing it."""

    name: str
    kind: str
    kind_label: str
    file_path: str
    line_number: int
    detail: str
    confidence: str
    functions: tuple[str, ...]
    files: tuple[str, ...]
    flow_edges: tuple[str, ...] = ()
    function_ids: tuple[str, ...] = ()


def _resolve_target_nodes(
    entry: EntryPoint, graph: nx.DiGraph
) -> list[str]:
    """Resolve graph nodes from explicit target callables first, then entry node."""
    nodes: list[str] = []
    seen: set[str] = set()

    for target in getattr(entry, "target_functions", ()):
        clean = target.strip()
        if not clean:
            continue
        # Prefer same-file match, then unambiguous qualified/short name match.
        same_file = [
            nid
            for nid, data in graph.nodes(data=True)
            if str(data.get("file_path", "")) == entry.file_path
            and clean in (str(data.get("qualified_name", "")), str(data.get("name", "")))
        ]
        matched = same_file or CallGraphBuilder.resolve_function_ids(graph, clean)[:1]
        for nid in matched:
            if nid not in seen:
                seen.add(nid)
                nodes.append(nid)

    if not nodes:
        for nid in resolve_entry_point_nodes(entry, graph)[:1]:
            if nid not in seen:
                seen.add(nid)
                nodes.append(nid)
    return nodes


def detect_features(
    entries: tuple[EntryPoint, ...] | list[EntryPoint],
    graph: nx.DiGraph,
    *,
    max_functions: int = 12,
    max_depth: int = 2,
    max_paths: int = 12,
) -> tuple[Feature, ...]:
    """Map entry points to the functions they reach through the call graph.

    Each feature lists up to ``max_functions`` traced callees as
    ``name (file:line)`` labels plus the distinct files involved. Entry
    points that resolve to no graph node still produce a feature with an
    empty trace — the entry point itself is verified evidence.
    """
    builder = CallGraphBuilder()
    features: list[Feature] = []
    seen: set[tuple[str, str, str, int]] = set()
    for entry in entries:
        key = (entry.kind, entry.name, entry.file_path, entry.line_number)
        if key in seen:
            continue
        seen.add(key)
        functions: list[str] = []
        files: set[str] = set()
        function_ids: list[str] = []
        for node_id in _resolve_target_nodes(entry, graph):
            if node_id not in function_ids:
                function_ids.append(node_id)
            node_data = graph.nodes.get(node_id)
            if node_data is not None:
                fpath = str(node_data.get("file_path", ""))
                if fpath:
                    files.add(fpath)
                label = _node_label(node_data)
                if len(functions) < max_functions and label not in functions:
                    functions.append(label)
            flow = builder.trace_execution_flow(
                graph,
                node_id,
                direction="callees",
                max_depth=max_depth,
                max_paths=max_paths,
            )
            for raw_path in flow.callee_paths:
                for raw_id in raw_path:
                    clean_id = raw_id.removesuffix(_CYCLE_SUFFIX)
                    if clean_id in graph and clean_id not in function_ids:
                        function_ids.append(clean_id)
                    data = graph.nodes.get(clean_id)
                    if data is None:
                        continue
                    fpath = str(data.get("file_path", ""))
                    if fpath:
                        files.add(fpath)
                    if len(functions) >= max_functions:
                        break
                    label = _node_label(data)
                    if label not in functions:
                        functions.append(label)
                if len(functions) >= max_functions:
                    break
            if len(functions) >= max_functions:
                break
        if entry.detail and entry.name and entry.name not in entry.detail:
            name = f"{entry.name} — {entry.detail}"
        else:
            name = entry.detail or entry.name
        features.append(
            Feature(
                name=name,
                kind=entry.kind,
                kind_label=_KIND_LABELS.get(entry.kind, entry.kind),
                file_path=entry.file_path,
                line_number=entry.line_number,
                detail=entry.detail,
                confidence=entry.confidence,
                functions=tuple(functions),
                files=tuple(sorted(files)),
                flow_edges=tuple(getattr(entry, "flow_edges", ())),
                function_ids=tuple(function_ids),
            )
        )
    return tuple(features)


def _node_label(data: dict) -> str:
    """Return a ``name (file:line)`` label for a call-graph node."""
    qualified = str(data.get("qualified_name", ""))
    name = (
        f"{data.get('file_path', '?')} (top-level)"
        if qualified == _MODULE_QNAME
        else qualified or str(data.get("name", "?"))
    )
    return f"{name} ({data.get('file_path', '?')}:{data.get('start_line', 1)})"
