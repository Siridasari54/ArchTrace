"""Static reachability computation for explainer evidence and Parts.

Determines which files/functions are reachable from verified entry points
(call graph + import graph), which entry points are unreachable, and which
workflow runtimes are actually invoked — the evidence base for honest
"used vs. merely present" claims in the Project Guide and Project Parts.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import networkx as nx

from repository_intelligence.analysis.app_architecture import (
    is_dev_entry_point,
)
from repository_intelligence.analysis.entry_points import (
    EntryPoint,
    EntryPointReport,
    detect_entry_points,
)
from repository_intelligence.analysis.walkthrough import (
    resolve_entry_point_nodes,
)
from repository_intelligence.core.models import (
    FunctionCallSite,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)

_MAX_ENTRY_SEEDS = 12
_MAX_REACHABLE_NODES = 1200
_MAX_REACHABLE_DEPTH = 8

# Compiled-graph invocation methods used by LangGraph (and similar
# workflow runtimes). A call site with one of these names in reachable
# code is evidence that a workflow object is actually executed.
_FRAMEWORK_INVOKE_NAMES = frozenset({"invoke", "stream", "ainvoke", "astream"})
def compute_reachable_files(
    call_graph: nx.DiGraph | None,
    entry_report: EntryPointReport,
    *,
    file_graph: nx.DiGraph | None = None,
    call_sites: Iterable[FunctionCallSite] = (),
) -> set[str] | None:
    """Return repo-relative file paths reachable from real app entry points.

    Primary evidence is call-graph BFS from entry-point seeds — a file is
    reachable only when real runtime code calls into it. Merely importing
    a module does NOT make its contents reachable: an imported-but-never-
    called module's technologies stay unverified.

    The single exception is framework-invoked workflows (LangGraph
    ``StateGraph`` graphs): node functions are executed by the framework,
    invisible to call edges. A ``langgraph_workflow`` entry's file counts
    as reachable — together with its import closure, which holds the node
    modules — only when BOTH hold:

    - the file is transitively imported by files containing real,
      confirmed, non-dev entry points, AND
    - the file is itself call-reachable OR reachable code contains a
      compiled-graph invocation call site (``invoke``/``stream``/
      ``ainvoke``/``astream``).

    An imported-but-never-invoked workflow therefore stays unreachable and
    its technologies are honestly reported as unverified.

    Returns ``None`` when reachability cannot be determined (no call graph
    or no real runtime entry-point seeds found in the graph).
    """
    if call_graph is None or call_graph.number_of_nodes() == 0:
        return None

    visited = _call_reachable_nodes(call_graph, entry_report)
    if visited is None:
        return None

    call_reachable_files = {
        str(call_graph.nodes[nid].get("file_path", ""))
        for nid in visited
        if str(call_graph.nodes[nid].get("file_path", ""))
    }
    if not call_reachable_files:
        return None

    reachable_files = set(call_reachable_files)
    if file_graph is not None:
        import_reachable = _import_reachable_files(file_graph, entry_report)
        active_workflows = _active_workflow_files(
            entry_report,
            import_reachable,
            call_reachable_files,
            call_sites,
        )
        if active_workflows:
            reachable_files |= _bfs_files(file_graph, active_workflows)
    return reachable_files


def _call_reachable_nodes(
    call_graph: nx.DiGraph,
    entry_report: EntryPointReport,
) -> set[str] | None:
    """Call-graph node ids reachable from real app entry-point seeds.

    Returns ``None`` when no seeds resolve — callers must treat that as
    "unknown", not "unreachable".
    """
    seeds: list[str] = []
    for entry in _seed_entries(entry_report):
        for node_id in resolve_entry_point_nodes(entry, call_graph):
            clean = node_id.removesuffix(" (cycle)")
            if clean in call_graph:
                seeds.append(clean)
    if not seeds:
        return None

    visited: set[str] = set()
    queue: list[tuple[str, int]] = [(s, 0) for s in seeds]
    while queue and len(visited) < _MAX_REACHABLE_NODES:
        node_id, depth = queue.pop(0)
        if node_id in visited or depth > _MAX_REACHABLE_DEPTH:
            continue
        visited.add(node_id)
        for nxt in call_graph.successors(node_id):
            clean = nxt.removesuffix(" (cycle)")
            if clean in call_graph and clean not in visited:
                queue.append((clean, depth + 1))
    return visited


def compute_reachable_functions(
    call_graph: nx.DiGraph | None,
    entry_report: EntryPointReport,
    *,
    file_graph: nx.DiGraph | None = None,
    call_sites: Iterable[FunctionCallSite] = (),
) -> set[tuple[str, str]] | None:
    """``(file_path, qualified_name)`` pairs confirmed reachable.

    Function-level companion to :func:`compute_reachable_files`: a file
    being reachable does NOT prove every function inside it runs. This
    returns only the functions on traced call paths, plus functions the
    framework is evidenced to invoke (declared node functions of ACTIVE
    LangGraph workflows and functions inside the workflow definition
    file). Returns ``None`` when reachability cannot be determined.
    """
    if call_graph is None or call_graph.number_of_nodes() == 0:
        return None
    visited = _call_reachable_nodes(call_graph, entry_report)
    if visited is None:
        return None

    pairs: set[tuple[str, str]] = set()
    call_reachable_files: set[str] = set()
    for nid in visited:
        data = call_graph.nodes[nid]
        fp = str(data.get("file_path", ""))
        if not fp:
            continue
        call_reachable_files.add(fp)
        qname = str(data.get("qualified_name") or data.get("name") or "")
        pairs.add((fp, qname))
    if not call_reachable_files:
        return None

    # Framework-invoked workflow functions: declared node labels of ACTIVE
    # workflows plus every function in the workflow definition file.
    reachable_files = compute_reachable_files(
        call_graph,
        entry_report,
        file_graph=file_graph,
        call_sites=call_sites,
    )
    if reachable_files is None:
        return None
    import_reachable = (
        _import_reachable_files(file_graph, entry_report)
        if file_graph is not None
        else set()
    )
    active_workflows = _active_workflow_files(
        entry_report,
        import_reachable,
        call_reachable_files,
        call_sites,
    )
    node_names: set[str] = set()
    for entry in entry_report.entries:
        if entry.kind != "langgraph_workflow" or entry.file_path not in active_workflows:
            continue
        for label in _workflow_node_labels(entry):
            node_names.add(_norm_func_name(label))

    for nid, data in call_graph.nodes(data=True):
        fp = str(data.get("file_path", ""))
        if not fp:
            continue
        qname = str(data.get("qualified_name") or data.get("name") or "")
        short = str(data.get("name") or "")
        tail = qname.rsplit(".", 1)[-1]
        if fp in active_workflows or (
            fp in reachable_files
            and (
                _norm_func_name(short) in node_names
                or _norm_func_name(tail) in node_names
            )
        ):
            pairs.add((fp, qname))
    return pairs


def _workflow_node_labels(entry: EntryPoint) -> tuple[str, ...]:
    """Declared node labels of a LangGraph workflow entry."""
    labels = list(entry.node_labels)
    for edge_text in entry.flow_edges:
        for part in re.split(r"\s*(?:->|=>)\s*", edge_text):
            part = part.strip()
            if " via " in part:
                part = part.split(" via ", 1)[0].strip()
            if part and part not in {"START", "END"} and part not in labels:
                labels.append(part)
    return tuple(labels)


def _norm_func_name(text: str) -> str:
    """Normalize a function/node name for framework-label matching."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def compute_unreachable_entry_points(
    entry_report: EntryPointReport,
    reachable_files: set[str] | None,
) -> tuple[str, ...] | None:
    """``file:line`` keys of detected entry points outside reachable code.

    Returns ``None`` when reachability cannot be determined — callers must
    treat that as "unknown", not "unreachable".
    """
    if reachable_files is None:
        return None
    return tuple(
        f"{entry.file_path}:{entry.line_number}"
        for entry in entry_report.entries
        if entry.file_path not in reachable_files
    )


def _active_workflow_files(
    entry_report: EntryPointReport,
    import_reachable: set[str],
    call_reachable_files: set[str],
    call_sites: Iterable[FunctionCallSite],
) -> set[str]:
    """Files of LangGraph workflows with evidence of actual execution."""
    if not import_reachable:
        return set()
    invoke_seen = _has_framework_invoke(call_sites, call_reachable_files)
    active: set[str] = set()
    for entry in entry_report.entries:
        if entry.kind != "langgraph_workflow":
            continue
        if entry.file_path not in import_reachable:
            continue
        if entry.file_path in call_reachable_files or invoke_seen:
            active.add(entry.file_path)
    return active


def _has_framework_invoke(
    call_sites: Iterable[FunctionCallSite],
    reachable_files: set[str],
) -> bool:
    """True when reachable code calls a compiled-graph run method."""
    return any(
        site.callee_name in _FRAMEWORK_INVOKE_NAMES
        and site.caller_file in reachable_files
        for site in call_sites
    )


def _bfs_files(file_graph: nx.DiGraph, seed_files: set[str]) -> set[str]:
    """Transitive import closure of ``seed_files`` over the file graph."""
    seeds = seed_files & set(file_graph.nodes())
    if not seeds:
        return set()
    visited = set(seeds)
    queue = list(seeds)
    while queue:
        node = queue.pop()
        for nxt in file_graph.successors(node):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited


def _import_reachable_files(
    file_graph: nx.DiGraph | None,
    entry_report: EntryPointReport,
) -> set[str]:
    """Files transitively imported by files containing real entry points.

    Uses the SAME seed selection as call-graph reachability (``_seed_entries``)
    so both mechanisms agree on what counts as application entry code.
    """
    if file_graph is None or file_graph.number_of_nodes() == 0:
        return set()
    seed_files = {entry.file_path for entry in _seed_entries(entry_report)}
    return _bfs_files(file_graph, seed_files)


def _reachable_import_roots(
    analysis: RepositoryAnalysisResult,
    call_graph: nx.DiGraph | None,
    entry_report: EntryPointReport,
    *,
    file_graph: nx.DiGraph | None = None,
    call_sites: Iterable[FunctionCallSite] = (),
) -> set[str] | None:
    """Import roots (dotted module first segments) used by reachable code.

    Returns ``None`` when reachability cannot be determined (no call
    graph) — callers then fall back to weaker evidence.
    """
    reachable_files = compute_reachable_files(
        call_graph, entry_report, file_graph=file_graph, call_sites=call_sites
    )
    if reachable_files is None:
        return None

    roots: set[str] = set()
    for parsed in analysis.files:
        if parsed.file_path not in reachable_files:
            continue
        for imp in parsed.imports:
            if imp.module:
                roots.add(imp.module.split(".", 1)[0])
    return roots


def _all_import_roots(analysis: RepositoryAnalysisResult) -> set[str]:
    """Every import root in the repo, reachable or not."""
    roots: set[str] = set()
    for parsed in analysis.files:
        for imp in parsed.imports:
            if imp.module:
                roots.add(imp.module.split(".", 1)[0])
    return roots


def _seed_entries(report: EntryPointReport) -> list[EntryPoint]:
    """Entry points that genuinely anchor real application workflows.

    ``langgraph_workflow`` definitions are intentionally excluded from
    primary seeds: a compiled graph that is never invoked by any web
    route, UI, CLI, or ``__main__`` entry point is unreachable dead code,
    not an active application capability. Developer scripts, benchmark
    tools, and tests are also excluded when real application entry points
    exist.
    """
    priority = {
        "route_handler": 0,
        "streamlit_app": 1,
        "framework_app": 1,
        "wsgi_app": 2,
        "asgi_app": 2,
        "cli_command": 3,
        "script_main": 4,
        "django_management": 5,
    }
    runtime_entries = [
        e
        for e in report.entries
        if e.kind not in {"script_candidate", "langgraph_workflow"}
    ]
    app_entries = [e for e in runtime_entries if not is_dev_entry_point(e)]
    entries = app_entries or runtime_entries
    entries.sort(key=lambda e: (priority.get(e.kind, 9), e.file_path))
    # Reachability is file-level: one resolved seed per file is enough to
    # mark the whole file reachable, so prefer file diversity before
    # spending remaining seed slots on additional entries in known files.
    picked: list[EntryPoint] = []
    seen_files: set[str] = set()
    for entry in entries:
        if entry.file_path not in seen_files:
            picked.append(entry)
            seen_files.add(entry.file_path)
    for entry in entries:
        if len(picked) >= _MAX_ENTRY_SEEDS:
            break
        if entry not in picked:
            picked.append(entry)
    return picked[:_MAX_ENTRY_SEEDS]
