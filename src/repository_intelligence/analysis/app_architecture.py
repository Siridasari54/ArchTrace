"""Deterministic application-architecture flow extraction.

Builds readable "application journey" graphs from verified static-analysis
artifacts: detected entry points, the function call graph, and unresolved
call sites (which reveal external API / database / file-I/O interactions).

Nothing here invents runtime behavior: every stage node is a real call-graph
node reached by tracing callees from a detected entry point; external and
storage nodes come from actual unresolved call sites; output nodes are
explicitly marked as inferred from the entry-point kind.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import networkx as nx

from repository_intelligence.analysis.call_graph import CallGraphBuilder
from repository_intelligence.analysis.entry_points import (
    EntryPoint,
    EntryPointReport,
    detect_entry_points,
)
from repository_intelligence.analysis.flow_regions import (
    SourceIndex,
    docstring_first_sentence,
)
from repository_intelligence.analysis.walkthrough import resolve_entry_point_nodes
from repository_intelligence.core.models import (
    FunctionCallSite,
    FunctionInfo,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)
from repository_intelligence.insights.architecture import choose_module_key_fn

_MAX_FLOWS = 5
_MAX_STAGES = 12
_MAX_PATHS = 6
_MAX_DEPTH = 4
_MAX_OVERALL_STAGES = 18
_MAX_OVERALL_SEEDS = 15
_CYCLE_SUFFIX = " (cycle)"
_MODULE_PSEUDO = "<module>"

# Modules treated as persistent storage / data services.
_STORAGE_PREFIXES = (
    "sqlite3",
    "sqlite",
    "sqlalchemy",
    "psycopg2",
    "psycopg",
    "asyncpg",
    "aiomysql",
    "pymysql",
    "motor",
    "pymongo",
    "mongo",
    "redis",
    "aioredis",
    "databases",
    "tortoise",
    "peewee",
    "supabase",
    "firebase_admin",
    "firebase",
    "tinydb",
    "dataset",
    "chromadb",
    "pinecone",
    "weaviate",
    "qdrant_client",
    "milvus",
    "pymilvus",
    "duckdb",
    "neo4j",
    "elasticsearch",
    "opensearchpy",
    "meilisearch",
    "typesense",
    "influxdb",
    "clickhouse",
)

# Modules treated as external APIs / third-party services.
_EXTERNAL_PREFIXES = (
    "httpx",
    "requests",
    "aiohttp",
    "urllib3",
    "openai",
    "anthropic",
    "groq",
    "cohere",
    "mistralai",
    "together",
    "replicate",
    "huggingface_hub",
    "ollama",
    "google.generativeai",
    "google.genai",
    "google.cloud",
    "github",
    "boto3",
    "botocore",
    "azure",
    "stripe",
    "twilio",
    "sendgrid",
    "slack_sdk",
    "slack",
    "discord",
    "telethon",
    "gspread",
    "googleapiclient",
    "langsmith",
    "langchain_openai",
    "langchain_anthropic",
    "langchain_groq",
    "wandb",
    "mlflow",
    "comet_ml",
    "dagshub",
)

# Script filenames that are development/maintenance utilities, not
# user-facing application workflows.
_DEV_SCRIPT_PREFIXES = (
    "test_",
    "seed_",
    "verify_",
    "eval",
    "benchmark",
    "bench_",
    "migrate_",
    "fixture",
    "debug_",
    "demo_",
)

# Directory prefixes whose contents are development tooling, tests,
# benchmarks, or standalone utilities rather than the running application.
_DEV_ENTRY_DIR_PREFIXES = (
    "scripts/",
    "tools/",
    "tests/",
    "test/",
    "benchmarks/",
    "benchmark/",
)


def is_dev_script_path(file_path: str) -> bool:
    """Return True for maintenance/dev scripts that are not app workflows."""
    name = PurePosixPath(file_path).name.lower()
    return name.startswith(_DEV_SCRIPT_PREFIXES)


def is_dev_entry_point(entry: EntryPoint) -> bool:
    """True when an entry point lives in dev/tooling/test/benchmark code.

    Covers dev directory prefixes, dev-script filename conventions, and
    test-file naming — regardless of the detected entry kind.
    """
    path = entry.file_path
    if path.startswith(_DEV_ENTRY_DIR_PREFIXES):
        return True
    name = PurePosixPath(path).name.lower()
    return (
        is_dev_script_path(path)
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


# Function-name fragments that indicate fallback / error-handling paths.
_FALLBACK_NAME_RE = re.compile(
    r"fallback|retry|reconnect|handle_error|error_handler|_except|recover|degraded",
    re.IGNORECASE,
)



# Bare builtin calls that indicate local file persistence.
_STORAGE_CALL_NAMES = {"open", "write_text", "write_bytes"}

_OUTPUT_BY_KIND = {
    "route_handler": (
        "HTTP response",
        "The web framework returns the handler's result to the client "
        "as an HTTP response.",
    ),
    "script_main": (
        "Console output",
        "Results are printed to or returned on the console.",
    ),
    "cli_command": (
        "CLI output",
        "Results are printed to the terminal for the command-line user.",
    ),
    "framework_app": (
        "Running server",
        "The application object is served by a WSGI/ASGI server.",
    ),
    "langgraph_workflow": (
        "Final state / report",
        "The compiled workflow returns its final state to the caller.",
    ),
    "streamlit_app": (
        "Rendered page",
        "Streamlit renders widgets and results in the user's browser.",
    ),
    "wsgi_app": (
        "HTTP response",
        "The WSGI/ASGI callable produces HTTP responses for a server.",
    ),
    "django_management": (
        "Command output",
        "The management command prints its result to the console.",
    ),
}
_OUTPUT_DEFAULT = ("Result", "The entry point produces its final result.")

_ROUTE_PATH_RE = re.compile(r"'([^']+)'")

_FLOW_TITLE_BY_KIND = {
    "framework_app": "Application startup",
    "langgraph_workflow": "Workflow orchestration",
    "streamlit_app": "Streamlit app",
    "wsgi_app": "WSGI/ASGI entry",
    "django_management": "Django management command",
    "script_main": "Script entry point",
}


@dataclass(frozen=True, slots=True)
class ArchNode:
    """One component in an application-architecture flow diagram."""

    node_id: str
    label: str
    kind: str  # start | stage | external | storage | output
    detail: str
    file_path: str = ""
    line_number: int = 0
    module: str = ""
    confidence: str = "traced"  # confirmed | traced | inferred
    signature: str = ""
    # Human-readable step presentation (populated for Project Parts flows).
    step_no: int = 0
    title: str = ""
    explanation: str = ""
    branch: bool = False  # decision point with multiple outgoing paths
    fallback: bool = False  # error/fallback path evidenced by code
    caution: str = ""  # e.g. "placeholder_or_stub" when file has stub signals
    docstring: str = ""  # source docstring when one exists (real evidence)


@dataclass(frozen=True, slots=True)
class ArchEdge:
    """A directed, optionally labeled edge between two ArchNodes."""

    src: str
    dst: str
    label: str = ""


@dataclass(frozen=True, slots=True)
class ArchFlow:
    """One connected workflow: nodes plus edges in execution order."""

    flow_id: str
    title: str
    entry_kind: str
    nodes: tuple[ArchNode, ...]
    edges: tuple[ArchEdge, ...]
    entry: EntryPoint | None = None
    example: str = ""  # illustrative example, clearly labeled as such
    technical_nodes: tuple[ArchNode, ...] = ()
    technical_edges: tuple[ArchEdge, ...] = ()
    trace_truncated: bool = False


@dataclass(frozen=True, slots=True)
class ApplicationArchitecture:
    """All extracted application flows plus honest coverage notes."""

    flows: tuple[ArchFlow, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)




def build_application_architecture(
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
    *,
    file_graph: nx.DiGraph | None = None,
    call_graph: nx.DiGraph | None,
    call_sites: tuple[FunctionCallSite, ...] | list[FunctionCallSite],
    entry_report: EntryPointReport | None = None,
    max_flows: int = _MAX_FLOWS,
    unreachable_entry_keys: Collection[str] = (),
) -> ApplicationArchitecture:
    """Extract application-journey flows from verified analysis artifacts."""
    report = entry_report or detect_entry_points(repo_result)
    if call_graph is None or call_graph.number_of_nodes() == 0:
        return ApplicationArchitecture(
            notes=("No function call graph could be built for this repository.",)
        )

    file_paths = [str(n) for n in (file_graph.nodes() if file_graph is not None else ())]
    if not file_paths:
        file_paths = [p.file_path for p in analysis.files]
    key_fn = choose_module_key_fn(file_paths)
    fn_index = _function_index(analysis)

    import_roots = build_import_roots(analysis)
    internal_roots = collect_internal_roots(analysis)
    sites_by_caller: dict[str, list[FunctionCallSite]] = {}
    for site in call_sites:
        sites_by_caller.setdefault(site.caller_id, []).append(site)

    unreachable = set(unreachable_entry_keys)
    builder = CallGraphBuilder()
    flows: list[ArchFlow] = []
    notes: list[str] = []
    candidates = _select_entries(report.entries, max_flows=max_flows * 2)
    for index, entry in enumerate(candidates):
        if len(flows) >= max_flows:
            break
        if _entry_key(entry) in unreachable:
            continue
        flow = build_entry_flow(
            entry,
            index=index,
            call_graph=call_graph,
            builder=builder,
            key_fn=key_fn,
            sites_by_caller=sites_by_caller,
            import_roots=import_roots,
            internal_roots=internal_roots,
            fn_index=fn_index,
        )
        if flow is not None and len(flow.nodes) >= 2:
            flows.append(flow)

    total_entries = len(report.confirmed) + len(report.best_effort)
    if total_entries > len(flows):
        notes.append(
            f"Showing {len(flows)} of {total_entries} detected entry points; "
            "each flow traces the most important callees up to a bounded depth."
        )
    return ApplicationArchitecture(flows=tuple(flows), notes=tuple(notes))


def is_test_path(file_path: str) -> bool:
    """Return True for files that look like tests rather than app code."""
    parts = [p.lower() for p in PurePosixPath(file_path).parts]
    if any(p in {"test", "tests"} for p in parts[:-1]):
        return True
    name = parts[-1] if parts else ""
    return name.startswith("test_") or name.endswith("_test.py")


def _select_entries(
    entries: tuple[EntryPoint, ...], *, max_flows: int
) -> list[EntryPoint]:
    """Pick representative workflows: startup/orchestration plus routes.

    Test files are excluded — they are not application journeys. Up to two
    non-route flows (startup, workflows, CLIs) are kept so API-heavy repos
    still show real request journeys.
    """
    # script_candidate entries are unverified filename guesses — too weak to
    # anchor an entire workflow diagram.
    candidates = [
        e
        for e in entries
        if not is_test_path(e.file_path)
        and e.kind != "script_candidate"
        and not is_dev_entry_point(e)
    ]
    routes = [e for e in candidates if e.kind == "route_handler"]
    non_routes = [e for e in candidates if e.kind != "route_handler"]
    # One representative per non-route kind keeps independent workflows
    # (startup, orchestration, CLI, Streamlit UI) visible without letting
    # one kind crowd out the others.
    seen_kinds: set[str] = set()
    selected: list[EntryPoint] = []
    for entry in non_routes:
        if entry.kind in seen_kinds or len(selected) >= max_flows - 1:
            continue
        seen_kinds.add(entry.kind)
        selected.append(entry)
    remaining = max_flows - len(selected)
    return (selected + routes[:remaining])[:max_flows]


def build_entry_flow(
    entry: EntryPoint,
    *,
    index: int,
    call_graph: nx.DiGraph,
    builder: CallGraphBuilder,
    key_fn: Callable[[str], str],
    sites_by_caller: dict[str, list[FunctionCallSite]],
    import_roots: dict[str, str],
    internal_roots: set[str],
    fn_index: Mapping[tuple[str, str], FunctionInfo] | None = None,
    max_stages: int = _MAX_STAGES,
    max_depth: int = _MAX_DEPTH,
    max_paths: int = _MAX_PATHS,
    placeholder_files: Collection[str] | None = None,
    entry_node_ids: tuple[str, ...] | None = None,
    trigger_label: str | None = None,
    flow_title: str | None = None,
    source_index: SourceIndex | None = None,
    complete_reachable: bool = False,
) -> ArchFlow | None:
    """Trace one entry point into a node/edge flow.

    Nodes carry both technical detail (``label``/``detail``/``signature``)
    and human-readable step presentation (``step_no``/``title``/
    ``explanation``/``branch``/``fallback``/``docstring``) for the Project
    Parts page.

    ``entry_node_ids`` overrides entry-point resolution (used for
    region-seeded flows such as Streamlit page sections); ``trigger_label``
    and ``flow_title`` override the start-node/flow presentation.
    """
    entry_nodes = (
        tuple(entry_node_ids)
        if entry_node_ids is not None
        else resolve_entry_point_nodes(entry, call_graph)
    )
    if not entry_nodes:
        return None

    # Entry nodes always belong to the flow — a leaf function whose only
    # calls are external/storage/unresolved produces no callee path but is
    # still a real step (its external edges attach below).
    ordered_ids: list[str] = [n for n in entry_nodes if n in call_graph]
    seen: set[str] = set(ordered_ids)
    internal_edges: list[tuple[str, str]] = []
    edge_seen: set[tuple[str, str]] = set()
    truncated = False

    # Distribute the path budget across resolved nodes so multi-node
    # workflows (e.g. LangGraph agents) don't let the first node consume
    # every path.
    paths_per_node = max(2, min(max_paths, max_paths // max(1, len(entry_nodes))))
    for node_id in entry_nodes:
        flow = builder.trace_execution_flow(
            call_graph,
            node_id,
            direction="callees",
            max_depth=max_depth,
            max_paths=paths_per_node,
        )
        for raw_path in flow.callee_paths:
            clean_path = [p.removesuffix(_CYCLE_SUFFIX) for p in raw_path]
            clean_path = [p for p in clean_path if p in call_graph]
            for prev, curr in zip(clean_path, clean_path[1:]):
                if (prev, curr) not in edge_seen:
                    edge_seen.add((prev, curr))
                    internal_edges.append((prev, curr))
            for nid in clean_path:
                if nid not in seen:
                    seen.add(nid)
                    ordered_ids.append(nid)
                    if len(ordered_ids) > max_stages + 2:
                        truncated = True
                        break
            if truncated:
                break
        if truncated:
            break

    if complete_reachable:
        queue = [(node_id, 0) for node_id in entry_nodes if node_id in call_graph]
        queued = {node_id for node_id, _ in queue}
        queue_index = 0
        while queue_index < len(queue) and len(ordered_ids) < max_stages:
            node_id, depth = queue[queue_index]
            queue_index += 1
            if depth >= max_depth:
                continue
            successors = sorted(
                call_graph.successors(node_id),
                key=lambda child: (
                    min(call_graph[node_id][child].get("call_lines") or [1 << 30]),
                    str(call_graph.nodes[child].get("qualified_name", "")),
                ),
            )
            for successor in successors:
                if len(ordered_ids) >= max_stages:
                    break
                pair = (node_id, successor)
                if pair not in edge_seen:
                    edge_seen.add(pair)
                    internal_edges.append(pair)
                if successor not in seen:
                    seen.add(successor)
                    ordered_ids.append(successor)
                if successor not in queued:
                    queued.add(successor)
                    queue.append((successor, depth + 1))

    if not ordered_ids:
        return None

    stage_ids = ordered_ids[:max_stages]
    stage_id_set = set(stage_ids)
    placeholder_set = set(placeholder_files or ())
    nodes: list[ArchNode] = []
    edges: list[ArchEdge] = []

    start_confidence = "confirmed" if entry.confidence == "confirmed" else "inferred"
    start_label = trigger_label or _start_label(entry)
    nodes.append(
        ArchNode(
            node_id="start",
            label=start_label,
            kind="start",
            detail=(
                f"{entry.detail} — {entry.file_path}:{entry.line_number}. "
                "This is where execution begins for this workflow."
            ),
            file_path=entry.file_path,
            line_number=entry.line_number,
            confidence=start_confidence,
            caution=(
                "placeholder_or_stub"
                if entry.file_path in set(placeholder_files or ())
                else ""
            ),
        )
    )

    module_of: dict[str, str] = {}
    qname_of: dict[str, str] = {}
    for nid in stage_ids:
        data = call_graph.nodes[nid]
        file_path = str(data.get("file_path", ""))
        module = key_fn(file_path)
        module_of[nid] = module
        qualified = str(data.get("qualified_name", ""))
        qname_of[nid] = qualified
        if qualified == _MODULE_PSEUDO:
            label = f"{PurePosixPath(file_path).name} (top-level)"
        else:
            label = qualified or str(data.get("name", nid))
        parameters = data.get("parameters") or ()
        params = ", ".join(str(p) for p in parameters)
        func_name = str(data.get("name", nid))
        signature = f"{func_name}({params})"
        fn = (fn_index or {}).get((file_path, qualified))
        if fn is not None:
            signature = fn.signature
        nodes.append(
            ArchNode(
                node_id=nid,
                label=label,
                kind="stage",
                detail=(
                    f"{file_path}:{int(data.get('start_line', 1))} — "
                    "a function reached by tracing calls from the entry point."
                ),
                file_path=file_path,
                line_number=int(data.get("start_line", 1)),
                module=module,
                confidence="traced",
                signature=signature,
                caution=(
                    "placeholder_or_stub" if file_path in placeholder_set else ""
                ),
            )
        )

    # Entry trigger -> the resolved entry function(s) that begin each path.
    first_ids = [
        nid
        for nid in entry_nodes
        if nid.removesuffix(_CYCLE_SUFFIX) in stage_id_set
    ]
    for nid in dict.fromkeys(first_ids):
        edges.append(ArchEdge(src="start", dst=nid.removesuffix(_CYCLE_SUFFIX), label="invokes"))

    for prev, curr in internal_edges:
        if prev in stage_id_set and curr in stage_id_set:
            edges.append(ArchEdge(src=prev, dst=curr))

    # External API / storage interactions from unresolved call sites.
    ext_nodes: dict[tuple[str, str], str] = {}
    edge_priority: dict[tuple[str, str], int] = {}
    bindings_cache: dict[str, dict[str, str]] = {}

    def _instance_roots(file_path: str) -> dict[str, str]:
        if file_path not in bindings_cache:
            bindings_cache[file_path] = (
                source_index.instance_bindings(file_path, import_roots)
                if source_index is not None
                else {}
            )
        return bindings_cache[file_path]

    for nid in stage_ids:
        for site in sites_by_caller.get(nid, []):
            if site.callee_id is not None:
                continue
            category, module_name = classify_unresolved_call(
                site,
                import_roots=import_roots,
                internal_roots=internal_roots,
                instance_roots=_instance_roots(site.caller_file),
            )
            if category is None:
                continue
            key = (category, module_name or site.callee_name)
            ext_id = ext_nodes.get(key)
            if ext_id is None:
                ext_id = f"{category}:{len(ext_nodes)}"
                ext_nodes[key] = ext_id
                verb = "Storage" if category == "storage" else "External service"
                nodes.append(
                    ArchNode(
                        node_id=ext_id,
                        label=(
                            f"{module_name}" if module_name else site.callee_name
                        ),
                        kind=category,
                        detail=(
                            f"{verb} interaction detected at "
                            f"{site.caller_file}:{site.line_number} "
                            f"(`{site.callee_expression}()`). Static call-site "
                            "evidence; runtime usage is best-effort."
                        ),
                        file_path=site.caller_file,
                        line_number=site.line_number,
                        module=module_of.get(nid, ""),
                        confidence="traced",
                    )
                )
            pair = (nid, ext_id)
            prev_line = edge_priority.get(pair)
            if prev_line is None or site.line_number < prev_line:
                edge_priority[pair] = site.line_number
            edges.append(
                ArchEdge(src=nid, dst=ext_id, label=f"calls {site.callee_name}()")
            )

    # Internal edges: order siblings by the line of the call that creates
    # them — the closest static approximation of source execution order.
    for prev, curr in internal_edges:
        if prev in stage_id_set and curr in stage_id_set:
            pair = (prev, curr)
            if call_graph.has_edge(prev, curr):
                lines = call_graph[prev][curr].get("call_lines") or ()
                if lines:
                    edge_priority[pair] = min(int(x) for x in lines)

    # Output node fed by sink stages (stages that call nothing further inside
    # this flow). Falls back to the last stage for fully cyclic traces.
    src_ids = {e.src for e in edges if e.src != "start"}
    sinks = [nid for nid in stage_ids if nid not in src_ids]
    if not sinks:
        sinks = stage_ids[-1:]
    out_label, out_detail = _OUTPUT_BY_KIND.get(entry.kind, _OUTPUT_DEFAULT)
    nodes.append(
        ArchNode(
            node_id="output",
            label=out_label,
            kind="output",
            detail=out_detail,
            confidence="inferred",
        )
    )
    for nid in sinks[:3]:
        edges.append(ArchEdge(src=nid, dst="output", label="returns"))

    # Genuine branch labels: only when a stage's divergent successors are
    # backed by real if/elif/else/try regions in the caller's own source.
    if source_index is not None:
        kind_by_tmp = {n.node_id: n.kind for n in nodes}
        stage_targets: dict[str, list[str]] = {}
        for edge in edges:
            if (
                edge.src in stage_id_set
                and edge.dst in kind_by_tmp
                and kind_by_tmp[edge.dst] == "stage"
                and edge.dst != edge.src
            ):
                stage_targets.setdefault(edge.src, []).append(edge.dst)
        for src, targets in stage_targets.items():
            if len(set(targets)) < 2:
                continue
            src_data = call_graph.nodes.get(src, {})
            src_file = str(src_data.get("file_path", ""))
            src_qname = qname_of.get(src, "")
            if not src_file or not src_qname:
                continue
            target_lines: dict[str, list[int]] = {}
            for dst in dict.fromkeys(targets):
                base = dst.removesuffix(_CYCLE_SUFFIX)
                pair = (src, base)
                lines: list[int] = []
                if call_graph.has_edge(src, base):
                    lines = [
                        int(x)
                        for x in (call_graph[src][base].get("call_lines") or ())
                    ]
                elif call_graph.has_edge(src, dst):
                    lines = [
                        int(x)
                        for x in (call_graph[src][dst].get("call_lines") or ())
                    ]
                if lines:
                    target_lines[dst] = lines
            if len(target_lines) < 2:
                continue
            labels = source_index.conditional_labels(
                src_file, src_qname, target_lines
            )
            if not labels:
                continue
            relabeled: list[ArchEdge] = []
            for edge in edges:
                label = labels.get(edge.dst)
                if edge.src == src and label and not edge.label:
                    edge = ArchEdge(
                        src=edge.src,
                        dst=edge.dst,
                        label=f"branch via {label}",
                    )
                relabeled.append(edge)
            edges = relabeled

    # Multiple call sites to the same node collapse into one edge.
    seen_pairs: set[tuple[str, str]] = set()
    deduped: list[ArchEdge] = []
    for edge in edges:
        if (edge.src, edge.dst) in seen_pairs:
            continue
        seen_pairs.add((edge.src, edge.dst))
        deduped.append(edge)
    edges = deduped

    flow_id = f"flow_{index}_{re.sub(r'[^A-Za-z0-9]+', '_', entry.kind)}"
    if flow_title:
        flow_id = f"{flow_id}_{re.sub(r'[^A-Za-z0-9]+', '_', flow_title)[:40]}"
    edge_tuple = tuple(edges)

    def _docstring_of(node: ArchNode) -> str:
        if source_index is None or node.kind != "stage":
            return ""
        qname = qname_of.get(node.node_id, "")
        if not qname:
            return ""
        return source_index.docstring(node.file_path, qname)

    enriched = _enrich_nodes(
        tuple(nodes),
        edge_tuple,
        entry=entry,
        edge_priority=edge_priority,
        docstring_of=_docstring_of,
    )
    return ArchFlow(
        flow_id=flow_id,
        title=flow_title or _flow_title(entry),
        entry_kind=entry.kind,
        nodes=enriched,
        edges=edge_tuple,
        entry=entry,
        example="",
        trace_truncated=truncated,
    )


def _start_label(entry: EntryPoint) -> str:
    """Human-readable label for the workflow's trigger node."""
    if entry.kind == "route_handler":
        match = _ROUTE_PATH_RE.search(entry.detail)
        path = match.group(1) if match else ""
        return f"HTTP request → {path}" if path else f"Route: {entry.name}"
    if entry.kind == "cli_command":
        match = _ROUTE_PATH_RE.search(entry.detail)
        cmd = match.group(1) if match else entry.name
        return f"CLI command '{cmd}'"
    if entry.kind in {"script_main", "script_candidate"}:
        return f"Run {PurePosixPath(entry.file_path).name}"
    return _FLOW_TITLE_BY_KIND.get(entry.kind, entry.name)


def _flow_title(entry: EntryPoint) -> str:
    """Short title describing the workflow."""
    if entry.kind == "route_handler":
        match = _ROUTE_PATH_RE.search(entry.detail)
        path = match.group(1) if match else entry.name
        return f"Route {path}"
    if entry.kind == "cli_command":
        match = _ROUTE_PATH_RE.search(entry.detail)
        cmd = match.group(1) if match else entry.name
        return f"CLI command '{cmd}'"
    if entry.kind in {"script_main", "script_candidate"}:
        return f"Script: {PurePosixPath(entry.file_path).name}"
    return _FLOW_TITLE_BY_KIND.get(entry.kind, entry.detail[:60] or entry.name)


def build_import_roots(analysis: RepositoryAnalysisResult) -> dict[str, str]:
    """Map local imported names to their dotted module paths."""
    roots: dict[str, str] = {}
    for parsed in analysis.files:
        for imp in parsed.imports:
            if imp.is_from_import and imp.name and imp.name != "*":
                roots[imp.alias or imp.name] = imp.module
            else:
                roots[imp.alias or imp.module.split(".")[-1]] = imp.module
    return roots


def collect_internal_roots(analysis: RepositoryAnalysisResult) -> set[str]:
    """Every directory segment and file stem, to exclude internal imports."""
    internal: set[str] = {"__init__"}
    for parsed in analysis.files:
        parts = PurePosixPath(parsed.file_path).parts
        internal.update(parts[:-1])
        internal.add(PurePosixPath(parsed.file_path).stem)
    return internal


def _module_matches(module: str, prefixes: tuple[str, ...]) -> bool:
    """Return True when module equals or lives under a known prefix."""
    return any(module == p or module.startswith(p + ".") for p in prefixes)


def classify_unresolved_call(
    site: FunctionCallSite,
    *,
    import_roots: dict[str, str],
    internal_roots: set[str],
    instance_roots: Mapping[str, str] | None = None,
) -> tuple[str | None, str]:
    """Classify an unresolved call site as storage/external/internal/none.

    Returns ``(category, module_name)`` where category is ``"storage"``,
    ``"external"``, or ``None`` for calls that are internal, stdlib, or
    ordinary library usage.

    ``instance_roots`` maps local variable names to the module that
    constructed them (``client = Groq(...)`` -> ``client: "groq"``), so
    calls on instances resolve to the real service module.
    """
    expression = site.callee_expression.strip()
    if not expression:
        return None, ""
    # A capitalized terminal name is a class/constructor call
    # (``Groq()``, ``AsyncClient()``, ``Auth.Token()``) — instantiation is
    # not proof an external API was invoked.
    if site.callee_name[:1].isupper():
        return None, ""
    root = expression.split(".", 1)[0]
    if root in ("self", "cls", "super"):
        return None, ""

    module = import_roots.get(root, "")
    if not module and instance_roots:
        module = instance_roots.get(root, "")
    if not module:
        # Bare builtin call such as open(...).
        if site.callee_name in _STORAGE_CALL_NAMES and "." not in expression:
            return "storage", "local file I/O"
        return None, ""

    mod_root = module.split(".", 1)[0]
    if mod_root in internal_roots or mod_root == "__init__":
        return None, ""
    if _module_matches(module, _STORAGE_PREFIXES):
        return "storage", module
    if mod_root in sys.stdlib_module_names:
        return None, ""
    if _module_matches(module, _EXTERNAL_PREFIXES):
        return "external", module
    return None, ""


# ---------------------------------------------------------------------------
# Project Parts pipeline: complete inventory -> understandable flows -> coverage
# ---------------------------------------------------------------------------


def _entry_key(entry: EntryPoint) -> str:
    """Stable ``file:line`` identifier for an entry point."""
    return f"{entry.file_path}:{entry.line_number}"


def _function_index(
    analysis: RepositoryAnalysisResult,
) -> dict[tuple[str, str], FunctionInfo]:
    """Map ``(file_path, qualified_name)`` to parsed function metadata."""
    index: dict[tuple[str, str], FunctionInfo] = {}
    for parsed in analysis.files:
        for fn in parsed.functions:
            qname = f"{fn.class_name}.{fn.name}" if fn.class_name else fn.name
            index[(parsed.file_path, qname)] = fn
        for cls in parsed.classes:
            for method in cls.methods:
                index[(parsed.file_path, f"{cls.name}.{method.name}")] = method
    return index








def _execution_order(
    nodes: tuple[ArchNode, ...] | list[ArchNode],
    edges: tuple[ArchEdge, ...] | list[ArchEdge],
    priority: Mapping[tuple[str, str], int] | None = None,
) -> list[str]:
    """DFS preorder of node ids from ``start`` following flow edges.

    Depth-first order approximates execution order for the call-trace
    flows (chains stay sequential; branches are explored before
    siblings), which reads more naturally than breadth-first layering.
    Sibling edges are ordered by ``priority`` — the source line of the
    call that created each edge — so displayed order follows the
    repository's own source order rather than graph insertion order.
    """
    adjacency: dict[str, list[tuple[int, str]]] = {}
    edge_index: dict[tuple[str, str], int] = {}
    for i, edge in enumerate(edges):
        edge_index[(edge.src, edge.dst)] = i
    valid = {n.node_id for n in nodes}
    for edge in edges:
        if edge.src in valid and edge.dst in valid:
            rank = (
                priority.get((edge.src, edge.dst), 1 << 30)
                if priority
                else 0
            )
            adjacency.setdefault(edge.src, []).append(
                (rank, edge_index[(edge.src, edge.dst)], edge.dst)
            )
    for siblings in adjacency.values():
        siblings.sort()
    order: list[str] = []
    seen: set[str] = set()
    roots = ["start"] if "start" in valid else [nodes[0].node_id]

    def _visit(nid: str) -> None:
        if nid in seen:
            return
        seen.add(nid)
        order.append(nid)
        for _rank, _idx, nxt in adjacency.get(nid, []):
            _visit(nxt)

    for root in roots:
        _visit(root)
    for node in nodes:
        if node.node_id not in seen:
            order.append(node.node_id)
    # Output endpoints always read last, regardless of DFS discovery order.
    kind_by_id = {n.node_id: n.kind for n in nodes}
    order.sort(key=lambda nid: 1 if kind_by_id.get(nid) == "output" else 0)
    return order


def _enrich_nodes(
    nodes: tuple[ArchNode, ...],
    edges: tuple[ArchEdge, ...],
    *,
    entry: EntryPoint | None,
    edge_priority: Mapping[tuple[str, str], int] | None = None,
    docstring_of: Callable[[ArchNode], str] | None = None,
) -> tuple[ArchNode, ...]:
    """Add step numbers, plain-English titles, and explanations."""
    kind_by_id = {n.node_id: n.kind for n in nodes}
    node_by_id = {n.node_id: n for n in nodes}
    out_stage_count: dict[str, int] = {}
    out_targets: dict[str, list[str]] = {}
    for edge in edges:
        if edge.dst not in kind_by_id:
            continue
        targets = out_targets.setdefault(edge.src, [])
        if edge.dst not in targets:
            targets.append(edge.dst)
        if kind_by_id[edge.dst] == "stage":
            out_stage_count[edge.src] = out_stage_count.get(edge.src, 0) + 1

    order = _execution_order(nodes, edges, edge_priority)
    step_map = {nid: i + 1 for i, nid in enumerate(order)}

    enriched: list[ArchNode] = []
    for node in nodes:
        docstring = docstring_of(node) if docstring_of else ""
        if node.title:
            # Already enriched (e.g. topology nodes) — only add step_no.
            enriched.append(
                ArchNode(
                    **{
                        **_node_fields(node),
                        "step_no": step_map.get(node.node_id, 0),
                        "docstring": docstring or node.docstring,
                    }
                )
            )
            continue
        title = _step_title(node)
        explanation = _step_explanation(
            node,
            node_by_id=node_by_id,
            out_targets=out_targets.get(node.node_id, []),
            kind_by_id=kind_by_id,
            entry=entry,
            docstring=docstring,
        )
        # A branch requires verifiable decision evidence: multiple stage
        # successors AND at least one outgoing edge labeled from a real
        # source condition.  Multiple static call paths alone are not a
        # branch.
        labeled_out = sum(
            1
            for edge in edges
            if edge.src == node.node_id
            and edge.label.startswith("branch via")
        )
        branch = out_stage_count.get(node.node_id, 0) > 1 and labeled_out > 0
        fallback = node.kind == "stage" and bool(
            _FALLBACK_NAME_RE.search(node.label)
        )
        enriched.append(
            ArchNode(
                **{
                    **_node_fields(node),
                    "step_no": step_map.get(node.node_id, 0),
                    "title": title,
                    "explanation": explanation,
                    "branch": branch,
                    "fallback": fallback,
                    "docstring": docstring,
                }
            )
        )
    enriched.sort(key=lambda n: (step_map.get(n.node_id, 999), n.node_id))
    return tuple(enriched)


def _node_fields(node: ArchNode) -> dict[str, object]:
    """All ArchNode fields as a dict for reconstruction."""
    return {
        "node_id": node.node_id,
        "label": node.label,
        "kind": node.kind,
        "detail": node.detail,
        "file_path": node.file_path,
        "line_number": node.line_number,
        "module": node.module,
        "confidence": node.confidence,
        "signature": node.signature,
        "step_no": node.step_no,
        "title": node.title,
        "explanation": node.explanation,
        "branch": node.branch,
        "fallback": node.fallback,
        "caution": node.caution,
        "docstring": node.docstring,
    }


def _humanize(text: str) -> str:
    """Turn an identifier into a short plain-English label."""
    if " " in text and not any(c in text for c in "._"):
        # Already a readable phrase (e.g. "local file I/O").
        return text[0].upper() + text[1:]
    words = [w for w in re.split(r"[^A-Za-z0-9]+", text) if w]
    if not words:
        return text
    phrase = " ".join(words)
    return phrase[0].upper() + phrase[1:]


def _step_title(node: ArchNode) -> str:
    """Plain-English title for a flow step."""
    if node.kind == "start":
        return node.label
    if node.kind == "output":
        return node.label
    if node.kind == "external":
        name = _humanize(node.label)
        return f"Call external service: {name}"
    if node.kind == "storage":
        name = _humanize(node.label)
        return f"Read or write stored data: {name}"
    # stage
    label = node.label
    if label.endswith(" (top-level)"):
        return f"Run top-level code in {label[: -len(' (top-level)')]}"
    if "." in label:
        cls, _, fn = label.rpartition(".")
        return f"{_humanize(fn)} ({cls})"
    return _humanize(label)


def _step_explanation(
    node: ArchNode,
    *,
    node_by_id: dict[str, ArchNode],
    out_targets: list[str],
    kind_by_id: dict[str, str],
    entry: EntryPoint | None,
    docstring: str = "",
) -> str:
    """One short sentence explaining what a step does and why."""
    if node.kind == "start":
        if entry is not None and entry.detail:
            return f"{entry.detail} — this is where execution begins."
        return node.detail or "This is where execution begins."
    if node.kind in {"external", "storage", "output"}:
        return node.detail

    parts: list[str] = []
    doc_line = docstring_first_sentence(docstring)
    if doc_line:
        parts.append(doc_line)
    if node.signature:
        parts.append(f"Signature: {node.signature}.")
    params = [
        t for t in out_targets
        if kind_by_id.get(t) in {"external", "storage"}
    ]
    if params:
        names = ", ".join(
            _humanize(node_by_id[t].label) for t in params[:3]
        )
        parts.append(f"Calls out to {names}.")
    internal_next = [
        t for t in out_targets if kind_by_id.get(t) == "stage"
    ]
    if len(internal_next) > 1:
        parts.append(
            "Multiple processing paths leave this step; which one runs "
            "depends on runtime conditions."
        )
    elif internal_next:
        parts.append("Passes control to the next processing step.")
    if not parts:
        parts.append("Internal processing step reached from the entry point.")
    if node.fallback or _FALLBACK_NAME_RE.search(node.label):
        parts.append("Fallback or error-handling path detected by name.")
    return " ".join(parts)


def _illustrative_example(
    nodes: tuple[ArchNode, ...],
    edges: tuple[ArchEdge, ...],
    entry: EntryPoint | None,
) -> str:
    """Build a clearly-labeled illustrative example from real step titles."""
    by_id = {n.node_id: n for n in nodes}
    start = by_id.get("start")
    trigger = start.title or start.label if start else "the application"
    stages = [
        n.title or n.label
        for n in nodes
        if n.kind == "stage" and n.step_no > 0
    ][:3]
    externals = [
        _humanize(n.label) for n in nodes if n.kind == "external"
    ][:2]
    storages = [
        _humanize(n.label) for n in nodes if n.kind == "storage"
    ][:2]
    output = next(
        (n for n in nodes if n.kind == "output"), None
    )
    out_label = (output.title or output.label) if output else "a result"

    sentences = [f"A caller triggers: {trigger}."]
    if stages:
        shown = "; ".join(s for s in stages if s)
        sentences.append(f"Processing steps include: {shown}.")
    calls = externals + storages
    if calls:
        sentences.append(f"External/data interactions: {', '.join(calls)}.")
    sentences.append(f"The flow ends by producing {out_label}.")
    _ = edges  # structure already reflected via node kinds
    return " ".join(sentences)
