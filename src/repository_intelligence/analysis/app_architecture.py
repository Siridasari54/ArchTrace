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
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import networkx as nx

from repository_intelligence.analysis.call_graph import CallGraphBuilder
from repository_intelligence.analysis.entry_points import (
    EntryPoint,
    EntryPointReport,
    detect_entry_points,
)
from repository_intelligence.analysis.walkthrough import resolve_entry_point_nodes
from repository_intelligence.core.models import (
    FunctionCallSite,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)
from repository_intelligence.insights.architecture import choose_module_key_fn

_MAX_FLOWS = 5
_MAX_STAGES = 12
_MAX_PATHS = 6
_MAX_DEPTH = 4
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


def is_dev_script_path(file_path: str) -> bool:
    """Return True for maintenance/dev scripts that are not app workflows."""
    name = PurePosixPath(file_path).name.lower()
    return name.startswith(_DEV_SCRIPT_PREFIXES)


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

    import_roots = build_import_roots(analysis)
    internal_roots = collect_internal_roots(analysis)
    sites_by_caller: dict[str, list[FunctionCallSite]] = {}
    for site in call_sites:
        sites_by_caller.setdefault(site.caller_id, []).append(site)

    builder = CallGraphBuilder()
    flows: list[ArchFlow] = []
    notes: list[str] = []
    candidates = _select_entries(report.entries, max_flows=max_flows * 2)
    for index, entry in enumerate(candidates):
        if len(flows) >= max_flows:
            break
        flow = _build_flow(
            entry,
            index=index,
            call_graph=call_graph,
            builder=builder,
            key_fn=key_fn,
            sites_by_caller=sites_by_caller,
            import_roots=import_roots,
            internal_roots=internal_roots,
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
    name = parts[-1] if parts else ""
    return (
        "test" in parts[:-1]
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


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
        and not (
            e.kind in {"script_main", "cli_command"}
            and is_dev_script_path(e.file_path)
        )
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


def _build_flow(
    entry: EntryPoint,
    *,
    index: int,
    call_graph: nx.DiGraph,
    builder: CallGraphBuilder,
    key_fn: Callable[[str], str],
    sites_by_caller: dict[str, list[FunctionCallSite]],
    import_roots: dict[str, str],
    internal_roots: set[str],
) -> ArchFlow | None:
    """Trace one entry point into a node/edge flow."""
    entry_nodes = resolve_entry_point_nodes(entry, call_graph)
    if not entry_nodes:
        return None

    ordered_ids: list[str] = []
    seen: set[str] = set()
    internal_edges: list[tuple[str, str]] = []
    edge_seen: set[tuple[str, str]] = set()
    truncated = False

    # Distribute the path budget across resolved nodes so multi-node
    # workflows (e.g. LangGraph agents) don't let the first node consume
    # every path.
    paths_per_node = max(2, min(_MAX_PATHS, _MAX_PATHS // max(1, len(entry_nodes))))
    for node_id in entry_nodes:
        flow = builder.trace_execution_flow(
            call_graph,
            node_id,
            direction="callees",
            max_depth=_MAX_DEPTH,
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
                    if len(ordered_ids) > _MAX_STAGES + 2:
                        truncated = True
                        break
            if truncated:
                break
        if truncated:
            break

    if not ordered_ids:
        return None

    stage_ids = ordered_ids[:_MAX_STAGES]
    stage_id_set = set(stage_ids)
    nodes: list[ArchNode] = []
    edges: list[ArchEdge] = []

    start_confidence = "confirmed" if entry.confidence == "confirmed" else "inferred"
    nodes.append(
        ArchNode(
            node_id="start",
            label=_start_label(entry),
            kind="start",
            detail=(
                f"{entry.detail} — {entry.file_path}:{entry.line_number}. "
                "This is where execution begins for this workflow."
            ),
            file_path=entry.file_path,
            line_number=entry.line_number,
            confidence=start_confidence,
        )
    )

    module_of: dict[str, str] = {}
    for nid in stage_ids:
        data = call_graph.nodes[nid]
        file_path = str(data.get("file_path", ""))
        module = key_fn(file_path)
        module_of[nid] = module
        qualified = str(data.get("qualified_name", ""))
        if qualified == _MODULE_PSEUDO:
            label = f"{PurePosixPath(file_path).name} (top-level)"
        else:
            label = qualified or str(data.get("name", nid))
        parameters = data.get("parameters") or ()
        params = ", ".join(str(p) for p in parameters)
        func_name = str(data.get("name", nid))
        signature = f"{func_name}({params})"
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
    for nid in stage_ids:
        for site in sites_by_caller.get(nid, []):
            if site.callee_id is not None:
                continue
            category, module_name = classify_unresolved_call(
                site, import_roots=import_roots, internal_roots=internal_roots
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
            edges.append(
                ArchEdge(src=nid, dst=ext_id, label=f"calls {site.callee_name}()")
            )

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

    flow_id = f"flow_{index}_{re.sub(r'[^A-Za-z0-9]+', '_', entry.kind)}"
    return ArchFlow(
        flow_id=flow_id,
        title=_flow_title(entry),
        entry_kind=entry.kind,
        nodes=tuple(nodes),
        edges=tuple(edges),
        entry=entry,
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
) -> tuple[str | None, str]:
    """Classify an unresolved call site as storage/external/internal/none.

    Returns ``(category, module_name)`` where category is ``"storage"``,
    ``"external"``, or ``None`` for calls that are internal, stdlib, or
    ordinary library usage.
    """
    expression = site.callee_expression.strip()
    if not expression:
        return None, ""
    root = expression.split(".", 1)[0]
    if root in ("self", "cls", "super"):
        return None, ""

    module = import_roots.get(root, "")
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
