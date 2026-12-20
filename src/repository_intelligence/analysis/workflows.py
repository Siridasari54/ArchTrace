"""Application-workflow discovery for the Execution Flow page.

Builds human-readable workflow views on top of the verified artifacts
produced by ``app_architecture`` (call-trace flows) and ``entry_points``
(LangGraph declared topology). Everything shown is backed by static
evidence; descriptions are deterministic templates over that evidence —
never invented behavior.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import networkx as nx

from repository_intelligence.analysis.app_architecture import (
    ArchFlow,
    ArchNode,
    ApplicationArchitecture,
    build_application_architecture,
    is_dev_script_path,
    is_test_path,
)
from repository_intelligence.analysis.entry_points import (
    EntryPoint,
    EntryPointReport,
)
from repository_intelligence.core.models import (
    FunctionCallSite,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)

_MAX_WORKFLOWS = 8
_MAX_TOPOLOGY_NODES = 15
_MAX_TOPOLOGY_EDGES = 20

_NORMAL_EDGE_RE = re.compile(r"^(.+?)\s*->\s*(.+)$")
_COND_EDGE_RE = re.compile(r"^(.+?)\s*=>\s*(.+?)\s+via\s+(.+)$")


@dataclass(frozen=True, slots=True)
class LangGraphEdge:
    """One declared edge in a LangGraph workflow topology."""

    src: str
    dst: str
    router: str = ""  # router function name for conditional edges

    @property
    def conditional(self) -> bool:
        return bool(self.router)


@dataclass(frozen=True, slots=True)
class LangGraphTopology:
    """Declared node/edge structure of a LangGraph StateGraph."""

    entry_label: str
    nodes: tuple[str, ...]
    edges: tuple[LangGraphEdge, ...]
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class AppWorkflow:
    """One user-meaningful application workflow for the page."""

    workflow_id: str
    title: str
    kind_label: str
    entry_kind: str
    trigger_label: str
    purpose: str
    description: str
    file_path: str
    line_number: int
    confidence: str
    arch_flow: ArchFlow | None = None
    topology: LangGraphTopology | None = None
    external_labels: tuple[str, ...] = field(default_factory=tuple)
    storage_labels: tuple[str, ...] = field(default_factory=tuple)


_KIND_LABEL = {
    "route_handler": "API route",
    "langgraph_workflow": "AI workflow",
    "streamlit_app": "Interactive UI",
    "framework_app": "Application startup",
    "wsgi_app": "Web app",
    "asgi_app": "Web app",
    "cli_command": "CLI command",
    "django_management": "CLI command",
    "script_main": "Script",
    "script_candidate": "Script (unverified)",
}

_PURPOSE_BY_KIND = {
    "route_handler": "Handles an incoming HTTP request and returns a response.",
    "langgraph_workflow": (
        "Orchestrates a multi-step LangGraph workflow of processing nodes "
        "defined in the repository."
    ),
    "streamlit_app": (
        "Renders an interactive Streamlit page that runs top-to-bottom when "
        "the script is launched."
    ),
    "framework_app": (
        "Application object created at startup; the web framework registers "
        "routes and middleware on it."
    ),
    "wsgi_app": "WSGI/ASGI callable served by a production web server.",
    "cli_command": "Command-line interface command invoked by a user.",
    "django_management": "Django management command run from the terminal.",
    "script_main": "Standalone script executed directly with Python.",
}


def parse_langgraph_topology(entry: EntryPoint) -> LangGraphTopology | None:
    """Parse an entry point's ``flow_edges`` into a declared topology."""
    if entry.kind != "langgraph_workflow" or not entry.flow_edges:
        return None
    edges: list[LangGraphEdge] = []
    node_set: set[str] = set()
    for raw in entry.flow_edges[:_MAX_TOPOLOGY_EDGES]:
        cond = _COND_EDGE_RE.match(raw.strip())
        if cond:
            src, dst, router = cond.groups()
            src, dst, router = src.strip(), dst.strip(), router.strip()
            edges.append(LangGraphEdge(src=src, dst=dst, router=router))
            node_set.update((src, dst, router))
            continue
        normal = _NORMAL_EDGE_RE.match(raw.strip())
        if normal:
            src, dst = (p.strip() for p in normal.groups())
            edges.append(LangGraphEdge(src=src, dst=dst))
            node_set.update((src, dst))
    if not edges:
        return None
    ordered = _order_nodes(entry.graph_entry, node_set, edges)
    return LangGraphTopology(
        entry_label=entry.graph_entry or (ordered[0] if ordered else ""),
        nodes=tuple(ordered[:_MAX_TOPOLOGY_NODES]),
        edges=tuple(edges),
        truncated=len(entry.flow_edges) > _MAX_TOPOLOGY_EDGES
        or len(ordered) > _MAX_TOPOLOGY_NODES,
    )


def _order_nodes(
    entry_label: str,
    node_set: set[str],
    edges: list[LangGraphEdge],
) -> list[str]:
    """Order topology nodes: entry first, then breadth-first by edges."""
    adjacency: dict[str, list[str]] = {}
    for edge in edges:
        adjacency.setdefault(edge.src, []).append(edge.dst)
    ordered: list[str] = []
    seen: set[str] = set()

    def visit(label: str) -> None:
        if label and label != "?" and label not in seen:
            seen.add(label)
            ordered.append(label)

    visit(entry_label)
    queue = [entry_label] if entry_label in adjacency else list(adjacency)[:1]
    while queue and len(ordered) < _MAX_TOPOLOGY_NODES + 5:
        current = queue.pop(0)
        for nxt in adjacency.get(current, []):
            if nxt not in seen:
                visit(nxt)
                queue.append(nxt)
    for label in sorted(node_set):
        visit(label)
    return ordered


def build_app_workflows(
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
    *,
    file_graph: nx.DiGraph | None = None,
    call_graph: nx.DiGraph | None,
    call_sites: tuple[FunctionCallSite, ...] | list[FunctionCallSite],
    entry_report: EntryPointReport | None = None,
    max_workflows: int = _MAX_WORKFLOWS,
) -> tuple[AppWorkflow, ...]:
    """Assemble the page's workflow list from verified architecture flows."""
    architecture: ApplicationArchitecture = build_application_architecture(
        repo_result,
        analysis,
        file_graph=file_graph,
        call_graph=call_graph,
        call_sites=call_sites,
        entry_report=entry_report,
        max_flows=max_workflows,
    )
    workflows: list[AppWorkflow] = []
    covered: set[tuple[str, int]] = set()
    for index, flow in enumerate(architecture.flows):
        workflow = _workflow_from_flow(flow, index=index)
        if workflow is not None:
            workflows.append(workflow)
            if flow.entry is not None:
                covered.add((flow.entry.file_path, flow.entry.line_number))

    # LangGraph workflows whose nodes make no traceable internal calls
    # still deserve a card — their declared topology is the diagram.
    if entry_report is not None:
        for entry in entry_report.entries:
            if len(workflows) >= max_workflows:
                break
            if entry.kind != "langgraph_workflow":
                continue
            if (entry.file_path, entry.line_number) in covered:
                continue
            if is_test_path(entry.file_path):
                continue
            topology = parse_langgraph_topology(entry)
            if topology is None:
                continue
            workflows.append(
                _workflow_from_entry_only(entry, topology, index=len(workflows))
            )
    return tuple(workflows[:max_workflows])


def _workflow_from_entry_only(
    entry: EntryPoint, topology: LangGraphTopology, *, index: int
) -> AppWorkflow:
    """Build a workflow card for an entry with topology but no call trace."""
    return AppWorkflow(
        workflow_id=f"wf_{index}_langgraph_workflow",
        title=_workflow_title(None, entry),
        kind_label=_KIND_LABEL["langgraph_workflow"],
        entry_kind="langgraph_workflow",
        trigger_label=f"{entry.file_path}:{entry.line_number}",
        purpose=_PURPOSE_BY_KIND["langgraph_workflow"],
        description=(
            f"{entry.detail.rstrip('.')}. Declared graph has "
            f"{len(topology.nodes)} nodes and {len(topology.edges)} edges; "
            "no internal function calls could be traced from its nodes."
        ),
        file_path=entry.file_path,
        line_number=entry.line_number,
        confidence=(
            "Confirmed" if entry.confidence == "confirmed" else "Best-effort"
        ),
        topology=topology,
    )


def _workflow_from_flow(flow: ArchFlow, *, index: int) -> AppWorkflow | None:
    """Convert one architecture flow into a page workflow view."""
    entry = flow.entry
    kind = flow.entry_kind
    kind_label = _KIND_LABEL.get(kind, kind.replace("_", " "))
    title = _workflow_title(flow, entry)
    trigger = _trigger_label(flow, entry)
    purpose = _PURPOSE_BY_KIND.get(kind, "Executes a detected entry point.")

    topology = parse_langgraph_topology(entry) if entry is not None else None
    description = _describe(flow, entry, topology)

    external = tuple(
        dict.fromkeys(n.label for n in flow.nodes if n.kind == "external")
    )
    storage = tuple(
        dict.fromkeys(n.label for n in flow.nodes if n.kind == "storage")
    )

    return AppWorkflow(
        workflow_id=f"wf_{index}_{re.sub(r'[^A-Za-z0-9]+', '_', kind)}",
        title=title,
        kind_label=kind_label,
        entry_kind=kind,
        trigger_label=trigger,
        purpose=purpose,
        description=description,
        file_path=entry.file_path if entry else "",
        line_number=entry.line_number if entry else 0,
        confidence=(
            "Confirmed" if entry and entry.confidence == "confirmed" else "Best-effort"
        ),
        arch_flow=flow,
        topology=topology,
        external_labels=external[:6],
        storage_labels=storage[:6],
    )


def _workflow_title(flow: ArchFlow | None, entry: EntryPoint | None) -> str:
    """Human-friendly workflow name."""
    fallback = flow.title if flow is not None else "Application workflow"
    if entry is not None and entry.kind == "route_handler":
        return flow.title
    if entry is not None and entry.kind == "script_main":
        return f"Script: {PurePosixPath(entry.file_path).name}"
    if entry is not None and entry.kind == "langgraph_workflow":
        file_name = PurePosixPath(entry.file_path).stem.replace("_", " ")
        return f"{file_name} workflow" if file_name else fallback
    if entry is not None and entry.kind == "streamlit_app":
        return f"{PurePosixPath(entry.file_path).stem.replace('_', ' ')} page"
    return fallback


def _trigger_label(flow: ArchFlow, entry: EntryPoint | None) -> str:
    """Where execution begins, with verified location."""
    start = next((n for n in flow.nodes if n.node_id == "start"), None)
    if start is not None and start.file_path:
        loc = f"{start.file_path}:{start.line_number}"
        return f"{start.label} — {loc}"
    if entry is not None:
        return f"{entry.file_path}:{entry.line_number}"
    return "Unknown entry point"


def _describe(
    flow: ArchFlow,
    entry: EntryPoint | None,
    topology: LangGraphTopology | None,
) -> str:
    """Short plain-language description assembled from verified evidence."""
    stage_count = sum(1 for n in flow.nodes if n.kind == "stage")
    parts: list[str] = []
    if entry is not None and entry.detail:
        parts.append(entry.detail.rstrip(".") + ".")
    if topology is not None:
        cond = sum(1 for e in topology.edges if e.conditional)
        parts.append(
            f"Declared graph has {len(topology.nodes)} nodes and "
            f"{len(topology.edges)} edges"
            + (f" ({cond} conditional branches)" if cond else "")
            + "."
        )
    elif stage_count:
        parts.append(
            f"Tracing calls from the entry point reaches {stage_count} "
            "internal processing stage(s) before producing output."
        )
    else:
        parts.append(
            "No internal calls could be traced; the entry point is likely "
            "invoked directly by a framework or runtime."
        )
    return " ".join(parts)


def workflow_stage_nodes(flow: ArchFlow) -> list[ArchNode]:
    """Return a flow's stage nodes in diagram order."""
    return [n for n in flow.nodes if n.kind == "stage"]


def developer_utility_entries(
    entry_report: EntryPointReport,
) -> tuple[EntryPoint, ...]:
    """Entry points that are dev utilities rather than app workflows.

    Tests, unverified script guesses, dev/maintenance scripts, and
    entries already represented by an application workflow are excluded
    upstream; this returns the remaining script/CLI/management entries
    suitable for a collapsible 'developer utilities' listing.
    """
    utilities: list[EntryPoint] = []
    for entry in entry_report.entries:
        if is_test_path(entry.file_path):
            continue
        if entry.kind in {"script_candidate", "django_settings", "django_urls"}:
            continue
        if entry.kind in {"script_main", "cli_command", "django_management"}:
            if is_dev_script_path(entry.file_path):
                utilities.append(entry)
    return tuple(utilities)
