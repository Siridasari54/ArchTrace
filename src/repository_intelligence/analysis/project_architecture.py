"""Project Parts assembly: per-entry-point flows plus honest coverage.

Builds on the flow-tracing engine in ``app_architecture`` — this module
adds project-level concerns: entry-point classification (app vs dev vs
unreachable vs unverified), Streamlit interaction-region splitting,
LangGraph topology flows, and cross-section consistency notes.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace

import networkx as nx

from repository_intelligence.analysis.app_architecture import (
    _FALLBACK_NAME_RE,
    _MODULE_PSEUDO,
    ArchEdge,
    ArchFlow,
    ArchNode,
    _entry_key,
    _execution_order,
    _flow_title,
    _function_index,
    _humanize,
    _illustrative_example,
    _node_fields,
    _start_label,
    build_entry_flow,
    build_import_roots,
    classify_unresolved_call,
    collect_internal_roots,
    is_dev_entry_point,
)
from repository_intelligence.analysis.call_graph import CallGraphBuilder
from repository_intelligence.analysis.entry_points import (
    EntryPoint,
    EntryPointReport,
    detect_entry_points,
)
from repository_intelligence.analysis.flow_regions import (
    CodeRegion,
    SourceIndex,
    analyze_module_regions,
)
from repository_intelligence.analysis.parts_consistency import (
    check_parts_consistency,
)
from repository_intelligence.analysis.walkthrough import resolve_entry_point_nodes
from repository_intelligence.core.models import (
    FunctionCallSite,
    FunctionInfo,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)
from repository_intelligence.insights.architecture import choose_module_key_fn

_MAX_TOPOLOGY_NODES = 20

# Entry kinds ordered for display: user-facing triggers first.
_ENTRY_KIND_PRIORITY = {
    "route_handler": 0,
    "streamlit_app": 1,
    "framework_app": 1,
    "wsgi_app": 2,
    "asgi_app": 2,
    "cli_command": 3,
    "script_main": 4,
    "langgraph_workflow": 5,
    "django_management": 6,
}
@dataclass(frozen=True, slots=True)
class EntryCoverage:
    """Whether one detected entry point is covered by a traced flow."""

    entry: EntryPoint
    status: str  # "traced" | "uncovered"
    reason: str = ""


@dataclass(frozen=True, slots=True)
class UntracedRegion:
    """A source-labeled UI interaction without a resolved processing trace."""

    entry: EntryPoint
    title: str
    line_number: int


@dataclass(frozen=True, slots=True)
class ProjectArchitecture:
    """Complete Project Parts result: inventory, flows, and coverage.

    Flows are per-entry-point only — independent triggers are never merged
    into one sequential workflow. Shared processing appears as the same
    call-graph node ids across flows, which the UI surfaces as shared
    dependencies.
    """

    flows: tuple[ArchFlow, ...] = ()
    coverage: tuple[EntryCoverage, ...] = ()
    dev_entries: tuple[EntryPoint, ...] = ()
    unclear_entries: tuple[EntryPoint, ...] = ()
    unreachable_entries: tuple[EntryPoint, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)
    application_workflows: tuple["ApplicationWorkflow", ...] = ()
    detected_entry_points: int = 0
    confirmed_entry_points: int = 0
    derived_interactive_flows: int = 0
    api_endpoint_flows: int = 0
    partially_traced_regions: int = 0
    untraced_regions: tuple[UntracedRegion, ...] = ()


@dataclass(frozen=True, slots=True)
class ApplicationWorkflow:
    """A higher-level group supported by shared source evidence."""

    title: str
    flow_ids: tuple[str, ...]
    evidence: tuple[str, ...]
def _classify_project_entries(
    entries: tuple[EntryPoint, ...],
    unreachable_keys: Collection[str] | None,
) -> tuple[
    list[EntryPoint],
    list[EntryPoint],
    list[EntryPoint],
    list[EntryPoint],
]:
    """Split detected entries into app / dev / unclear / unreachable groups."""
    app: list[EntryPoint] = []
    dev: list[EntryPoint] = []
    unclear: list[EntryPoint] = []
    unreachable: list[EntryPoint] = []
    unreachable_set = set(unreachable_keys or ())
    for entry in entries:
        if is_dev_entry_point(entry):
            dev.append(entry)
        elif entry.kind == "script_candidate":
            unclear.append(entry)
        elif unreachable_keys is None:
            unclear.append(entry)
        elif _entry_key(entry) in unreachable_set:
            unreachable.append(entry)
        else:
            app.append(entry)
    return app, dev, unclear, unreachable


def _entry_sort_key(entry: EntryPoint) -> tuple[int, str, int]:
    return (
        _ENTRY_KIND_PRIORITY.get(entry.kind, 9),
        entry.file_path,
        entry.line_number,
    )


def _build_streamlit_flows(
    entry: EntryPoint,
    index: int,
    *,
    repo_root,
    call_graph: nx.DiGraph,
    builder: CallGraphBuilder,
    key_fn,
    sites_by_caller,
    import_roots,
    internal_roots,
    fn_index,
    placeholder_files,
    source_index: SourceIndex,
    untraced: list[UntracedRegion] | None = None,
) -> list[ArchFlow]:
    """Split a Streamlit script into startup + per-feature flows.

    Streamlit scripts run top-to-bottom on every interaction, but guarded
    blocks (``if page == "X"``, ``if st.button(...)``) are distinct
    user-triggered features — not one sequential journey.  Module-level
    call lines are partitioned by :func:`analyze_module_regions` and each
    region seeds its own flow from the call-graph callees at those lines.
    Returns an empty list when region analysis finds nothing usable, so
    the caller falls back to a single traced flow.
    """
    try:
        source = (repo_root / entry.file_path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    regions = analyze_module_regions(source, file_path=entry.file_path)
    if regions is None or regions.is_empty:
        return []

    module_id = f"{entry.file_path}::{_MODULE_PSEUDO}"
    if module_id not in call_graph:
        return []

    # (call-site line, callee node id) pairs out of the module node,
    # ordered by source line for deterministic seeds.
    line_callees: list[tuple[int, str]] = []
    for callee in call_graph.successors(module_id):
        for raw in call_graph[module_id][callee].get("call_lines") or ():
            try:
                line_callees.append((int(raw), str(callee)))
            except (TypeError, ValueError):
                continue
    line_callees.sort()

    def _seed_ids(lines: Collection[int]) -> tuple[str, ...]:
        wanted = set(lines)
        seeds: list[str] = []
        seen: set[str] = set()
        for line, callee in line_callees:
            if line in wanted and callee not in seen:
                seen.add(callee)
                seeds.append(callee)
        return tuple(seeds)

    common = dict(
        index=index,
        call_graph=call_graph,
        builder=builder,
        key_fn=key_fn,
        sites_by_caller=sites_by_caller,
        import_roots=import_roots,
        internal_roots=internal_roots,
        fn_index=fn_index,
        placeholder_files=placeholder_files,
        source_index=source_index,
    )

    flows: list[ArchFlow] = []

    def _emit(
        seeds: tuple[str, ...],
        *,
        title: str,
        trigger: str,
        region: CodeRegion | None = None,
    ) -> None:
        if not seeds:
            # A genuine interactive region with no traceable internal
            # calls (e.g. inline widget logic) — report, never drop.
            if region is not None and untraced is not None:
                label = region.title
                if region.parent:
                    label = f"{region.parent}: {label}"
                untraced.append(
                    UntracedRegion(entry, label, region.line_number)
                )
            return
        flow_common = common
        trace_options = dict(
            entry_node_ids=seeds,
            trigger_label=trigger,
            flow_title=title,
        )
        flow = build_entry_flow(
            entry,
            max_stages=80 if region and region.widget == "chat_input" else (
                32 if region and region.kind == "action" else 12
            ),
            max_depth=12 if region and region.kind == "action" else 4,
            max_paths=40 if region and region.kind == "action" else 6,
            complete_reachable=bool(
                region is not None and region.widget == "chat_input"
            ),
            **trace_options,
            **flow_common,
        )
        if flow is not None and len(flow.nodes) >= 2:
            if region is not None and region.widget == "chat_input":
                flow = replace(
                    flow,
                    nodes=tuple(
                        replace(
                            node,
                            label="Assistant answer shown",
                            title="Show Assistant Answer",
                            detail=(
                                "The chat rerun renders the generated assistant "
                                "message in the conversation."
                            ),
                            explanation=(
                                "Displays the generated answer in the chat."
                            ),
                        )
                        if node.kind == "output"
                        else node
                        for node in flow.nodes
                    ),
                )
            flows.append(flow)
        elif region is not None and untraced is not None:
            label = region.title
            if region.parent:
                label = f"{region.parent}: {label}"
            untraced.append(UntracedRegion(entry, label, region.line_number))

    if regions.startup_lines:
        _emit(
            _seed_ids(regions.startup_lines),
            title=f"{_flow_title(entry)} — startup",
            trigger=_start_label(entry),
        )
    chat_regions = [
        region
        for region in regions.features
        if region.kind == "action" and region.widget == "chat_input"
    ]
    paired_state_regions: set[CodeRegion] = set()
    paired_chat_regions: set[CodeRegion] = set()
    for chat_region in chat_regions:
        state_regions = [
            region
            for region in regions.features
            if region.kind == "action"
            and region.widget == "session_state"
            and region.parent == chat_region.parent
        ]
        if not state_regions:
            continue
        paired_chat_regions.add(chat_region)
        paired_state_regions.update(state_regions)
        action_lines = set(chat_region.call_lines)
        for state_region in state_regions:
            action_lines.update(state_region.call_lines)
        _emit(
            _seed_ids(action_lines),
            title=f"{chat_region.parent}: {chat_region.title}",
            trigger=_region_trigger(chat_region),
            region=chat_region,
        )

    for region in regions.features:
        if region in paired_state_regions or region in paired_chat_regions:
            continue
        if region.kind == "main":
            _emit(
                _seed_ids(region.call_lines),
                title=region.title,
                trigger=_start_label(entry),
                region=region,
            )
            continue
        trigger = _region_trigger(region)
        title = (
            f"{region.parent}: {region.title}"
            if region.kind == "action" and region.parent
            else region.title
        )
        _emit(
            _seed_ids(region.call_lines),
            title=title,
            trigger=trigger,
            region=region,
        )
    return flows


_CLICK_WIDGETS = {"button", "form_submit_button", "download_button"}
_UPLOAD_WIDGETS = {"file_uploader", "audio_input", "camera_input"}


def _article(noun: str) -> str:
    return "an" if noun[:1].lower() in "aeiou" else "a"


def _click_trigger(region: "CodeRegion", quoted: str) -> str:
    """Trigger wording for click-style widgets.

    A control rendered once per loop item (``for s in chat_sessions:
    st.button(...)``) selects that item rather than clicking a labelled
    button — ``item_hint`` carries the evidenced noun.
    """
    if region.item_hint:
        return f"User selects {_article(region.item_hint)} {region.item_hint}"
    return f"User clicks {quoted or 'a button'}"


def _region_trigger(region: CodeRegion) -> str:
    """Plain-English trigger label for a detected interactive region."""
    title = region.title
    generic = title == "Interactive action"
    quoted = f"'{title}'" if not generic else ""
    if region.kind == "action":
        # Nested control inside a page — name the actual widget action.
        if region.is_page:
            return f"User selects {quoted or 'an option'}"
        if region.widget == "session_state":
            return "Stored app state triggers this action"
        if region.widget == "chat_input":
            return f"User sends {quoted or 'a chat message'}"
        if region.widget in _UPLOAD_WIDGETS:
            return f"User uploads a file{f' ({quoted})' if quoted else ''}"
        if region.widget in _CLICK_WIDGETS:
            return _click_trigger(region, quoted)
        return f"User triggers {quoted or 'a control'}"
    if region.is_page:
        return (
            f"User opens the {quoted} page"
            if quoted
            else "User opens the page"
        )
    if region.widget == "chat_input":
        return f"User sends {quoted or 'a chat message'}"
    if region.widget in _UPLOAD_WIDGETS:
        return f"User uploads a file{f' ({quoted})' if quoted else ''}"
    if region.widget in _CLICK_WIDGETS:
        return _click_trigger(region, quoted)
    return f"User triggers {quoted or 'a control'}"
def build_project_architecture(
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
    *,
    file_graph: nx.DiGraph | None = None,
    call_graph: nx.DiGraph | None,
    call_sites: tuple[FunctionCallSite, ...] | list[FunctionCallSite],
    entry_report: EntryPointReport | None = None,
    unreachable_entry_keys: Collection[str] | None = (),
    placeholder_files: Collection[str] | None = None,
) -> ProjectArchitecture:
    """Build the complete Project Parts result.

    Every real (non-dev, reachable) entry point gets a traced flow or an
    explicit uncovered reason — nothing is silently dropped to an
    arbitrary top-N. Dev scripts, tests, and benchmarks are classified
    separately and never presented as application workflows.
    """
    report = entry_report or detect_entry_points(repo_result)
    if call_graph is None or call_graph.number_of_nodes() == 0:
        _, dev_entries, unclear_entries, unreachable_entries = (
            _classify_project_entries(report.entries, None)
        )
        return ProjectArchitecture(
            dev_entries=tuple(dev_entries),
            unclear_entries=tuple(unclear_entries),
            unreachable_entries=tuple(unreachable_entries),
            notes=("No function call graph could be built for this repository.",),
            detected_entry_points=len(report.entries),
            confirmed_entry_points=len(report.confirmed),
        )

    file_paths = [
        str(n) for n in (file_graph.nodes() if file_graph is not None else ())
    ]
    if not file_paths:
        file_paths = [p.file_path for p in analysis.files]
    key_fn = choose_module_key_fn(file_paths)
    fn_index = _function_index(analysis)

    import_roots = build_import_roots(analysis)
    internal_roots = collect_internal_roots(analysis)
    sites_by_caller: dict[str, list[FunctionCallSite]] = {}
    for site in call_sites:
        sites_by_caller.setdefault(site.caller_id, []).append(site)

    app_entries, dev_entries, unclear_entries, unreachable_entries = (
        _classify_project_entries(report.entries, unreachable_entry_keys)
    )
    app_entries.sort(key=_entry_sort_key)

    builder = CallGraphBuilder()
    flows: list[ArchFlow] = []
    coverage: list[EntryCoverage] = []
    source_index = SourceIndex(repo_result.local_path)
    untraced_regions: list[UntracedRegion] = []

    def _trace(entry: EntryPoint, index: int) -> list[ArchFlow]:
        """All flows for one entry point (region-split or single)."""
        if entry.kind == "streamlit_app":
            region_flows = _build_streamlit_flows(
                entry,
                index,
                repo_root=repo_result.local_path,
                call_graph=call_graph,
                builder=builder,
                key_fn=key_fn,
                sites_by_caller=sites_by_caller,
                import_roots=import_roots,
                internal_roots=internal_roots,
                fn_index=fn_index,
                placeholder_files=placeholder_files,
                source_index=source_index,
                untraced=untraced_regions,
            )
            if region_flows:
                return region_flows
        if entry.kind == "langgraph_workflow" and (
            entry.flow_edges or entry.node_labels
        ):
            topo = _build_topology_flow(
                entry,
                index=index,
                call_graph=call_graph,
                key_fn=key_fn,
                sites_by_caller=sites_by_caller,
                import_roots=import_roots,
                internal_roots=internal_roots,
                fn_index=fn_index,
                placeholder_files=placeholder_files,
                source_index=source_index,
            )
            if topo is not None:
                return [topo]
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
            placeholder_files=placeholder_files,
            source_index=source_index,
        )
        return [flow] if flow is not None else []

    for index, entry in enumerate(app_entries):
        entry_flows = _trace(entry, index)
        traced = [f for f in entry_flows if f is not None and len(f.nodes) >= 2]
        if traced:
            flows.extend(traced)
            coverage.append(EntryCoverage(entry=entry, status="traced"))
        else:
            coverage.append(
                EntryCoverage(
                    entry=entry,
                    status="uncovered",
                    reason=_uncovered_reason(entry, call_graph),
                )
            )

    notes: list[str] = []
    uncovered = [c for c in coverage if c.status == "uncovered"]
    if uncovered:
        notes.append(
            f"{len(uncovered)} detected entry point(s) could not be "
            "statically traced and are listed under coverage."
        )
    if dev_entries:
        notes.append(
            f"{len(dev_entries)} development/test entry point(s) were "
            "classified as developer utilities, not application workflows."
        )
    if unreachable_entries:
        notes.append(
            f"{len(unreachable_entries)} entry point(s) sit in code that "
            "is not reachable from any active entry point."
        )
    if unclear_entries:
        notes.append(
            f"{len(unclear_entries)} unverified entry-point guess(es) "
            "were not traced."
        )
    if untraced_regions:
        shown = ", ".join(
            f"'{region.title}'" for region in untraced_regions[:6]
        )
        notes.append(
            f"{len(untraced_regions)} interactive region(s) were detected "
            f"but could not be traced to internal processing code "
            f"({shown}) — shown as unverified UI interactions rather than "
            "traced processing workflows."
        )

    parts = ProjectArchitecture(
        flows=tuple(flows),
        coverage=tuple(coverage),
        dev_entries=tuple(dev_entries),
        unclear_entries=tuple(unclear_entries),
        unreachable_entries=tuple(unreachable_entries),
        notes=tuple(notes),
        application_workflows=_build_application_workflows(flows),
        detected_entry_points=len(report.entries),
        confirmed_entry_points=len(report.confirmed),
        derived_interactive_flows=sum(
            1 for flow in flows if flow.entry_kind == "streamlit_app"
        ),
        api_endpoint_flows=sum(
            1 for flow in flows if flow.entry_kind == "route_handler"
        ),
        partially_traced_regions=len(untraced_regions),
        untraced_regions=tuple(untraced_regions),
    )
    for problem in check_parts_consistency(parts):
        notes.append(f"Consistency check: {problem}")
    if len(notes) != len(parts.notes):
        parts = replace(parts, notes=tuple(notes))
    return parts


def _uncovered_reason(entry: EntryPoint, call_graph: nx.DiGraph) -> str:
    """Honest reason an entry point produced no traceable flow."""
    if not resolve_entry_point_nodes(entry, call_graph):
        return (
            "The entry point does not resolve to any function in the call "
            "graph — likely a framework-invoked callback or dynamically "
            "registered handler that static analysis cannot trace."
        )
    return (
        "The call trace from this entry point produced fewer than two "
        "nodes — there is no traceable processing path beyond the trigger."
    )


def _build_application_workflows(flows: Collection[ArchFlow]) -> tuple[ApplicationWorkflow, ...]:
    """Group individual flows only when source nodes or UI parents prove a relationship."""
    flow_list = tuple(flows)
    groups: list[tuple[str, list[ArchFlow], list[str]]] = []

    # Streamlit region titles use "<page>: <action>"; this is direct source evidence.
    parent_flows: dict[str, list[ArchFlow]] = {}
    for flow in flow_list:
        if ":" in flow.title:
            parent = flow.title.split(":", 1)[0].strip()
            parent_flows.setdefault(parent, []).append(flow)
    for parent, members in parent_flows.items():
        if len(members) >= 2:
            groups.append(
                (
                    parent,
                    members,
                    ["The same UI page is evidenced by the guarded source regions."],
                )
            )

    # Otherwise, group by genuinely shared internal callees. External libraries,
    # shared imports, and endpoint modules alone are deliberately insufficient.
    grouped_ids = {id(flow) for members in (g[1] for g in groups) for flow in members}
    remaining = [flow for flow in flow_list if id(flow) not in grouped_ids]
    for flow in remaining:
        stage_ids = {n.node_id for n in flow.nodes if n.kind == "stage"}
        matches: list[tuple[set[str], ArchFlow]] = []
        for member in remaining:
            if member is flow:
                continue
            member_ids = {n.node_id for n in member.nodes if n.kind == "stage"}
            shared = stage_ids & member_ids
            if shared:
                matches.append((shared, member))
        if matches:
            members = [flow] + [member for _, member in matches]
            if len({id(member) for member in members}) >= 2:
                shared_labels = sorted(
                    {
                        n.title or n.label
                        for member in members
                        for n in member.nodes
                        if n.kind == "stage"
                        and n.node_id
                        in set.intersection(
                            *[
                                {x.node_id for x in m.nodes if x.kind == "stage"}
                                for m in members
                            ]
                        )
                    }
                )
                title = shared_labels[0] if len(shared_labels) == 1 else "Shared processing workflow"
                evidence = tuple(
                    f"Flows share verified internal step: {label}"
                    for label in shared_labels[:4]
                )
                groups.append((title, members, list(evidence)))

    # Deduplicate by member set and cap to keep the UI readable.
    seen: set[frozenset[str]] = set()
    result: list[ApplicationWorkflow] = []
    for title, members, evidence in groups:
        member_ids = frozenset(member.flow_id for member in members)
        if member_ids in seen:
            continue
        seen.add(member_ids)
        result.append(
            ApplicationWorkflow(
                title=title,
                flow_ids=tuple(member.flow_id for member in members),
                evidence=tuple(evidence),
            )
        )
    return tuple(result[:8])
def _build_topology_flow(
    entry: EntryPoint,
    *,
    index: int,
    call_graph: nx.DiGraph,
    key_fn: Callable[[str], str],
    sites_by_caller: dict[str, list[FunctionCallSite]],
    import_roots: dict[str, str],
    internal_roots: set[str],
    fn_index: Mapping[tuple[str, str], FunctionInfo],
    placeholder_files: Collection[str] | None = None,
    source_index: SourceIndex | None = None,
) -> ArchFlow | None:
    """Build a flow from a LangGraph workflow's DECLARED topology.

    Node names and edges come from ``add_node`` / ``add_edge`` /
    ``add_conditional_edges`` calls — the graph structure the framework
    will execute, not a call-graph trace. Conditional edges are rendered
    as labeled branches.
    """
    labels = list(entry.node_labels)
    if not labels:
        # Fall back to endpoints mentioned in flow_edges.
        for edge_text in entry.flow_edges:
            for part in re.split(r"\s*(?:->|=>)\s*", edge_text):
                part = part.strip()
                if part and part not in {"START", "END"} and part not in labels:
                    labels.append(part)
    trace_truncated = len(labels) > _MAX_TOPOLOGY_NODES
    labels = labels[:_MAX_TOPOLOGY_NODES]
    if not labels:
        return None

    # Best-effort map: declared node label -> call-graph node in same file.
    file_nodes = [
        nid
        for nid, data in call_graph.nodes(data=True)
        if str(data.get("file_path", "")) == entry.file_path
    ]

    def _norm(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    def _resolve_node(label: str) -> str | None:
        norm = _norm(label)
        for nid in file_nodes:
            data = call_graph.nodes[nid]
            name = str(data.get("name", ""))
            qname = str(data.get("qualified_name", ""))
            if _norm(name) == norm or _norm(qname) == norm:
                return nid
        for target in entry.target_functions:
            if _norm(target) == norm:
                for nid in file_nodes:
                    if str(call_graph.nodes[nid].get("name", "")) == target:
                        return nid
        return None

    nodes: list[ArchNode] = [
        ArchNode(
            node_id="start",
            label=_start_label(entry),
            kind="start",
            detail=(
                f"{entry.detail} — {entry.file_path}:{entry.line_number}. "
                "The compiled graph is invoked by application code; node "
                "functions run under framework control."
            ),
            file_path=entry.file_path,
            line_number=entry.line_number,
            confidence=(
                "confirmed" if entry.confidence == "confirmed" else "inferred"
            ),
            title=_start_label(entry),
            explanation=(
                f"{entry.detail} — the compiled workflow graph runs when "
                "application code invokes it."
                if entry.detail
                else "The compiled workflow graph runs when application "
                "code invokes it."
            ),
        )
    ]
    label_to_id: dict[str, str] = {}
    conditional_sources: set[str] = set()
    plain_edge_pairs: list[tuple[str, str]] = []
    conditional_pairs: list[tuple[str, str, str]] = []

    for edge_text in entry.flow_edges:
        if "=>" in edge_text:
            m = re.match(r"(.+?)\s*=>\s*(.+?)\s+via\s+(.+)$", edge_text)
            if m:
                src, dst, router = (p.strip() for p in m.groups())
                conditional_pairs.append((src, dst, router))
                conditional_sources.add(src)
        elif "->" in edge_text:
            src, dst = (p.strip() for p in edge_text.split("->", 1))
            plain_edge_pairs.append((src, dst))

    label_resolved: dict[str, str] = {}
    for pos, label in enumerate(labels):
        nid = f"tg_{pos}_{re.sub(r'[^A-Za-z0-9]+', '_', label)}"
        label_to_id[label] = nid
        resolved = _resolve_node(label)
        if resolved is not None:
            label_resolved[label] = resolved
        is_branch_src = label in conditional_sources
        if resolved is not None:
            data = call_graph.nodes[resolved]
            file_path = str(data.get("file_path", ""))
            qualified = str(data.get("qualified_name", ""))
            fn = fn_index.get((file_path, qualified))
            signature = fn.signature if fn is not None else ""
            detail = (
                f"Declared workflow node '{label}' implemented by "
                f"{qualified or label} at {file_path}:"
                f"{int(data.get('start_line', 1))}. Executed by the "
                "LangGraph runtime when the graph runs."
            )
        else:
            file_path = entry.file_path
            signature = ""
            detail = (
                f"Declared workflow node '{label}' in the compiled graph. "
                "No matching function was resolved statically."
            )
        explanation = (
            "A step in the declared workflow graph; the framework routes "
            "execution through these nodes in order."
        )
        if is_branch_src:
            explanation += " This node's outgoing edges are conditional."
        nodes.append(
            ArchNode(
                node_id=nid,
                label=label,
                kind="stage",
                detail=detail,
                file_path=file_path,
                line_number=(
                    int(call_graph.nodes[resolved].get("start_line", 1))
                    if resolved is not None
                    else entry.line_number
                ),
                module=key_fn(file_path) if file_path else "",
                confidence="traced" if resolved is not None else "inferred",
                signature=signature,
                title=_humanize(label),
                explanation=explanation,
                branch=is_branch_src,
                fallback=bool(_FALLBACK_NAME_RE.search(label)),
                caution=(
                    "placeholder_or_stub"
                    if file_path and file_path in set(placeholder_files or ())
                    else ""
                ),
            )
        )

    edges: list[ArchEdge] = []
    # Connect trigger to declared entry node (or first node).
    entry_label = entry.graph_entry or (labels[0] if labels else "")
    first_dst = label_to_id.get(entry_label, label_to_id.get(labels[0], ""))
    if first_dst:
        edges.append(ArchEdge(src="start", dst=first_dst, label="invokes"))
    seen_edge_pairs: set[tuple[str, str]] = {("start", first_dst)} if first_dst else set()

    def _add_edge(edge: ArchEdge) -> None:
        pair = (edge.src, edge.dst)
        if pair in seen_edge_pairs:
            return
        seen_edge_pairs.add(pair)
        edges.append(edge)

    for src, dst in plain_edge_pairs:
        s = "start" if src == "START" else label_to_id.get(src)
        d = "output" if dst == "END" else label_to_id.get(dst)
        if s and d:
            _add_edge(ArchEdge(src=s, dst=d))
    for src, dst, router in conditional_pairs:
        s = "start" if src == "START" else label_to_id.get(src)
        d = "output" if dst == "END" else label_to_id.get(dst)
        if s and d:
            _add_edge(
                ArchEdge(src=s, dst=d, label=f"branch via {router}")
            )
    # Nodes never referenced by an edge still need placement.
    linked = {e.src for e in edges} | {e.dst for e in edges}
    prev = first_dst or ""
    for label in labels:
        nid = label_to_id[label]
        if nid not in linked and prev:
            edges.append(ArchEdge(src=prev, dst=nid))
            prev = nid
        elif nid in linked:
            prev = nid

    # The inferred output node always exists; declared END edges feed it
    # directly, otherwise sink stages are connected to it.
    if not any(n.node_id == "output" for n in nodes):
        nodes.append(
            ArchNode(
                node_id="output",
                label="Final state / report",
                kind="output",
                detail=(
                    "The compiled workflow returns its final state to "
                    "the caller (inferred endpoint)."
                ),
                confidence="inferred",
                title="Workflow result",
                explanation=(
                    "The graph finishes and returns its accumulated "
                    "state to whatever invoked it."
                ),
            )
        )
    if not any(e.dst == "output" for e in edges):
        sinks = [
            n.node_id
            for n in nodes
            if n.kind == "stage"
            and n.node_id not in {e.src for e in edges}
        ]
        for nid in sinks[:3]:
            edges.append(ArchEdge(src=nid, dst="output", label="returns"))

    # External/storage interactions inside resolved node functions.
    ext_nodes: dict[tuple[str, str], str] = {}
    topo_bindings: dict[str, dict[str, str]] = {}
    for label, resolved in label_resolved.items():
        src_id = label_to_id[label]
        for site in sites_by_caller.get(resolved, []):
            if site.callee_id is not None:
                continue
            if site.caller_file not in topo_bindings:
                topo_bindings[site.caller_file] = (
                    source_index.instance_bindings(site.caller_file, import_roots)
                    if source_index is not None
                    else {}
                )
            category, module_name = classify_unresolved_call(
                site,
                import_roots=import_roots,
                internal_roots=internal_roots,
                instance_roots=topo_bindings[site.caller_file],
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
                        module=key_fn(site.caller_file),
                        confidence="traced",
                        title=(
                            f"Read or write stored data: {_humanize(module_name or site.callee_name)}"
                            if category == "storage"
                            else f"Call external service: {_humanize(module_name or site.callee_name)}"
                        ),
                        explanation=(
                            f"{verb} call made inside workflow node "
                            f"'{label}', detected from static call-site "
                            "evidence."
                        ),
                    )
                )
            edges.append(
                ArchEdge(src=src_id, dst=ext_id, label=f"calls {site.callee_name}()")
            )

    edge_tuple = tuple(edges)
    # Number steps in edge order (topology declaration order).
    ordered_ids = _execution_order(tuple(nodes), edge_tuple)
    step_map = {nid: i + 1 for i, nid in enumerate(ordered_ids)}
    final_nodes = tuple(
        sorted(
            (
                ArchNode(
                    **{
                        **_node_fields(n),
                        "step_no": step_map.get(n.node_id, 0),
                    }
                )
                for n in nodes
            ),
            key=lambda n: (n.step_no or 999, n.node_id),
        )
    )
    flow_id = f"flow_{index}_{re.sub(r'[^A-Za-z0-9]+', '_', entry.kind)}"
    return ArchFlow(
        flow_id=flow_id,
        title=_flow_title(entry),
        entry_kind=entry.kind,
        nodes=final_nodes,
        edges=edge_tuple,
        entry=entry,
        example=_illustrative_example(final_nodes, edge_tuple, entry),
        trace_truncated=trace_truncated,
    )
