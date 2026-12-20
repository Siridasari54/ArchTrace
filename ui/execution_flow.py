"""Execution Flow page: workflows, call trace, and code relationships."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    RepositoryIngestionResult,
)
from repository_intelligence.analysis.app_architecture import ArchNode
from repository_intelligence.analysis.architecture_dot import render_flow_dot
from repository_intelligence.analysis.function_inspector import (
    describe_profile,
    function_profile,
)
from repository_intelligence.analysis.walkthrough import format_node_label
from repository_intelligence.analysis.workflow_dot import (
    render_ego_dot,
    render_langgraph_dot,
)
from repository_intelligence.analysis.workflows import (
    AppWorkflow,
    build_app_workflows,
    developer_utility_entries,
    parse_langgraph_topology,
)

from ui.common import (
    get_or_build_graphs,
    open_in_code_explorer,
)
from ui.entry_points import get_entry_point_report
from ui.theme import badge_html, render_page_header

_MAX_TRACE_PATHS = 8
_MAX_RELATIONS = 12
_MAX_PATHS_SHOWN = 8

_NODE_KIND_BADGE = {
    "start": ("Trigger", "info"),
    "stage": ("Processing", "neutral"),
    "external": ("External API", "warn"),
    "storage": ("Storage / DB", "ok"),
    "output": ("Output", "info"),
}


def render_execution_flow(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render workflows, call tracing, and code-relationship exploration."""
    render_page_header(
        "Execution Flow",
        "How the application runs: workflows from trigger to output, "
        "function-level call traces, and verified code relationships.",
        right_badge="Static Analysis",
    )
    analysis, file_graph, call_graph, call_sites = get_or_build_graphs(
        code_service, dep_service, repo_result
    )
    entry_report = get_entry_point_report(code_service, repo_result)
    workflows = _get_workflows(
        repo_result,
        analysis,
        file_graph,
        call_graph,
        call_sites,
        entry_report,
    )

    st.subheader("Application Workflows")
    st.caption(
        "Meaningful execution paths discovered from routes, workflows, "
        "and scripts — traced through the actual call graph."
    )
    _render_workflows(workflows, entry_report)

    st.divider()
    st.subheader("Workflow Details")
    st.caption(
        "Pick a workflow to see what triggers it, what each stage does, "
        "and which integrations it uses."
    )
    _render_workflow_details(workflows, call_graph, call_sites, entry_report)

    st.divider()
    st.subheader("Technical Call Trace")
    st.caption(
        "Function-level execution: select any function to see the calls "
        "it makes, in traced order. Static inference — not runtime proof."
    )
    _render_call_trace(dep_service, call_graph, call_sites, entry_report)

    st.divider()
    st.subheader("Advanced Code Relationships")
    st.caption(
        "Who calls a function, what it calls, verified multi-step paths, "
        "and a focused relationship diagram."
    )
    _render_relationships(dep_service, call_graph, call_sites, entry_report)


def _get_workflows(repo_result, analysis, file_graph,
                   call_graph, call_sites, entry_report):
    """Build (or reuse) the session-cached workflow list."""
    slug = repo_result.repository.slug
    cached = st.session_state.get("flow_workflows")
    if (
        cached is not None
        and cached.get("slug") == slug
        and cached.get("path") == repo_result.local_path.resolve()
    ):
        return cached["workflows"]
    with st.spinner("Discovering application workflows..."):
        workflows = build_app_workflows(
            repo_result,
            analysis,
            file_graph=file_graph,
            call_graph=call_graph,
            call_sites=call_sites,
            entry_report=entry_report,
        )
    st.session_state["flow_workflows"] = {
        "slug": slug,
        "path": repo_result.local_path.resolve(),
        "workflows": workflows,
    }
    return workflows


# ---------------------------------------------------------------------------
# Section 1: Application Workflows
# ---------------------------------------------------------------------------


def _render_workflows(
    workflows: tuple[AppWorkflow, ...], entry_report
) -> None:
    if not workflows:
        st.info(
            "No application workflows could be traced for this repository. "
            "Use **Technical Call Trace** or **Advanced Code Relationships** "
            "to inspect functions directly."
        )
    for idx, workflow in enumerate(workflows):
        with st.expander(
            f"{workflow.title} — {workflow.kind_label}",
            expanded=idx == 0,
        ):
            st.markdown(
                f"{badge_html(workflow.kind_label, 'info')} "
                f"{badge_html(workflow.confidence, 'ok' if workflow.confidence == 'Confirmed' else 'warn')}",
                unsafe_allow_html=True,
            )
            st.markdown(f"**Starts at:** `{workflow.trigger_label}`")
            st.markdown(f"**Purpose:** {workflow.purpose}")
            st.markdown(workflow.description)
            _render_workflow_diagram(workflow)
            if workflow.external_labels or workflow.storage_labels:
                integrations = (
                    [f"external: {x}" for x in workflow.external_labels]
                    + [f"storage: {x}" for x in workflow.storage_labels]
                )
                st.caption("Integrations: " + ", ".join(integrations))
            if workflow.file_path and st.button(
                f"Open `{workflow.file_path}` in Code Explorer",
                key=f"wf_open_{workflow.workflow_id}",
            ):
                open_in_code_explorer(workflow.file_path)
    _render_developer_utilities(entry_report)


def _render_developer_utilities(entry_report) -> None:
    """Collapsible listing of dev/maintenance scripts (not app workflows)."""
    utilities = developer_utility_entries(entry_report)
    if not utilities:
        return
    with st.expander(f"Developer utilities & scripts ({len(utilities)})"):
        st.caption(
            "Maintenance, seeding, and evaluation scripts detected in the "
            "repository. These are not part of the main application "
            "workflows above."
        )
        for entry in utilities[:15]:
            st.markdown(
                f"- `{entry.file_path}:{entry.line_number}` — {entry.name} "
                f"({entry.kind})"
            )


def _render_workflow_diagram(workflow: AppWorkflow) -> None:
    """Render the workflow's Graphviz diagram (topology or call trace)."""
    if workflow.topology is not None:
        st.caption(
            "Declared LangGraph structure — solid arrows are fixed edges, "
            "dashed arrows are conditional branches chosen by a router."
        )
        dot = render_langgraph_dot(workflow.topology)
        st.graphviz_chart(dot, width="stretch")
    elif workflow.arch_flow is not None:
        st.caption(
            "Call trace from the entry point — stages are functions "
            "actually reached by static call analysis."
        )
        dot = render_flow_dot(workflow.arch_flow)
        st.graphviz_chart(dot, width="stretch")


def _render_workflow_details(
    workflows: tuple[AppWorkflow, ...],
    call_graph,
    call_sites,
    entry_report,
) -> None:
    if not workflows:
        st.info("No workflows to inspect.")
        return
    labels = [f"{w.title} ({w.kind_label})" for w in workflows]
    selected = st.selectbox(
        "Select a workflow",
        options=labels,
        key="flow_detail_select",
    )
    workflow = workflows[labels.index(selected)]
    _render_workflow_detail(workflow, call_graph, call_sites, entry_report)


def _render_workflow_detail(workflow, call_graph, call_sites, entry_report) -> None:
    """Full detail panel for one selected workflow."""
    st.markdown(f"### {workflow.title}")
    st.markdown(
        f"{badge_html(workflow.kind_label, 'info')} "
        f"{badge_html(workflow.confidence, 'ok' if workflow.confidence == 'Confirmed' else 'warn')}",
        unsafe_allow_html=True,
    )

    st.markdown("**1. What triggers it**")
    st.markdown(workflow.trigger_label)

    st.markdown("**2. Input**")
    st.markdown(_input_description(workflow))

    if workflow.topology is not None:
        _render_topology_detail(workflow, call_graph, call_sites, entry_report)
    elif workflow.arch_flow is not None:
        _render_trace_detail(workflow)

    st.markdown("**Output**")
    output = _output_node(workflow)
    if output is not None:
        st.markdown(f"{output.label} — {output.detail}")
    else:
        st.markdown("_No verified output stage was traced._")

    st.markdown("**Source**")
    st.markdown(f"`{workflow.file_path}:{workflow.line_number}`")
    if st.button(
        "Open in Code Explorer",
        key=f"wf_detail_open_{workflow.workflow_id}",
    ):
        open_in_code_explorer(workflow.file_path)


def _input_description(workflow: AppWorkflow) -> str:
    """Kind-based, honestly hedged input description."""
    kind = workflow.entry_kind
    if kind == "route_handler":
        return (
            "An incoming HTTP request (path, headers, and body as defined "
            "by the route). Exact parameters are defined by the handler "
            "signature in the source file."
        )
    if kind == "langgraph_workflow":
        return (
            "A state dictionary passed to the compiled LangGraph workflow "
            "(e.g. via `graph.invoke(...)`); the exact keys are defined by "
            "the workflow's state schema."
        )
    if kind == "streamlit_app":
        return "User interaction with the rendered Streamlit widgets."
    if kind in {"cli_command", "django_management"}:
        return "Command-line arguments supplied by the user."
    if kind == "script_main":
        return "Command-line arguments or environment when the script runs."
    return "Provided by the framework or runtime that invokes this entry point."


def _render_topology_detail(workflow, call_graph, call_sites, entry_report) -> None:
    """Stage/decision detail for a LangGraph-declared workflow."""
    topology = workflow.topology
    assert topology is not None
    st.markdown("**3. Execution stages (declared graph)**")
    st.markdown(
        f"Entry node `{topology.entry_label or 'unknown'}`; "
        f"{len(topology.nodes)} nodes, {len(topology.edges)} edges."
    )
    st.markdown("Nodes: " + ", ".join(f"`{n}`" for n in topology.nodes))
    conditional = [e for e in topology.edges if e.conditional]
    if conditional:
        st.markdown("**Decisions / branches**")
        for edge in conditional[:8]:
            st.markdown(
                f"- `{edge.src}` → `{edge.dst}` decided by `{edge.router}()`"
            )

    st.markdown("**Inspect a node**")
    node_label = st.selectbox(
        "Workflow node",
        options=list(topology.nodes),
        key=f"lg_node_{workflow.workflow_id}",
    )
    _render_langgraph_node_detail(
        workflow, node_label, call_graph, call_sites, entry_report
    )


def _render_trace_detail(workflow) -> None:
    """Stage detail for a call-trace workflow."""
    flow = workflow.arch_flow
    assert flow is not None
    stages = [n for n in flow.nodes if n.kind == "stage"]
    st.markdown(f"**3. Processing stages ({len(stages)} traced)**")
    for node in stages[:15]:
        st.markdown(f"- `{node.label}` — `{node.file_path}:{node.line_number}`")
    if len(stages) > 15:
        st.caption(f"…and {len(stages) - 15} more traced stages.")

    branch_points = _branch_points(flow)
    if branch_points:
        st.markdown("**Possible branches**")
        for node in branch_points[:6]:
            st.markdown(
                f"- `{node.label}` has multiple outgoing calls — the exact "
                "path depends on runtime conditions."
            )

    st.markdown("**Inspect a component**")
    options = [n.node_id for n in flow.nodes]
    labels = {n.node_id: n.label for n in flow.nodes}
    selected_label = st.selectbox(
        "Component",
        options=[labels[o] for o in options],
        key=f"arch_node_{workflow.workflow_id}",
    )
    node_id = options[[labels[o] for o in options].index(selected_label)]
    node = next(n for n in flow.nodes if n.node_id == node_id)
    _render_arch_node_detail(workflow, node)


def _branch_points(flow) -> list[ArchNode]:
    """Stage nodes with more than one outgoing edge (possible branches)."""
    out_count: dict[str, int] = {}
    for edge in flow.edges:
        out_count[edge.src] = out_count.get(edge.src, 0) + 1
    return [
        n
        for n in flow.nodes
        if n.kind == "stage" and out_count.get(n.node_id, 0) > 1
    ]


def _output_node(workflow):
    if workflow.arch_flow is None:
        return None
    return next(
        (n for n in workflow.arch_flow.nodes if n.kind == "output"), None
    )


def _render_langgraph_node_detail(
    workflow, node_label, call_graph, call_sites, entry_report
):
    """Best-effort resolution of a LangGraph node label to source code."""
    entry = _entry_for_workflow(workflow, entry_report)
    candidates = [
        nid
        for nid, data in call_graph.nodes(data=True)
        if data.get("file_path") == (entry.file_path if entry else "")
    ]
    needle = node_label.lower().replace("-", "_")
    match = next(
        (
            nid
            for nid in candidates
            if needle in str(call_graph.nodes[nid].get("name", "")).lower()
            or needle in str(call_graph.nodes[nid].get("qualified_name", "")).lower()
        ),
        None,
    )
    if match is None:
        st.caption(
            f"Node `{node_label}` has no directly resolvable function in "
            "the call graph — it may be defined dynamically or in another "
            "module."
        )
        return
    profile = function_profile(
        call_graph, match, call_sites=call_sites, entry_report=entry_report
    )
    if profile is not None:
        st.markdown(describe_profile(profile))
        st.markdown(
            f"**Source:** `{profile.file_path}:{profile.line_number}`"
        )
        if st.button(
            "Open in Code Explorer",
            key=f"lg_node_open_{workflow.workflow_id}_{match}",
        ):
            open_in_code_explorer(profile.file_path)


def _render_arch_node_detail(workflow, node: ArchNode) -> None:
    kind_label, kind_tone = _NODE_KIND_BADGE.get(node.kind, ("Component", "neutral"))
    st.markdown(
        f"{badge_html(node.label, 'info')} {badge_html(kind_label, kind_tone)}",
        unsafe_allow_html=True,
    )
    st.markdown(node.detail)
    if node.file_path:
        st.markdown(f"**Source:** `{node.file_path}:{node.line_number}`")
        if st.button(
            "Open in Code Explorer",
            key=f"node_open_{workflow.workflow_id}_{node.node_id}",
        ):
            open_in_code_explorer(node.file_path)


def _entry_for_workflow(workflow, entry_report):
    if workflow.arch_flow is not None and workflow.arch_flow.entry is not None:
        return workflow.arch_flow.entry
    return None


# ---------------------------------------------------------------------------
# Section 3: Technical Call Trace
# ---------------------------------------------------------------------------


def _render_call_trace(dep_service, call_graph, call_sites, entry_report) -> None:
    func_nodes = sorted(call_graph.nodes())
    if not func_nodes:
        st.info("No functions available in the call graph.")
        return

    preset = st.session_state.get("flow_target_fn")
    if preset not in func_nodes:
        st.session_state.pop("flow_target_fn", None)
        preset = None
    default_index = func_nodes.index(preset) if preset else 0

    def _label(node_id: str) -> str:
        return format_node_label(call_graph, node_id)

    target = st.selectbox(
        "Function to trace",
        options=func_nodes,
        format_func=_label,
        index=default_index,
        key="flow_target_fn",
    )
    max_depth = st.slider(
        "Trace depth", min_value=1, max_value=5, value=3, key="flow_trace_depth"
    )

    profile = function_profile(
        call_graph, target, call_sites=call_sites, entry_report=entry_report
    )
    if profile is not None:
        st.markdown(describe_profile(profile))

    flow = dep_service.trace_execution_flow(
        call_graph, target, direction="callees", max_depth=max_depth
    )
    if flow.has_cycles:
        st.caption(
            "Recursive call paths were detected and truncated safely — "
            "the trace may not show every possible path."
        )

    paths = flow.callee_paths[:_MAX_TRACE_PATHS]
    if not paths:
        st.info(
            "No internal callees were traced from this function. It may "
            "call only external/dynamic functions, or be a leaf in the "
            "static call graph."
        )
    for idx, path in enumerate(paths, 1):
        steps = [p.removesuffix(" (cycle)") for p in path]
        chain = "  →  ".join(_label(n) for n in steps)
        st.markdown(f'<div class="at-step-chain">{idx}. {chain}</div>', unsafe_allow_html=True)
        first_file = _node_file(call_graph, steps[0]) if steps else ""
        if first_file and st.button(
            f"Open source for path {idx}", key=f"trace_open_{idx}_{target}"
        ):
            open_in_code_explorer(first_file)
    if len(flow.callee_paths) > _MAX_TRACE_PATHS:
        st.caption(
            f"Showing {_MAX_TRACE_PATHS} of {len(flow.callee_paths)} traced "
            "call paths — deeper or alternative paths exist."
        )


def _node_file(call_graph, node_id: str) -> str:
    clean = node_id.removesuffix(" (cycle)")
    data = call_graph.nodes.get(clean)
    return str(data.get("file_path", "")) if data else ""


# ---------------------------------------------------------------------------
# Section 4: Advanced Code Relationships
# ---------------------------------------------------------------------------


def _render_relationships(dep_service, call_graph, call_sites, entry_report) -> None:
    func_nodes = sorted(call_graph.nodes())
    if not func_nodes:
        st.info("No functions available in the call graph.")
        return

    def _label(node_id: str) -> str:
        return format_node_label(call_graph, node_id)

    target = st.selectbox(
        "Select a function or method",
        options=func_nodes,
        format_func=_label,
        key="flow_rel_fn",
    )

    profile = function_profile(
        call_graph, target, call_sites=call_sites, entry_report=entry_report
    )
    if profile is not None:
        st.markdown("**Selected function**")
        st.markdown(describe_profile(profile))
        if st.button(
            f"Open `{profile.file_path}` in Code Explorer",
            key=f"rel_open_{target}",
        ):
            open_in_code_explorer(profile.file_path)

    callers = dep_service.get_callers(call_graph, target)
    callees = dep_service.get_callees(call_graph, target)
    flow = dep_service.trace_execution_flow(
        call_graph, target, direction="both", max_depth=3
    )

    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("**Called by**")
        _render_relation_list(callers, "caller", target)
    with col_d:
        st.markdown("**Calls**")
        _render_relation_list(callees, "callee", target)

    _render_relation_paths(flow, _label)
    _render_ego_diagram(call_graph, target, callers, callees, _label)


def _render_relation_list(relations, kind: str, target: str) -> None:
    """Render callers/callees with honest empty-state explanations."""
    if not relations:
        if kind == "caller":
            st.info(
                "No verified direct callers found for this function.\n\n"
                "Possible explanations:\n"
                "- The function may be invoked by a framework (e.g. a route "
                "handler or LangGraph node).\n"
                "- Its caller may be resolved dynamically at runtime.\n"
                "- Static analysis may not detect the relationship."
            )
        else:
            st.info(
                "No verified internal callees found for this function.\n\n"
                "It may only call external libraries, use dynamic dispatch, "
                "or be a leaf function."
            )
        return
    shown = relations[:_MAX_RELATIONS]
    for rel in shown:
        st.markdown(
            f"- `{rel.name}` — `{rel.file_path}:{rel.start_line}` "
            f"(call at line {rel.call_line})"
        )
    if len(relations) > _MAX_RELATIONS:
        st.caption(f"…and {len(relations) - _MAX_RELATIONS} more.")


def _render_relation_paths(flow, label_fn) -> None:
    """Render verified multi-step paths with coverage honesty."""
    st.markdown("**Related execution paths**")
    if flow.has_cycles:
        st.caption(
            "Recursive call paths were detected and truncated safely."
        )
    shown = 0
    if flow.caller_paths:
        st.markdown("*Incoming (who reaches this function):*")
        for path in flow.caller_paths[:_MAX_PATHS_SHOWN]:
            st.code(" -> ".join(label_fn(n) for n in path), language="text")
            shown += 1
    if flow.callee_paths:
        st.markdown("*Outgoing (what this function reaches):*")
        for path in flow.callee_paths[:_MAX_PATHS_SHOWN]:
            st.code(" -> ".join(label_fn(n) for n in path), language="text")
            shown += 1
    if not shown:
        st.info(
            "No multi-step execution paths were found involving this "
            "function within the traced depth. Increase depth in "
            "**Technical Call Trace** or inspect its callers/callees above."
        )


def _render_ego_diagram(call_graph, target, callers, callees, label_fn) -> None:
    """Graphviz ego-network: callers → selected function → callees."""
    st.markdown("**Relationship diagram**")
    caller_pairs = [
        (r.function_id, f"{r.name} ({r.file_path}:{r.start_line})")
        for r in callers[:8]
    ]
    callee_pairs = [
        (r.function_id, f"{r.name} ({r.file_path}:{r.start_line})")
        for r in callees[:8]
    ]
    if not caller_pairs and not callee_pairs:
        st.info(
            "The diagram needs at least one verified relationship. "
            "Inspect the function's source in Code Explorer instead."
        )
        return
    center_label = label_fn(target)
    dot = render_ego_dot(target, center_label, caller_pairs, callee_pairs)
    st.graphviz_chart(dot, width="stretch")
    st.caption(
        "Blue nodes call the selected function; gray nodes are called by "
        "it. Select a related function above to inspect it instead."
    )
