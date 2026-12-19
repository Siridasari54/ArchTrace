"""Execution Flow Analysis page: callers, callees, and execution paths."""

from __future__ import annotations

import networkx as nx
import streamlit as st

from repository_intelligence import DependencyService
from repository_intelligence.analysis.graph_visualizer import build_dependency_figure


def render_flow_tab(
    dep_service: DependencyService, call_graph: nx.DiGraph
) -> None:
    """Render the execution flow explorer for a selected function."""
    func_nodes = sorted(call_graph.nodes())
    if not func_nodes:
        st.info("No functions available in the call graph.")
        return

    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        target_fn = st.selectbox(
            "Select function to trace execution flow",
            options=func_nodes,
            key="flow_target_fn",
        )
    with col2:
        direction = st.selectbox(
            "Direction",
            options=["both", "callers", "callees"],
            key="flow_direction",
        )
    with col3:
        max_depth = st.slider(
            "Max depth",
            min_value=1,
            max_value=5,
            value=3,
            key="flow_max_depth",
        )

    callers = dep_service.get_callers(call_graph, target_fn)
    callees = dep_service.get_callees(call_graph, target_fn)
    flow = dep_service.trace_execution_flow(
        call_graph, target_fn, direction=direction, max_depth=max_depth
    )

    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown(f"**Direct Callers ({len(callers)})**")
        _render_relations(callers, "Caller")

    with col_d:
        st.markdown(f"**Direct Callees ({len(callees)})**")
        _render_relations(callees, "Callee")

    if flow.has_cycles:
        st.warning(
            "Recursive or cyclic call paths were detected and truncated safely."
        )

    st.markdown("**Execution Paths**")
    if flow.caller_paths:
        st.markdown("*Caller Paths (Incoming):*")
        for path in flow.caller_paths[:20]:
            st.code(" -> ".join(path), language="text")
    if flow.callee_paths:
        st.markdown("*Callee Paths (Outgoing):*")
        for path in flow.callee_paths[:20]:
            st.code(" -> ".join(path), language="text")
    if not flow.caller_paths and not flow.callee_paths:
        st.info("No multi-step execution paths found for this selection.")

    subgraph = call_graph.subgraph(flow.related_node_ids).copy()
    flow_fig = build_dependency_figure(
        subgraph,
        title=f"Execution Flow Subgraph: {target_fn}",
        highlight_node=target_fn,
    )
    st.plotly_chart(flow_fig, use_container_width=True)


def _render_relations(relations, label: str) -> None:
    """Render a callers/callees dataframe or an empty-state message."""
    if not relations:
        st.info(f"No direct {'callers' if label == 'Caller' else 'internal callees'} detected.")
        return
    st.dataframe(
        [
            {label: r.name, "File": r.file_path, "Call Line": r.call_line}
            for r in relations
        ],
        use_container_width=True,
        hide_index=True,
    )
