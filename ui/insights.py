"""Reusable insight panels: module architecture diagram and change hotspots."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    RepositoryIngestionResult,
    build_module_dependency_graph,
)
from repository_intelligence.analysis.graph_visualizer import build_dependency_figure

from ui.common import get_hotspot_analyzer, get_or_build_graphs


def render_module_architecture(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render a simple module-level diagram of how packages connect."""
    _, file_graph, _, _ = get_or_build_graphs(code_service, dep_service, repo_result)
    module_graph = build_module_dependency_graph(file_graph)

    st.caption(
        "Each box is a top-level folder or package. An arrow from A to B means "
        "files in A import files in B — i.e., A depends on B."
    )
    fig = build_dependency_figure(
        module_graph,
        title="How the modules connect",
        empty_message="No inter-module dependencies detected.",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_hotspots_panel(repo_result: RepositoryIngestionResult) -> None:
    """Render the top frequently-changed Python files from Git history."""
    slug = repo_result.repository.slug
    path = repo_result.local_path.resolve()
    cached = st.session_state.get("hotspots_result")
    if (
        cached is not None
        and cached.get("slug") == slug
        and cached.get("path") == path
    ):
        result = cached["result"]
    else:
        with st.spinner("Analyzing Git history for frequently changed files..."):
            result = get_hotspot_analyzer().analyze(repo_result.local_path)
        st.session_state["hotspots_result"] = {
            "slug": slug,
            "path": path,
            "result": result,
        }

    if not result.hotspots:
        st.info(result.note or "No hotspot data available.")
        return

    top = result.hotspots[:5]
    st.markdown("**Frequently changed files**")
    st.caption(
        f"Based on {result.commits_scanned} recent commits. Most changed: "
        f"`{top[0].file_path}` ({top[0].commit_count} commits). Files that "
        "change often may deserve extra review and testing — but high churn "
        "does not automatically mean poor quality."
    )

    fig = go.Figure(
        go.Bar(
            x=[item.commit_count for item in reversed(top)],
            y=[item.file_path for item in reversed(top)],
            orientation="h",
            marker_color=[
                "#ef4444" if item is top[0] else "#3b82f6" for item in reversed(top)
            ],
        )
    )
    fig.update_layout(
        title="Commit frequency (top 5)",
        xaxis_title="Commits",
        yaxis_title="File",
        height=260,
        margin={"l": 10, "r": 20, "t": 40, "b": 30},
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("File paths"):
        for item in top:
            st.code(
                f"{item.file_path}  ({item.commit_count} commits, "
                f"last: {item.last_commit_date or '—'})",
                language="text",
            )
