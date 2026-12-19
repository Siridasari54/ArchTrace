"""Change Impact Analysis page: Git diff and manual impact workflows."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    ChangeImpactReport,
    ChangeImpactService,
    CodeIntelligenceService,
    DependencyService,
    RepositoryIngestionResult,
    RepositoryService,
)

from ui.common import get_or_build_graphs, page_header
from ui.impact_manual import render_manual_mode
from ui.impact_report import render_impact_report
from ui.insights import render_hotspots_panel


def render_change_impact(
    repo_service: RepositoryService,
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    impact_service: ChangeImpactService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render change impact analysis plus frequently-changed-file context."""
    page_header(
        "Change Impact Analysis",
        "Understand what a code change could affect before you make it.",
    )

    analyze_tab, hotspots_tab = st.tabs(
        ["Analyze Changes", "Frequently Changed Files"]
    )
    with hotspots_tab:
        render_hotspots_panel(repo_result)

    with analyze_tab:
        _render_analysis_controls(
            repo_service,
            code_service,
            dep_service,
            impact_service,
            repo_result,
        )
        report: ChangeImpactReport | None = st.session_state.get("impact_report")
        if report is not None:
            st.divider()
            render_impact_report(report)


def _render_analysis_controls(
    repo_service: RepositoryService,
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    impact_service: ChangeImpactService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render the mode selector and run the selected impact analysis."""
    analysis, file_graph, call_graph, _ = get_or_build_graphs(
        code_service, dep_service, repo_result
    )

    mode = st.radio(
        "Analysis Mode",
        options=["Git Diff Analysis", "Manual File / Function Impact"],
        horizontal=True,
        key="impact_analysis_mode",
    )
    st.caption(
        "**Git Diff Analysis** compares your uncommitted working-tree changes "
        "against the last commit (HEAD); if the tree is clean, it compares the "
        "latest commit against the previous one. "
        "**Manual File / Function Impact** lets you pick a file and functions "
        "yourself, optionally pasting a baseline and modified version to compare."
    )
    use_groq = st.checkbox(
        "Generate Groq AI Explanation (requires GROQ_API_KEY)",
        value=False,
        key="impact_use_groq",
    )

    if mode == "Git Diff Analysis":
        if st.button("Analyze Git Changes", type="primary"):
            with st.spinner("Inspecting Git diff and computing change impact..."):
                report = impact_service.analyze_git_changes(
                    repo_result.local_path,
                    analysis,
                    file_graph,
                    call_graph,
                    include_ai_explanation=use_groq,
                )
            st.session_state["impact_report"] = report
    else:
        render_manual_mode(
            repo_service, impact_service, repo_result, analysis,
            file_graph, call_graph, use_groq,
        )
