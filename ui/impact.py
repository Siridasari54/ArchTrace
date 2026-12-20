"""Change Impact Analysis page: PR/diff-first commit, unified diff, and manual simulation."""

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
from repository_intelligence.impact.git_diff import list_git_commits

from ui.common import get_or_build_graphs
from ui.impact_manual import render_manual_mode
from ui.impact_report import render_impact_report
from ui.insights import render_hotspots_panel
from ui.theme import render_page_header


def render_change_impact(
    repo_service: RepositoryService,
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    impact_service: ChangeImpactService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render PR/diff-first change impact analysis plus Git hotspot context."""
    render_page_header(
        "Change Impact",
        "PR/diff-first blast-radius analysis: breaking signatures, callers, affected tests, and risk.",
        right_badge="PR & Diff First",
    )

    analyze_tab, hotspots_tab = st.tabs(
        ["PR / Diff Impact", "Frequently Changed Files"]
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
    """Render diff-first mode selector (Git Ref/Commit, Unified Diff, Manual)."""
    analysis, file_graph, call_graph, _ = get_or_build_graphs(
        code_service, dep_service, repo_result
    )

    mode = st.radio(
        "Analysis Mode",
        options=[
            "Git Diff Analysis",
            "Paste PR / Unified Diff",
            "Manual File / Function Impact",
        ],
        horizontal=True,
        key="impact_analysis_mode",
    )
    use_groq = st.checkbox(
        "Include optional Groq AI brief (requires GROQ_API_KEY)",
        value=False,
        key="impact_use_groq",
    )

    if mode == "Git Diff Analysis":
        commits = list_git_commits(repo_result.local_path, limit=15)
        base_ref: str | None = None
        head_ref: str | None = None
        if len(commits) >= 2:
            labels = {
                f"{short} ({date}) — {subj[:55]}": sha
                for sha, short, date, subj in commits
            }
            label_list = list(labels)
            c1, c2 = st.columns(2)
            base_choice = c1.selectbox(
                "Base commit",
                options=["(auto: HEAD~1 or working tree)", *label_list],
                key="impact_base_commit",
            )
            head_choice = c2.selectbox(
                "Head commit",
                options=label_list,
                index=0,
                key="impact_head_commit",
            )
            if base_choice != "(auto: HEAD~1 or working tree)":
                base_ref = labels[base_choice]
                head_ref = labels[head_choice]
        else:
            st.caption(
                "Auto-detects uncommitted changes against HEAD, or compares HEAD~1 → HEAD when available."
            )
        if st.button("Analyze Git Changes", type="primary"):
            with st.spinner("Inspecting Git diff and computing change impact..."):
                report = impact_service.analyze_git_changes(
                    repo_result.local_path,
                    analysis,
                    file_graph,
                    call_graph,
                    base_ref=base_ref,
                    head_ref=head_ref,
                    include_ai_explanation=use_groq,
                )
            st.session_state["impact_report"] = report
    elif mode == "Paste PR / Unified Diff":
        st.caption(
            "Paste the output of `git diff` or a GitHub PR `.diff` patch. Applied in memory — never modifies local files."
        )
        diff_text = st.text_area(
            "Unified Diff",
            height=180,
            placeholder="diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,3 +1,4 @@\n...",
            key="impact_unified_diff_text",
        )
        if st.button("Analyze Unified Diff", type="primary"):
            with st.spinner("Parsing unified diff and computing impact..."):
                report = impact_service.analyze_unified_diff(
                    repo_result.local_path,
                    analysis,
                    file_graph,
                    call_graph,
                    diff_text=diff_text,
                    include_ai_explanation=use_groq,
                )
            st.session_state["impact_report"] = report
    else:
        render_manual_mode(
            repo_service,
            impact_service,
            repo_result,
            analysis,
            file_graph,
            call_graph,
            use_groq,
        )
