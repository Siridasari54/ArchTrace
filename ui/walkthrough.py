"""Execution Walkthrough panel: where execution starts and what it calls."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    RepositoryIngestionResult,
)
from repository_intelligence.analysis.walkthrough import (
    build_entry_point_walkthroughs,
)

from ui.common import get_or_build_graphs
from ui.entry_points import get_entry_point_report

_MAX_ENTRIES = 5
_MAX_PATHS_SHOWN = 5


def render_execution_walkthrough(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Trace callees from confirmed entry points into readable steps."""
    st.subheader("Execution Walkthrough")
    st.caption(
        "Where execution starts and the first functions it calls, traced "
        "from statically detected entry points. Each step is a function — "
        "open the file at the shown line to read it."
    )
    report = get_entry_point_report(code_service, repo_result)
    confirmed = report.confirmed[:_MAX_ENTRIES]
    if not confirmed:
        st.info(
            "No confirmed entry points to trace. If the repository uses a "
            "framework or script pattern this detector does not cover, no "
            "execution walkthrough is available."
        )
        return

    _, _, call_graph, _ = get_or_build_graphs(
        code_service, dep_service, repo_result
    )
    with st.spinner("Tracing execution paths from entry points..."):
        walkthroughs = build_entry_point_walkthroughs(
            confirmed, call_graph, max_depth=3, max_paths=8
        )

    any_shown = False
    for wt in walkthroughs:
        if not wt.paths:
            continue
        any_shown = True
        with st.expander(
            f"{wt.entry.file_path}:{wt.entry.line_number} — "
            f"{wt.entry.name} ({wt.entry.kind})",
            expanded=not any_shown,
        ):
            if wt.entry.detail:
                st.caption(wt.entry.detail)
            for index, path in enumerate(wt.paths[:_MAX_PATHS_SHOWN], 1):
                steps_md = " → ".join(
                    f"`{step.name}` ({step.file_path}:{step.line_number})"
                    for step in path
                )
                st.markdown(f"{index}. {steps_md}")
            if len(wt.paths) > _MAX_PATHS_SHOWN:
                st.caption(
                    f"Showing {_MAX_PATHS_SHOWN} of {len(wt.paths)} traced "
                    "paths — narrow the repository or pick a specific "
                    "function in Project Architecture for deeper tracing."
                )

    if not any_shown:
        st.info(
            "Entry points were detected, but no internal function calls "
            "could be traced from them — they may be invoked directly by a "
            "framework or the Python runtime."
        )
