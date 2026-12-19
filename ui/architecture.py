"""Project Architecture page: organization, module relationships, execution flow."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    RepositoryIngestionResult,
    RepositoryService,
)

from ui.common import get_or_build_graphs, page_header
from ui.dep_flow_tab import render_flow_tab
from ui.explorer import render_repository_browser
from ui.insights import render_module_architecture


def render_project_architecture(
    repo_service: RepositoryService,
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Explain how the repository is organized and how parts connect."""
    page_header(
        "Project Architecture",
        "How this repository is organized, how its modules depend on each "
        "other, and how execution flows through the code.",
    )

    st.subheader("Folders & source files")
    st.caption("Browse the folder structure and read any Python file.")
    render_repository_browser(repo_service, repo_result)

    st.divider()
    st.subheader("How the modules connect")
    render_module_architecture(code_service, dep_service, repo_result)

    st.divider()
    st.subheader("How execution flows")
    st.caption(
        "Pick a function to see which functions call it, which functions it "
        "calls, and the paths execution can take through the code."
    )
    with st.expander("Trace a function's execution path (advanced)"):
        _, _, call_graph, _ = get_or_build_graphs(
            code_service, dep_service, repo_result
        )
        render_flow_tab(dep_service, call_graph)
