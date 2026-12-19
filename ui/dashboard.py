"""Dashboard page: a plain-language overview of the connected repository."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    ProjectExplainerService,
    RepositoryIngestionResult,
    RepositoryIntelligenceError,
)

from ui.common import get_or_run_analysis, page_header
from ui.explainer import render_project_guide
from ui.walkthrough import render_execution_walkthrough


def render_dashboard(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    explainer_service: ProjectExplainerService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render the repository overview: what it is and where to start."""
    repo = repo_result.repository
    page_header(
        "Dashboard",
        f"{repo.owner}/{repo.name} — a plain-language overview of what this "
        "project does and how to approach it.",
    )
    try:
        analysis = get_or_run_analysis(code_service, repo_result)
    except RepositoryIntelligenceError as exc:
        st.error(f"Code analysis failed: {exc}")
        return

    st.caption(
        f"{repo_result.total_files} Python files collected from the local clone."
    )
    st.divider()
    render_project_guide(
        code_service,
        dep_service,
        explainer_service,
        repo_result,
        analysis,
    )
    st.divider()
    render_execution_walkthrough(code_service, dep_service, repo_result)
