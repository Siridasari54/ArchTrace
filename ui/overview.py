"""Overview page: a single AI-generated Project Guide for the repository."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    ProjectExplainerService,
    RepositoryIngestionResult,
    RepositoryIntelligenceError,
)

from ui.common import get_or_run_analysis
from ui.explainer import render_project_guide


def render_overview(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    explainer_service: ProjectExplainerService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render only the Project Guide — a deep, source-grounded explanation."""
    try:
        analysis = get_or_run_analysis(code_service, repo_result)
    except RepositoryIntelligenceError as exc:
        st.error(f"Code analysis failed: {exc}")
        return

    render_project_guide(
        code_service,
        dep_service,
        explainer_service,
        repo_result,
        analysis,
    )
