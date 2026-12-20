"""Feature Understanding page: what users can do and how it works."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    ProjectExplainerService,
    RepositoryIngestionResult,
)

from ui.features import render_feature_understanding
from ui.theme import render_page_header


def render_feature_explorer(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    explainer_service: ProjectExplainerService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Explain the user-facing capabilities discovered in the repository."""
    render_page_header(
        "Feature Understanding",
        "What users can actually do with this application and how each "
        "capability is implemented, traced from source code.",
        right_badge="Capabilities",
    )
    render_feature_understanding(
        code_service, dep_service, explainer_service, repo_result
    )
