"""Entry-point detection cache shared by the Execution Walkthrough."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    RepositoryIngestionResult,
)
from repository_intelligence.analysis.entry_points import detect_entry_points


def get_entry_point_report(
    code_service: CodeIntelligenceService,
    repo_result: RepositoryIngestionResult,
):
    """Return the session-cached entry-point report for the active repo."""
    slug = repo_result.repository.slug
    cached = st.session_state.get("entry_points_report")
    if cached is None or cached.get("slug") != slug:
        with st.spinner("Detecting entry points..."):
            report = detect_entry_points(
                repo_result, settings=code_service.settings
            )
        st.session_state["entry_points_report"] = {
            "slug": slug,
            "report": report,
        }
        cached = st.session_state["entry_points_report"]
    return cached["report"]
