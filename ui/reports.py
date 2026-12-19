"""Reports & Export page: Markdown report generation and download."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    ChangeImpactReport,
    CodeIntelligenceService,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
    RepositoryIntelligenceError,
    build_markdown_report,
)

from ui.common import get_hotspot_analyzer, get_or_run_analysis, page_header


def render_reports(
    code_service: CodeIntelligenceService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render the consolidated report export section."""
    page_header(
        "Reports & Export",
        "Download a Markdown summary of repository statistics, hotspots, "
        "and the latest change impact analysis.",
    )
    try:
        analysis = get_or_run_analysis(code_service, repo_result)
    except RepositoryIntelligenceError as exc:
        st.error(f"Code analysis failed: {exc}")
        return

    report_md = _build_report(repo_result, analysis)
    st.download_button(
        "Download Markdown Report",
        data=report_md,
        file_name=f"{repo_result.repository.slug}-report.md",
        mime="text/markdown",
        type="primary",
    )
    with st.expander("Preview Report"):
        st.markdown(report_md)


def _build_report(
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
) -> str:
    """Assemble repository stats, hotspots, and impact results into Markdown."""
    with st.spinner("Collecting analysis results for report..."):
        hotspot_result = get_hotspot_analyzer().analyze(repo_result.local_path)
    impact_report: ChangeImpactReport | None = st.session_state.get("impact_report")
    return build_markdown_report(
        ingestion=repo_result,
        analysis=analysis,
        hotspots=hotspot_result.hotspots,
        impact_report=impact_report,
    )
