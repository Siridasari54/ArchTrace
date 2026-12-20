"""Reports & Export page: Markdown report generation and download."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st

from repository_intelligence import (
    ChangeImpactReport,
    CodeIntelligenceService,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
    RepositoryIntelligenceError,
    build_markdown_report,
)

from ui.common import get_hotspot_analyzer, get_or_run_analysis
from ui.theme import render_coverage_strip, render_page_header


def render_reports(
    code_service: CodeIntelligenceService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render the consolidated report export section."""
    render_page_header(
        "Reports & Export",
        "Download a Markdown snapshot of AST coverage, hotspots, and latest change impact analysis.",
        right_badge="Export",
    )
    try:
        analysis = get_or_run_analysis(code_service, repo_result)
    except RepositoryIntelligenceError as exc:
        st.error(f"Code analysis failed: {exc}")
        return

    render_coverage_strip(
        repo_result.coverage,
        syntax_errors=analysis.stats.syntax_error_files,
        empty_files=analysis.stats.empty_files,
    )

    report_md = _build_report(repo_result, analysis)
    st.download_button(
        "Download Markdown Report",
        data=report_md,
        file_name=f"{repo_result.repository.slug}-report.md",
        mime="text/markdown",
        type="primary",
    )
    with st.expander("Preview Report", expanded=True):
        st.markdown(report_md)

    _render_evaluation_results()


def _render_evaluation_results() -> None:
    """Show the most recent evaluation reports produced by `python -m evaluation`."""
    st.divider()
    st.subheader("Agent evaluation results")
    st.caption(
        "Scores from the fixed evaluation dataset (heuristic: correctness, "
        "citation validity, evidence support, honesty, latency). Run "
        "`python -m evaluation --repo <path> --output eval_report.md` to "
        "produce a new report."
    )
    reports = _find_eval_reports()
    if not reports:
        st.info("No evaluation reports found yet.")
        return
    for path in reports:
        modified = datetime.fromtimestamp(path.stat().st_mtime).strftime(
            "%Y-%m-%d %H:%M"
        )
        with st.expander(f"{path.name} (modified {modified})"):
            try:
                st.markdown(path.read_text(encoding="utf-8"))
            except OSError as exc:
                st.error(f"Could not read {path.name}: {exc}")


def _find_eval_reports(limit: int = 3) -> list[Path]:
    """Return the newest eval_*.md / results reports under the project root."""
    root = Path.cwd()
    candidates = list(root.glob("eval_*.md"))
    results_dir = root / "evaluation" / "results"
    if results_dir.is_dir():
        candidates.extend(results_dir.glob("*.md"))
    candidates = [p for p in candidates if p.is_file()]
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[:limit]


def _build_report(
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
) -> str:
    """Assemble repository stats, cached hotspots, and impact results into Markdown."""
    slug = repo_result.repository.slug
    path = repo_result.local_path.resolve()
    cached = st.session_state.get("hotspots_result")
    if cached is not None and cached.get("slug") == slug and cached.get("path") == path:
        hotspot_result = cached["result"]
    else:
        with st.spinner("Collecting Git hotspots for report..."):
            hotspot_result = get_hotspot_analyzer().analyze(
                repo_result.local_path, deepen=False
            )
        st.session_state["hotspots_result"] = {
            "slug": slug,
            "path": path,
            "result": hotspot_result,
        }
    impact_report: ChangeImpactReport | None = st.session_state.get("impact_report")
    return build_markdown_report(
        ingestion=repo_result,
        analysis=analysis,
        hotspots=hotspot_result.hotspots,
        impact_report=impact_report,
    )
