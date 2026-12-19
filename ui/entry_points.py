"""Entry Points panel: detected startup files, routes, and workflows."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    RepositoryIngestionResult,
)
from repository_intelligence.analysis.entry_points import (
    EntryPoint,
    detect_entry_points,
)


def render_entry_points(
    code_service: CodeIntelligenceService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Detect and display application entry points and route registrations."""
    st.subheader("Entry Points")
    st.caption(
        "Confirmed entry points come from explicit code patterns "
        "(`__main__` guards, framework app objects, route decorators, "
        "Django hooks, LangGraph workflows). Best-effort candidates are "
        "filename/import heuristics that need verification."
    )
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
    report = cached["report"]

    if not report.entries:
        st.info(
            "No entry points detected. The repository may be a library, or "
            "entry points may use patterns this detector does not cover."
        )
        return

    if report.confirmed:
        st.markdown("**Confirmed entry points**")
        _render_table(report.confirmed)
    if report.best_effort:
        with st.expander(f"Best-effort candidates ({len(report.best_effort)})"):
            st.caption("Heuristic guesses — verify before relying on them.")
            _render_table(report.best_effort)
    st.caption(
        "Functions registered as framework routes/handlers are invoked by the "
        "framework at runtime, so they may show few or no direct callers in "
        "static call-graph analysis."
    )


def _render_table(entries: tuple[EntryPoint, ...]) -> None:
    """Render entry points as a compact table."""
    st.dataframe(
        [
            {
                "Kind": e.kind,
                "Name": e.name,
                "Location": f"{e.file_path}:{e.line_number}",
                "Detail": e.detail,
            }
            for e in entries
        ],
        use_container_width=True,
        hide_index=True,
    )
