"""Manual file/function impact selection for the Change Impact page."""

from __future__ import annotations

import networkx as nx
import streamlit as st

from repository_intelligence import (
    ChangeImpactService,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
    RepositoryIntelligenceError,
    RepositoryService,
)


def render_manual_mode(
    repo_service: RepositoryService,
    impact_service: ChangeImpactService,
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
    file_graph: nx.DiGraph,
    call_graph: nx.DiGraph,
    use_groq: bool,
) -> None:
    """Render manual file/function selection and optional source comparison."""
    if not repo_result.file_paths:
        st.info("No Python files available to analyze.")
        return

    selected_file = st.selectbox(
        "Select changed file",
        options=repo_result.file_paths,
        key="impact_manual_file",
    )
    file_functions = _functions_in_file(analysis, selected_file)

    selected_funcs = st.multiselect(
        "Select changed functions/methods (leave empty for all in file)",
        options=file_functions,
        key="impact_manual_functions",
    )

    baseline_src, modified_src = _render_source_compare(
        repo_service, repo_result, selected_file
    )

    if st.button("Analyze Impact", type="primary"):
        with st.spinner("Computing direct, indirect, and breaking-change impact..."):
            report = impact_service.analyze_manual_selection(
                repo_result.local_path,
                analysis,
                file_graph,
                call_graph,
                file_path=selected_file,
                function_qnames=selected_funcs or None,
                baseline_source_code=baseline_src,
                modified_source_code=modified_src,
                include_ai_explanation=use_groq,
            )
        st.session_state["impact_report"] = report


def _functions_in_file(
    analysis: RepositoryAnalysisResult, file_path: str
) -> list[str]:
    """Return function and method qualified names defined in a file."""
    names: list[str] = []
    for parsed in analysis.files:
        if parsed.file_path != file_path:
            continue
        names.extend(fn.name for fn in parsed.functions)
        for cls in parsed.classes:
            names.extend(f"{cls.name}.{m.name}" for m in cls.methods)
    return names


def _render_source_compare(
    repo_service: RepositoryService,
    repo_result: RepositoryIngestionResult,
    selected_file: str,
) -> tuple[str | None, str | None]:
    """Optional custom baseline vs modified source text areas."""
    baseline_src: str | None = None
    modified_src: str | None = None
    with st.expander("Optional: Compare Custom Baseline vs Modified Source"):
        try:
            current_text = repo_service.read_file(
                repo_result.local_path, selected_file
            ).content
        except RepositoryIntelligenceError:
            current_text = ""
        compare_custom = st.checkbox(
            "Compare custom baseline/modified Python code",
            value=False,
            key="impact_custom_compare",
        )
        if compare_custom:
            col1, col2 = st.columns(2)
            baseline_src = col1.text_area(
                "Baseline Source", value=current_text, height=200
            )
            modified_src = col2.text_area(
                "Modified Source", value=current_text, height=200
            )
    return baseline_src, modified_src
