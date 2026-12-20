"""Shared Streamlit helpers: repository connection and analysis caches."""

from __future__ import annotations

import networkx as nx
import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    FunctionCallSite,
    RepositoryAlreadyExistsError,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
    RepositoryIntelligenceError,
    RepositoryService,
)
from repository_intelligence.insights.hotspots import GitHotspotAnalyzer


@st.cache_resource
def get_hotspot_analyzer() -> GitHotspotAnalyzer:
    """Return a shared GitHotspotAnalyzer for local Git history analysis."""
    return GitHotspotAnalyzer()


def connect_repository(
    service: RepositoryService,
    repo_url: str,
    *,
    reuse_existing: bool,
) -> None:
    """Validate and ingest a GitHub repository into session state."""
    try:
        with st.spinner("Validating and cloning repository..."):
            result = service.ingest_repository(
                repo_url,
                reuse_existing=reuse_existing,
            )
    except RepositoryAlreadyExistsError:
        st.warning(
            "This repository is already cloned locally. Enable "
            "'Reuse existing local clone' and connect again to load it."
        )
    except RepositoryIntelligenceError as exc:
        st.error(str(exc))
    else:
        st.session_state["ingestion_result"] = result
        st.session_state["connected_url"] = result.repository.normalized_url
        for key in (
            "analysis_result",
            "dependency_bundle",
            "agent_chat_history",
            "agent_chat_repo_slug",
            "impact_report",
            "explorer_file",
            "symbol_ref_cache",
            "project_guide",
            "explainer_file_graph",
            "explainer_file_graph_slug",
            "explainer_force_refresh",
            "guide_force_refresh",
            "entry_points_report",
            "symbol_explain_cache",
            "hotspots_result",
            "arch_bundle",
            "module_responsibilities",
            "modules_force_refresh",
            "feature_bundle",
            "feature_understanding",
            "features_force_refresh",
        ):
            st.session_state.pop(key, None)
        st.success(
            f"Connected {result.repository.owner}/{result.repository.name} "
            f"({result.total_files} Python files collected)."
        )


def get_or_run_analysis(
    code_service: CodeIntelligenceService,
    repo_result: RepositoryIngestionResult,
    *,
    force_refresh: bool = False,
) -> RepositoryAnalysisResult:
    """Return cached analysis for the active repository or run AST analysis."""
    cached: RepositoryAnalysisResult | None = st.session_state.get("analysis_result")
    target_path = repo_result.local_path.resolve()
    if (
        not force_refresh
        and cached is not None
        and cached.repository_slug == repo_result.repository.slug
        and cached.repo_path == target_path
    ):
        return cached

    with st.spinner("Analyzing Python AST structure and saving metadata..."):
        analysis = code_service.analyze_repository(
            repo_result.local_path,
            repository_slug=repo_result.repository.slug,
            force_refresh=force_refresh,
        )
    st.session_state["analysis_result"] = analysis
    st.session_state.pop("dependency_bundle", None)
    return analysis


def get_or_build_graphs(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
) -> tuple[RepositoryAnalysisResult, nx.DiGraph, nx.DiGraph, list[FunctionCallSite]]:
    """Build or retrieve cached Phase 3 file and call graphs for the active repo."""
    analysis = get_or_run_analysis(code_service, repo_result)
    cached = st.session_state.get("dependency_bundle")
    if (
        cached is not None
        and cached["slug"] == repo_result.repository.slug
        and cached["path"] == repo_result.local_path.resolve()
    ):
        return (
            analysis,
            cached["file_graph"],
            cached["call_graph"],
            cached["call_sites"],
        )

    with st.spinner("Building dependency and function call graphs..."):
        file_graph = dep_service.build_file_dependency_graph(analysis)
        call_graph, call_sites = dep_service.build_call_graph(
            repo_result.local_path, analysis
        )
    st.session_state["dependency_bundle"] = {
        "slug": repo_result.repository.slug,
        "path": repo_result.local_path.resolve(),
        "file_graph": file_graph,
        "call_graph": call_graph,
        "call_sites": call_sites,
    }
    return analysis, file_graph, call_graph, call_sites


def page_header(title: str, description: str) -> None:
    """Render a consistent page title and short description."""
    st.header(title)
    st.caption(description)


def open_in_code_explorer(file_path: str) -> None:
    """Jump to the Code Explorer page with a file pre-selected."""
    st.session_state["explorer_file"] = file_path
    # Must match the "Code Explorer" option label in app.NAVIGATION_SECTIONS.
    st.session_state["nav_section"] = "📄  Code Explorer"
    st.rerun()


def open_in_execution_flow(node_id: str | None = None) -> None:
    """Jump to the Execution Flow page, optionally pre-selecting a function."""
    if node_id:
        st.session_state["flow_target_fn"] = node_id
    st.session_state["nav_section"] = "🔀  Execution Flow"
    st.rerun()
