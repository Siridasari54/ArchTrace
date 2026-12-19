"""Project Explainer & Onboarding Guide subsections (AI, repository-grounded)."""

from __future__ import annotations

import networkx as nx
import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    ProjectExplainerService,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)
from repository_intelligence.explainer.models import ProjectExplanation

from ui.common import get_or_run_analysis


def run_cached_generation(
    state_key: str,
    force_key: str,
    slug: str,
    *,
    spinner_text: str,
    generate,
) -> ProjectExplanation:
    """Return a session-cached AI result, generating once per repo state."""
    cached = st.session_state.get(state_key)
    if cached is None or cached.get("slug") != slug:
        st.session_state[state_key] = {"slug": slug, "result": None}
        cached = st.session_state[state_key]

    result: ProjectExplanation | None = cached.get("result")
    if result is None:
        force_refresh = bool(st.session_state.pop(force_key, False))
        try:
            with st.spinner(spinner_text):
                result = generate(force_refresh)
        except Exception as exc:  # noqa: BLE001 - keep the page usable
            result = ProjectExplanation(error=f"Generation failed: {exc}")
        cached["result"] = result
    return result


def render_explanation_result(result: ProjectExplanation) -> None:
    """Render the explanation markdown sections or a graceful error."""
    if result.error:
        st.error(result.error)
        st.caption(
            "The explanation could not be generated. Check that GROQ_API_KEY "
            "is configured, then use Regenerate."
        )
        return
    sections = split_markdown_sections(result.markdown)
    if not sections:
        st.warning("The model returned an empty explanation.")
        return
    for title, body in sections:
        with st.expander(title, expanded=len(sections) <= 2):
            st.markdown(body)


def split_markdown_sections(markdown: str) -> list[tuple[str, str]]:
    """Split Markdown into (heading, body) pairs on '## ' boundaries."""
    sections: list[tuple[str, str]] = []
    current_title = ""
    current_lines: list[str] = []
    for line in markdown.splitlines():
        if line.startswith("## "):
            if current_lines or current_title:
                sections.append((current_title or "Overview", "\n".join(current_lines).strip()))
            current_title = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines or current_title:
        sections.append((current_title or "Overview", "\n".join(current_lines).strip()))
    return sections


def get_cached_file_graph(
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
) -> nx.DiGraph | None:
    """Return the cached file dependency graph or build it once."""
    slug = repo_result.repository.slug
    bundle = st.session_state.get("dependency_bundle")
    if (
        bundle is not None
        and bundle.get("slug") == slug
        and bundle.get("path") == repo_result.local_path.resolve()
    ):
        return bundle["file_graph"]
    graph = st.session_state.get("explainer_file_graph")
    if graph is None or st.session_state.get("explainer_file_graph_slug") != slug:
        analysis = st.session_state.get("analysis_result")
        if analysis is None or analysis.repository_slug != slug:
            return None
        graph = dep_service.build_file_dependency_graph(analysis)
        st.session_state["explainer_file_graph"] = graph
        st.session_state["explainer_file_graph_slug"] = slug
    return graph


def render_project_explainer(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    explainer_service: ProjectExplainerService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Generate (once per repository state) and render the project explanation."""
    st.subheader("Project Explainer")
    st.caption(
        "An AI-generated overview grounded in this repository's files, "
        "imports, documentation, and dependency analysis."
    )
    slug = repo_result.repository.slug
    result = run_cached_generation(
        "project_explanation",
        "explainer_force_refresh",
        slug,
        spinner_text="Generating project explanation...",
        generate=lambda force: explainer_service.explain_project(
            repo_result,
            get_or_run_analysis(code_service, repo_result),
            file_graph=get_cached_file_graph(dep_service, repo_result),
            force_refresh=force,
        ),
    )
    render_explanation_result(result)
    if st.button("Regenerate explanation", key="explainer_regen"):
        st.session_state["project_explanation"]["result"] = None
        st.session_state["explainer_force_refresh"] = True
        st.rerun()


def render_onboarding_guide(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    explainer_service: ProjectExplainerService,
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
) -> None:
    """Generate (once per repository state) and render the onboarding guide."""
    st.subheader("Onboarding Guide")
    st.caption(
        "Where to start reading this repository, in what order, and which "
        "functions matter — grounded in detected entry points and analysis."
    )
    slug = repo_result.repository.slug
    result = run_cached_generation(
        "onboarding_guide",
        "guide_force_refresh",
        slug,
        spinner_text="Generating onboarding guide...",
        generate=lambda force: explainer_service.explain_onboarding(
            repo_result,
            analysis,
            file_graph=get_cached_file_graph(dep_service, repo_result),
            force_refresh=force,
        ),
    )
    render_explanation_result(result)
    if st.button("Regenerate guide", key="guide_regen"):
        st.session_state["onboarding_guide"]["result"] = None
        st.session_state["guide_force_refresh"] = True
        st.rerun()
