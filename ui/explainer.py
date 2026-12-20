"""Project Guide subsection (AI, repository-grounded)."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    ProjectExplainerService,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)
from repository_intelligence.explainer.models import ProjectExplanation

from ui.common import get_or_build_graphs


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
    """Render the full explanation markdown or a graceful hint."""
    if result.error:
        if "GROQ_API_KEY" in result.error:
            st.info(
                "Configure `GROQ_API_KEY` in `.env` to generate the AI Project Guide. "
                "The deterministic snapshot, coverage, search, tracing, and impact tools "
                "on the other pages all work without an API key."
            )
        else:
            st.error(result.error)
            st.caption("Check your Groq configuration or rate limits, then click Regenerate guide.")
        return
    if not result.markdown.strip():
        st.warning("The model returned an empty explanation.")
        return
    st.markdown(result.markdown)


def render_project_guide(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    explainer_service: ProjectExplainerService,
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
) -> None:
    """Generate (once per repository state) and render the Project Guide."""
    st.subheader("Project Guide")
    slug = repo_result.repository.slug

    def _generate(force: bool) -> ProjectExplanation:
        _, file_graph, call_graph, _ = get_or_build_graphs(
            code_service, dep_service, repo_result
        )
        return explainer_service.explain_guide(
            repo_result,
            analysis,
            file_graph=file_graph,
            call_graph=call_graph,
            force_refresh=force,
        )

    result = run_cached_generation(
        "project_guide",
        "guide_force_refresh",
        slug,
        spinner_text="Generating project guide...",
        generate=_generate,
    )
    render_explanation_result(result)
    if st.button("Regenerate guide", key="guide_regen"):
        st.session_state["project_guide"]["result"] = None
        st.session_state["guide_force_refresh"] = True
        st.rerun()
