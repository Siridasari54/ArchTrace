"""RepoMind: Streamlit dashboard for repository understanding, AI Q&A, and change impact."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import RepositoryIngestionResult

from ui.agent_chat import render_agent_chat
from ui.architecture import render_project_architecture
from ui.common import connect_repository, page_header
from ui.dashboard import render_dashboard
from ui.impact import render_change_impact
from ui.reports import render_reports
from ui.services import (
    get_change_impact_service,
    get_code_intelligence_service,
    get_dependency_service,
    get_investigation_agent,
    get_project_explainer_service,
    get_repository_service,
)

NAVIGATION_SECTIONS = (
    "Dashboard",
    "Project Architecture",
    "Ask RepoMind",
    "Change Impact Analysis",
    "Reports",
)


def render_sidebar() -> str:
    """Render sidebar repository connection controls and navigation."""
    with st.sidebar:
        st.title("RepoMind")
        st.caption("Repository Intelligence & Change Impact Analysis")
        st.divider()

        with st.form("connect_repository_form"):
            repo_url = st.text_input(
                "GitHub Repository URL",
                value=st.session_state.get("connected_url", ""),
                placeholder="https://github.com/owner/repository",
            )
            reuse_existing = st.checkbox(
                "Reuse existing local clone",
                value=True,
                help="Load an already-cloned repository instead of re-cloning.",
            )
            submitted = st.form_submit_button(
                "Connect Repository",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            connect_repository(
                get_repository_service(),
                repo_url,
                reuse_existing=reuse_existing,
            )

        st.divider()
        result: RepositoryIngestionResult | None = st.session_state.get(
            "ingestion_result"
        )
        if result is not None:
            st.caption(
                f"Connected: `{result.repository.owner}/{result.repository.name}`"
            )
        selected_section = st.radio("Navigation", options=NAVIGATION_SECTIONS)
        return selected_section


def route_section(selected_section: str, result: RepositoryIngestionResult) -> None:
    """Dispatch the selected navigation section to its page renderer."""
    code_service = get_code_intelligence_service()
    dep_service = get_dependency_service()

    if selected_section == "Dashboard":
        render_dashboard(
            code_service,
            dep_service,
            get_project_explainer_service(),
            result,
        )
    elif selected_section == "Project Architecture":
        render_project_architecture(
            get_repository_service(), code_service, dep_service, result
        )
    elif selected_section == "Ask RepoMind":
        render_agent_chat(
            code_service,
            dep_service,
            get_investigation_agent(),
            result,
        )
    elif selected_section == "Change Impact Analysis":
        render_change_impact(
            get_repository_service(),
            code_service,
            dep_service,
            get_change_impact_service(),
            result,
        )
    elif selected_section == "Reports":
        render_reports(code_service, result)


def main() -> None:
    """Run the RepoMind Streamlit application."""
    st.set_page_config(
        page_title="RepoMind",
        page_icon="🧭",
        layout="wide",
    )

    selected_section = render_sidebar()

    result: RepositoryIngestionResult | None = st.session_state.get("ingestion_result")
    if result is None:
        page_header("RepoMind", "Repository Intelligence & Change Impact Analysis")
        st.info(
            "Enter a public GitHub HTTPS URL in the sidebar and click "
            "**Connect Repository** to explore what the project does, how it "
            "is organized, ask questions about the code, and analyze change "
            "impact."
        )
        return

    route_section(selected_section, result)


if __name__ == "__main__":
    main()
