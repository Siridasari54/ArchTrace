"""ArchTrace: Streamlit dashboard for repository understanding, AI Q&A, and change impact."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import RepositoryIngestionResult

from ui.agent_chat import render_agent_chat
from ui.code_explorer import render_code_explorer
from ui.common import connect_repository, page_header
from ui.execution_flow import render_execution_flow
from ui.feature_explorer import render_feature_explorer
from ui.impact import render_change_impact
from ui.overview import render_overview
from ui.parts import render_project_parts_page
from ui.reports import render_reports
from ui.theme import badge_html, inject_theme, render_page_header
from ui.services import (
    get_change_impact_service,
    get_code_intelligence_service,
    get_dependency_service,
    get_investigation_agent,
    get_project_explainer_service,
    get_repository_service,
)

# (page name, icon) — the developer journey through a connected repository.
NAVIGATION_PAGES = (
    ("Overview", "🏠"),
    ("Project Parts", "🧩"),
    ("Feature Understanding", "✨"),
    ("Code Explorer", "📄"),
    ("Execution Flow", "🔀"),
    ("Ask ArchTrace", "💬"),
    ("Change Impact", "⚠️"),
    ("Reports", "📊"),
)
NAVIGATION_SECTIONS = tuple(f"{icon}  {name}" for name, icon in NAVIGATION_PAGES)


def _page_name(label: str) -> str:
    """Map a navigation label back to its plain page name."""
    for name, icon in NAVIGATION_PAGES:
        if label == f"{icon}  {name}":
            return name
    return label


def render_sidebar() -> str:
    """Render sidebar repository connection controls and navigation."""
    with st.sidebar:
        st.markdown("### 🧭 ArchTrace")
        st.caption("Repository intelligence & change impact workbench")

        with st.form("connect_repository_form"):
            repo_url = st.text_input(
                "GitHub Repository URL",
                value=st.session_state.get("connected_url", ""),
                placeholder="https://github.com/owner/repository",
            )
            reuse_existing = st.checkbox(
                "Reuse local clone",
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
            cov = result.coverage
            cov_badge = (
                f"{cov.python_share_pct:.0f}% Py"
                if cov.total_files_scanned > 0
                else f"{result.total_files} Py"
            )
            st.markdown(
                f'<div class="at-repo-chip">'
                f'<b>{result.repository.owner}/{result.repository.name}</b><br/>'
                f'{badge_html(cov_badge, "info")}'
                f'<span style="color:#94a3b8">{result.total_files} Python files</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        selected = st.radio(
            "Workspace",
            options=NAVIGATION_SECTIONS,
            key="nav_section",
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Static AST analysis covers Python (`.py`). AI features use `GROQ_API_KEY` when set.")
        return _page_name(selected)


def route_section(selected_section: str, result: RepositoryIngestionResult) -> None:
    """Dispatch the selected navigation section to its page renderer."""
    code_service = get_code_intelligence_service()
    dep_service = get_dependency_service()

    if selected_section == "Overview":
        render_overview(
            code_service,
            dep_service,
            get_project_explainer_service(),
            result,
        )
    elif selected_section == "Project Parts":
        render_project_parts_page(
            code_service,
            dep_service,
            get_project_explainer_service(),
            result,
        )
    elif selected_section == "Feature Understanding":
        render_feature_explorer(
            code_service,
            dep_service,
            get_project_explainer_service(),
            result,
        )
    elif selected_section == "Code Explorer":
        render_code_explorer(
            get_repository_service(), code_service, dep_service, result
        )
    elif selected_section == "Execution Flow":
        render_execution_flow(code_service, dep_service, result)
    elif selected_section in ("Ask ArchTrace", "Ask RepoMind"):
        render_agent_chat(
            code_service,
            dep_service,
            get_investigation_agent(),
            result,
        )
    elif selected_section == "Change Impact":
        render_change_impact(
            get_repository_service(),
            code_service,
            dep_service,
            get_change_impact_service(),
            result,
        )
    elif selected_section == "Reports":
        render_reports(code_service, result)


def _render_welcome() -> None:
    """Render a clean onboarding landing screen before a repo is connected."""
    render_page_header(
        "ArchTrace",
        "Evidence-backed repository architecture, execution tracing, and PR change impact analysis.",
        right_badge="Python AST + Git",
    )
    st.info(
        "Enter a public GitHub HTTPS URL in the sidebar and click **Connect Repository** "
        "to analyze the codebase. Core architecture, search, tracing, and impact analysis "
        "work without an API key."
    )
    cols = st.columns(4)
    cards = (
        ("1. Understand", "Instant coverage breakdown, central modules, and entry points."),
        ("2. Trace Features", "FastAPI routes, LangGraph workflows, CLIs, and call chains."),
        ("3. Explore & Ask", "Ranked symbol search, source viewer, and cited Q&A agent."),
        ("4. Assess Impact", "PR/commit diff checks, breaking-signature alerts, and tests."),
    )
    for col, (title, body) in zip(cols, cards):
        col.markdown(
            f'<div class="at-card">'
            f'<div class="at-card-title">{title}</div>'
            f'<div class="at-card-meta">{body}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def main() -> None:
    """Run the ArchTrace Streamlit application."""
    st.set_page_config(
        page_title="ArchTrace — Repository Intelligence",
        page_icon="🧭",
        layout="wide",
    )
    inject_theme()

    selected_section = render_sidebar()

    result: RepositoryIngestionResult | None = st.session_state.get("ingestion_result")
    if result is None:
        _render_welcome()
        return

    route_section(selected_section, result)


if __name__ == "__main__":
    main()
