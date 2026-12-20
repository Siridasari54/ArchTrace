"""Feature Understanding page: user-facing capabilities explained end-to-end."""

from __future__ import annotations

import re

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    ProjectExplainerService,
    RepositoryIngestionResult,
)
from repository_intelligence.analysis.user_features import (
    FeatureEvidence,
    discover_user_features,
)

from ui.common import (
    get_or_build_graphs,
    open_in_code_explorer,
)
from ui.entry_points import get_entry_point_report
from ui.explainer import run_cached_generation
from ui.theme import badge_html

_MAX_FEATURES = 8
_MAX_SOURCE_BUTTONS = 4

_KIND_LABEL = {
    "route_handler": "API route",
    "langgraph_workflow": "AI workflow",
    "streamlit_app": "Interactive UI",
    "framework_app": "Web app",
    "wsgi_app": "Web app",
    "asgi_app": "Web app",
    "cli_command": "CLI",
    "django_management": "CLI",
    "script_main": "Script",
}

_EXECUTION_RE = re.compile(r"^\**\s*Execution:?\**\s*:?\s*(.+)$", re.IGNORECASE)


def _get_feature_bundle(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
) -> tuple[object, tuple[FeatureEvidence, ...]]:
    """Discover user-facing features once per connected repository."""
    analysis, _, call_graph, call_sites = get_or_build_graphs(
        code_service, dep_service, repo_result
    )
    slug = repo_result.repository.slug
    cached = st.session_state.get("feature_bundle")
    if (
        cached is not None
        and cached.get("slug") == slug
        and cached.get("path") == repo_result.local_path.resolve()
    ):
        return analysis, cached["features"]

    with st.spinner("Discovering user-facing features..."):
        entry_report = get_entry_point_report(code_service, repo_result)
        features = discover_user_features(
            repo_result,
            analysis,
            call_graph=call_graph,
            call_sites=call_sites,
            entry_report=entry_report,
        )
    st.session_state["feature_bundle"] = {
        "slug": slug,
        "path": repo_result.local_path.resolve(),
        "features": features,
    }
    return analysis, features


def render_feature_understanding(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    explainer_service: ProjectExplainerService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render capability cards with evidence-backed explanations."""
    analysis, features = _get_feature_bundle(code_service, dep_service, repo_result)
    if not features:
        st.info(
            "No user-facing features could be identified statically. This "
            "repository may be a library — use **Code Explorer** or "
            "**Ask ArchTrace** to investigate it."
        )
        return

    _, _, call_graph, call_sites = get_or_build_graphs(
        code_service, dep_service, repo_result
    )
    entry_report = get_entry_point_report(code_service, repo_result)

    def _generate(force: bool):
        return explainer_service.explain_user_features(
            repo_result,
            analysis,
            call_graph=call_graph,
            call_sites=call_sites,
            entry_report=entry_report,
            force_refresh=force,
        )

    result = run_cached_generation(
        "feature_understanding",
        "features_force_refresh",
        repo_result.repository.slug,
        spinner_text="Explaining application features...",
        generate=_generate,
    )

    sections = _split_sections(result.markdown) if result.markdown else []
    if result.error:
        if "GROQ_API_KEY" in result.error:
            st.info(
                "Configure `GROQ_API_KEY` in `.env` for AI-written feature "
                "explanations. A static summary is shown below instead."
            )
        else:
            st.error(result.error)
        _render_static_fallback(features)
        return
    if not sections:
        st.warning("The model returned an empty feature explanation.")
        _render_static_fallback(features)
        return

    # Pair LLM sections with discovered features positionally; the prompt
    # requires one section per feature in evidence order.
    for idx, feature in enumerate(features):
        title, body = (
            sections[idx]
            if idx < len(sections)
            else (feature.title_hint, "")
        )
        _render_feature_card(idx, feature, title, body)

    if st.button("Regenerate feature explanations", key="features_regen"):
        st.session_state["feature_understanding"]["result"] = None
        st.session_state["features_force_refresh"] = True
        st.rerun()


def _split_sections(markdown: str) -> list[tuple[str, str]]:
    """Split feature-explanation markdown on '## ' headings."""
    sections: list[tuple[str, str]] = []
    title, lines = "", []
    for line in markdown.splitlines():
        if line.startswith("## "):
            if lines or title:
                sections.append((title, "\n".join(lines).strip()))
            title, lines = line[3:].strip(), []
        else:
            lines.append(line)
    if lines or title:
        sections.append((title, "\n".join(lines).strip()))
    return sections


def _extract_execution(body: str) -> tuple[str | None, str]:
    """Pull the 'Execution: A → B → C' line out of a section body."""
    chain: str | None = None
    kept: list[str] = []
    for line in body.splitlines():
        match = _EXECUTION_RE.match(line.strip())
        if match and chain is None:
            candidate = match.group(1).strip().strip("`").strip()
            if candidate.strip(":").strip():
                chain = candidate
            continue
        kept.append(line)
    return chain, "\n".join(kept).strip()


def _kind_badges(feature: FeatureEvidence) -> str:
    labels = []
    for kind in feature.entry_kinds:
        label = _KIND_LABEL.get(kind, kind.replace("_", " "))
        if label not in labels:
            labels.append(label)
    conf = "Confirmed" if feature.confidence == "confirmed" else "Best-effort"
    tone = "ok" if feature.confidence == "confirmed" else "warn"
    badges = "".join(badge_html(lbl, "info") for lbl in labels[:3])
    badges += badge_html(conf, tone)
    return badges


def _render_feature_card(
    idx: int,
    feature: FeatureEvidence,
    title: str,
    body: str,
) -> None:
    """Render one feature as a card; expanding it shows the detail view."""
    chain, rest = _extract_execution(body)
    with st.expander(title or feature.title_hint, expanded=idx == 0):
        st.markdown(_kind_badges(feature), unsafe_allow_html=True)
        if chain:
            st.markdown(
                f'<div class="at-step-chain">{chain}</div>',
                unsafe_allow_html=True,
            )
        if rest:
            st.markdown(rest)
        elif feature.steps:
            st.caption("Traced steps (static analysis):")
            st.markdown(
                f'<div class="at-step-chain">{" → ".join(feature.steps[:8])}</div>',
                unsafe_allow_html=True,
            )

        _render_source_links(idx, feature)


def _render_source_links(idx: int, feature: FeatureEvidence) -> None:
    """Buttons to jump from a feature to its implementing source files."""
    if not feature.files:
        return
    st.markdown("**Source files:**")
    cols = st.columns(min(len(feature.files), _MAX_SOURCE_BUTTONS))
    for col, path in zip(cols, feature.files[:_MAX_SOURCE_BUTTONS]):
        label = path if len(path) <= 28 else "…" + path[-27:]
        if col.button(
            label,
            key=f"feat_src_{idx}_{path}",
            help=path,
        ):
            open_in_code_explorer(path)
    if len(feature.files) > _MAX_SOURCE_BUTTONS:
        st.caption(f"+ {len(feature.files) - _MAX_SOURCE_BUTTONS} more files")


def _render_static_fallback(features: tuple[FeatureEvidence, ...]) -> None:
    """Deterministic feature cards when the AI explanation is unavailable."""
    for idx, feature in enumerate(features):
        with st.expander(feature.title_hint, expanded=idx == 0):
            st.markdown(_kind_badges(feature), unsafe_allow_html=True)
            if feature.entry_points:
                st.markdown("**Entry points:**")
                for ep in feature.entry_points[:6]:
                    st.markdown(f"- `{ep}`")
            if feature.steps:
                st.markdown("**Traced execution steps:**")
                st.markdown(
                    f'<div class="at-step-chain">{" → ".join(feature.steps[:10])}</div>',
                    unsafe_allow_html=True,
                )
            if feature.external_calls or feature.storage_calls:
                st.markdown("**Integrations detected:**")
                for call in (*feature.external_calls, *feature.storage_calls):
                    st.markdown(f"- `{call}`")
            _render_source_links(idx, feature)
