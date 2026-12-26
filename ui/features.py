"""Feature Understanding page: user-facing capabilities explained end-to-end."""

from __future__ import annotations

import json

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    ProjectExplainerService,
    RepositoryIngestionResult,
)
from repository_intelligence.analysis.user_features import (
    FeatureEvidence,
    feature_evidence_from_parts,
)

from ui.common import open_in_code_explorer
from ui.explainer import run_cached_generation
from ui.parts import _get_parts_bundle
from ui.theme import badge_html

_MAX_FEATURES = 24
_MAX_SOURCE_BUTTONS = 4

def _get_feature_bundle(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
) -> tuple[object, tuple[FeatureEvidence, ...], int, tuple[str, ...]]:
    """Project the shared Project Parts flows into capability evidence."""
    analysis, parts, _ = _get_parts_bundle(
        code_service, dep_service, repo_result, include_evidence=False
    )
    candidates = feature_evidence_from_parts(parts)
    return (
        analysis,
        candidates[:_MAX_FEATURES],
        max(0, len(candidates) - _MAX_FEATURES),
        parts.notes,
    )


def render_feature_understanding(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    explainer_service: ProjectExplainerService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render capability cards with evidence-backed explanations."""
    analysis, features, omitted, notes = _get_feature_bundle(
        code_service, dep_service, repo_result
    )
    if not features:
        st.info(
            "No application capabilities or entry-point utilities could be "
            "identified statically. This repository may be a library — use **Code Explorer** or "
            "**Ask ArchTrace** to investigate it."
        )
        return

    if omitted:
        st.info(
            f"Showing {len(features)} capabilities. {omitted} additional "
            "candidates were omitted by the display limit."
        )
    for note in notes:
        if "interactive region(s) were detected" in note:
            st.warning(note)

    def _generate(force: bool):
        return explainer_service.explain_user_features(
            repo_result,
            analysis,
            features=features,
            force_refresh=force,
        )

    result = run_cached_generation(
        "feature_understanding_v2",
        "features_force_refresh",
        repo_result.repository.slug,
        spinner_text="Explaining application features...",
        generate=_generate,
    )

    summaries: dict[str, str] = {}
    if result.error:
        if "GROQ_API_KEY" in result.error:
            st.info(
                "Configure `GROQ_API_KEY` in `.env` for evidence-selected "
                "feature summaries. Static evidence is shown below instead."
            )
        else:
            st.error(result.error)
    elif result.markdown:
        try:
            summaries = _feature_summaries(result.markdown, features)
        except (TypeError, ValueError):
            st.warning(
                "The generated response did not match the feature evidence. "
                "Showing static evidence instead."
            )

    active_statuses = {"active", "partially_active"}
    categories = (
        ("user-facing", "User-facing features"),
        ("api", "API capabilities"),
        ("utility", "Developer and operational utilities"),
        ("implementation", "Internal workflows"),
    )
    rendered = 0
    inactive: list[FeatureEvidence] = []
    for category, heading in categories:
        selected = [
            feature
            for feature in features
            if feature.category == category
            and (
                category == "utility"
                or feature.status in active_statuses
            )
        ]
        if not selected:
            continue
        st.subheader(heading)
        for feature in selected:
            _render_feature_card(
                rendered, feature, summaries.get(feature.feature_id)
            )
            rendered += 1
        inactive.extend(
            feature
            for feature in features
            if feature.category == category
            and category != "utility"
            and feature.status not in active_statuses
        )

    if inactive:
        st.subheader("Disabled, unreachable, or unverified implementations")
        for feature in inactive:
            _render_feature_card(
                rendered, feature, summaries.get(feature.feature_id)
            )
            rendered += 1

    if st.button("Regenerate feature explanations", key="features_regen"):
        st.session_state["feature_understanding_v2"]["result"] = None
        st.session_state["features_force_refresh"] = True
        st.rerun()


def _feature_summaries(
    response: str,
    features: tuple[FeatureEvidence, ...],
) -> dict[str, str]:
    """Map validated summary evidence by feature ID, never by position."""
    records = json.loads(response)
    if not isinstance(records, list):
        raise ValueError("Expected a JSON list of feature summaries.")
    by_id = {feature.feature_id: feature for feature in features}
    summaries: dict[str, str] = {}
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("Feature summary record must be an object.")
        feature_id = record.get("feature_id")
        summary = record.get("summary")
        if (
            not isinstance(feature_id, str)
            or feature_id not in by_id
            or not isinstance(summary, str)
        ):
            continue
        feature = by_id[feature_id]
        if summary in feature.description_evidence:
            summaries[feature_id] = summary
    return summaries


def _kind_badges(feature: FeatureEvidence) -> str:
    category = {
        "user-facing": "User-facing",
        "api": "API",
        "utility": "Developer / operational",
        "implementation": "Internal workflow",
    }.get(feature.category, feature.category)
    status = {
        "active": ("Active (static reachability)", "ok"),
        "partially_active": ("Partially active", "info"),
        "disabled": ("Disabled / placeholder", "warn"),
        "unreachable": ("Unreachable", "warn"),
        "unverified": ("Unverified", "warn"),
    }.get(feature.status, ("Unverified", "warn"))
    badges = badge_html(category, "info")
    badges += badge_html(status[0], status[1])
    return badges


def _render_feature_card(
    idx: int,
    feature: FeatureEvidence,
    summary: str | None,
) -> None:
    """Render a capability using only its verified evidence."""
    with st.expander(feature.title_hint, expanded=idx == 0):
        st.markdown(_kind_badges(feature), unsafe_allow_html=True)
        st.markdown("**What it does**")
        st.write(
            summary
            or (
                feature.description_evidence[0]
                if feature.description_evidence
                else "Purpose not identifiable from static source evidence."
            )
        )
        st.markdown("**How it works**")
        if feature.steps:
            for step in feature.steps[:8]:
                st.markdown(f"- `{step}`")
        else:
            st.caption("No processing steps could be traced.")
        if feature.branches:
            st.markdown("**Conditional paths**")
            for branch in feature.branches:
                st.markdown(f"- `{branch}`")
        if feature.external_calls or feature.storage_calls:
            st.markdown("**Dependencies and integrations**")
            for call in (*feature.external_calls, *feature.storage_calls):
                st.markdown(f"- `{call}`")
        st.markdown("**Output**")
        if feature.output_evidence:
            for output in feature.output_evidence:
                st.write(output)
        else:
            st.caption("No output could be verified from the static trace.")
        if feature.related_group:
            st.caption(f"Related source-backed interactions: {feature.related_group}")
        if not feature.trace_complete:
            st.caption("Trace is partial or unresolved; see limitations below.")
        with st.expander("Source code and limitations", expanded=False):
            if feature.entry_points:
                st.markdown("**Entry points:**")
                for entry in feature.entry_points:
                    st.markdown(f"- `{entry}`")
            if feature.limitations:
                st.markdown("**Limitations:**")
                for limitation in feature.limitations:
                    st.markdown(f"- {limitation}")
            elif feature.trace_complete:
                st.caption("No additional trace limitation was detected.")
            if feature.files:
                st.markdown("**Source files:**")
                for path in feature.files:
                    st.markdown(f"- `{path}`")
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
