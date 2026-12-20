"""Renderer for structured Phase 5 change impact reports."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    ChangeImpactReport,
    FunctionCallRelation,
)


from ui.theme import badge_html


def render_impact_report(report: ChangeImpactReport) -> None:
    """Render the impact report with an executive risk strip and organized tabs."""
    risk_tone = (
        "high"
        if report.risk.level == "High"
        else ("warn" if report.risk.level == "Medium" else "ok")
    )
    st.markdown(
        f'<div class="at-card">'
        f'{badge_html(f"Risk: {report.risk.level} ({report.risk.score}/100)", risk_tone)}'
        f'{badge_html(report.baseline_source, "info")}'
        f'<div class="at-card-meta" style="margin-top:0.35rem">{report.baseline_note} '
        f'Results are deterministic static estimates.</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Risk Level", report.risk.level)
    c2.metric("Risk Score", f"{report.risk.score}/100")
    c3.metric("Changed Functions", len(report.changed_functions))
    c4.metric("Affected Files", len(report.affected_files))

    sum_tab, aff_tab, test_tab, ai_tab = st.tabs(
        [
            f"Summary & Breaking ({len(report.breaking_changes)})",
            f"Affected Code ({len(report.direct_callers) + len(report.indirect_callers)})",
            f"Suggested Tests ({len(report.recommended_tests)})",
            "Risk & AI Brief",
        ]
    )
    with sum_tab:
        _render_change_summary(report)
        st.divider()
        _render_breaking_changes(report)
    with aff_tab:
        _render_affected_code(report)
    with test_tab:
        _render_suggested_tests(report)
    with ai_tab:
        _render_risk_assessment(report)


def _render_change_summary(report: ChangeImpactReport) -> None:
    """Section 1: what changed — files, functions, and signature edits."""
    st.markdown("**1. Change Summary**")
    st.caption("Files and functions detected as added, removed, or modified.")

    if report.changed_files:
        st.markdown("Changed files: " + ", ".join(f"`{f}`" for f in report.changed_files))
    else:
        st.info("No changed files detected.")

    if report.changed_functions:
        st.dataframe(
            [
                {
                    "Function": c.qualified_name,
                    "File": c.file_path,
                    "Change": c.change_type,
                    "Parameters": ", ".join(
                        c.new_parameters or c.old_parameters
                    ) or "—",
                }
                for c in report.changed_functions
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No function-level changes detected.")


def _render_affected_code(report: ChangeImpactReport) -> None:
    """Section 2: direct/indirect callers and affected files."""
    st.markdown("**2. Affected Code**")
    st.caption(
        "Functions that call the changed code and files that may be impacted. "
        "Direct callers call it directly; indirect callers reach it through others."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**Direct Callers ({len(report.direct_callers)})**")
        _render_call_relations(report.direct_callers, empty="No direct callers found.")
    with col_b:
        st.markdown(f"**Indirect Callers ({len(report.indirect_callers)})**")
        _render_call_relations(
            report.indirect_callers, empty="No indirect callers found."
        )

    st.markdown("**Potentially Affected Files**")
    if report.affected_files:
        st.dataframe(
            [
                {
                    "File": f.file_path,
                    "Impact": f.impact_level,
                    "Reasons": "; ".join(f.reasons),
                }
                for f in report.affected_files
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No affected files detected statically.")


def _render_breaking_changes(report: ChangeImpactReport) -> None:
    """Section 3: possible breaking changes and caller incompatibilities."""
    st.markdown("**3. Breaking Changes**")
    st.caption(
        "Signature or caller mismatches that *may* cause runtime failures. "
        "These are static-analysis suspicions, not confirmed bugs."
    )
    if report.breaking_changes:
        for issue in report.breaking_changes:
            st.markdown(f"- {issue}")
    else:
        st.info("No potential breaking changes detected.")

    if report.caller_warnings:
        st.caption(
            "\"Needs review\" warnings could not be fully verified against the "
            "call site's arguments, so they are suspects rather than confirmed breaks."
        )
        st.dataframe(
            [
                {
                    "Caller": w.caller_id,
                    "File": w.caller_file,
                    "Line": w.call_line,
                    "Callee": w.callee_name,
                    "Reason": w.reason,
                    "Status": "Confirmed" if w.verified else "Needs review",
                }
                for w in report.caller_warnings
            ],
            use_container_width=True,
            hide_index=True,
        )


def _render_suggested_tests(report: ChangeImpactReport) -> None:
    """Section 4: evidence-backed test recommendations."""
    st.markdown("**4. Suggested Tests**")
    st.caption("Test files related to the changed code, based on static evidence.")
    if report.recommended_tests:
        st.dataframe(
            [
                {
                    "Test File": t.test_file,
                    "Why Recommended": "; ".join(t.reasons),
                }
                for t in report.recommended_tests
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.code(report.recommended_tests[0].suggested_command, language="bash")
    else:
        st.info("No evidence-backed related test files found.")


def _render_risk_assessment(report: ChangeImpactReport) -> None:
    """Explainable rule-based risk score breakdown and optional AI summary."""
    with st.expander("Why this risk level?", expanded=True):
        st.caption(
            f"{report.risk.disclaimer} Score ≥60 is High, ≥30 is Medium, "
            "otherwise Low."
        )
        for reason in report.risk.reasons:
            st.markdown(f"- {reason}")

    if report.ai_explanation:
        st.markdown("**Impact Brief**")
        st.markdown(report.ai_explanation)


def _render_call_relations(
    relations: tuple[FunctionCallRelation, ...], *, empty: str
) -> None:
    """Render a compact callers/callees table or an empty-state message."""
    if not relations:
        st.info(empty)
        return
    st.dataframe(
        [
            {
                "Function": r.name,
                "File": r.file_path,
                "Call Line": r.call_line,
            }
            for r in relations[:20]
        ],
        use_container_width=True,
        hide_index=True,
    )
