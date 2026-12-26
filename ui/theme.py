"""Minimal developer-tool CSS and compact UI primitives for ArchTrace."""

from __future__ import annotations

import html

import streamlit as st

from repository_intelligence.core.models import AnalysisCoverage

_APP_CSS = """
<style>
  .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
  }
  .at-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.22);
    padding-bottom: 0.65rem;
    margin-bottom: 1rem;
  }
  .at-header h1 {
    font-size: 1.55rem;
    font-weight: 650;
    letter-spacing: -0.02em;
    margin: 0;
  }
  .at-header-sub {
    color: #94a3b8;
    font-size: 0.88rem;
    margin: 0.2rem 0 0 0;
  }
  .at-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.14rem 0.5rem;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.28);
    background: rgba(148, 163, 184, 0.10);
    color: #cbd5e1;
    margin-right: 0.35rem;
    vertical-align: middle;
  }
  .at-badge-ok {
    border-color: rgba(16, 185, 129, 0.45);
    background: rgba(16, 185, 129, 0.12);
    color: #34d399;
  }
  .at-badge-warn {
    border-color: rgba(245, 158, 11, 0.45);
    background: rgba(245, 158, 11, 0.12);
    color: #fbbf24;
  }
  .at-badge-high {
    border-color: rgba(239, 68, 68, 0.45);
    background: rgba(239, 68, 68, 0.12);
    color: #f87171;
  }
  .at-badge-info {
    border-color: rgba(59, 130, 246, 0.45);
    background: rgba(59, 130, 246, 0.12);
    color: #60a5fa;
  }
  .at-card {
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    background: rgba(148, 163, 184, 0.04);
    margin-bottom: 0.7rem;
  }
  .at-card-title {
    font-size: 0.92rem;
    font-weight: 600;
    margin-bottom: 0.25rem;
  }
  .at-card-meta {
    font-size: 0.8rem;
    color: #94a3b8;
  }
  .at-repo-chip {
    border: 1px solid rgba(59, 130, 246, 0.35);
    border-radius: 8px;
    padding: 0.55rem 0.75rem;
    background: rgba(59, 130, 246, 0.08);
    margin-bottom: 0.65rem;
    font-size: 0.82rem;
  }
  .at-step-chain {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.78rem;
    line-height: 1.55;
    padding: 0.5rem 0.7rem;
    border-radius: 8px;
    border: 1px solid rgba(148, 163, 184, 0.18);
    background: rgba(15, 23, 42, 0.28);
    overflow-x: auto;
    margin: 0.35rem 0;
  }
  .at-cov-track {
    width: 100%;
    height: 7px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.18);
    overflow: hidden;
    margin: 0.35rem 0 0.45rem 0;
  }
  .at-cov-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #3b82f6, #10b981);
  }
  [data-testid="stMetric"] {
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
    background: rgba(148, 163, 184, 0.035);
  }
  .atfd {
    display: flex;
    flex-direction: column;
    align-items: center;
    margin: 0.4rem 0 0.9rem 0;
  }
  .atfd-step {
    width: 100%;
    max-width: 560px;
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 10px;
    padding: 0.6rem 0.85rem;
    background: rgba(148, 163, 184, 0.05);
  }
  .atfd-step.atfd-start {
    border-color: rgba(59, 130, 246, 0.45);
    background: rgba(59, 130, 246, 0.07);
  }
  .atfd-step.atfd-output {
    border-color: rgba(16, 185, 129, 0.45);
    background: rgba(16, 185, 129, 0.07);
  }
  .atfd-step.atfd-external {
    border-color: rgba(245, 158, 11, 0.40);
  }
  .atfd-step.atfd-storage {
    border-color: rgba(16, 185, 129, 0.35);
  }
  .atfd-head {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
  }
  .atfd-num {
    flex: 0 0 auto;
    width: 1.55rem;
    height: 1.55rem;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.78rem;
    font-weight: 700;
    background: rgba(59, 130, 246, 0.18);
    border: 1px solid rgba(59, 130, 246, 0.45);
    color: #93c5fd;
  }
  .atfd-title {
    font-size: 0.92rem;
    font-weight: 600;
    letter-spacing: -0.01em;
  }
  .atfd-line {
    margin-top: 0.3rem;
    font-size: 0.82rem;
    line-height: 1.45;
    color: #94a3b8;
  }
  .atfd-arrow {
    color: #64748b;
    font-size: 1.05rem;
    line-height: 1.2;
    padding: 0.1rem 0;
    user-select: none;
  }
  .atfd-branches {
    display: flex;
    gap: 0.6rem;
    justify-content: center;
    flex-wrap: wrap;
    width: 100%;
    max-width: 560px;
  }
  .atfd-branch {
    flex: 1 1 0;
    min-width: 150px;
    border: 1px dashed rgba(245, 158, 11, 0.45);
    border-radius: 8px;
    padding: 0.45rem 0.6rem;
    background: rgba(245, 158, 11, 0.06);
    text-align: center;
  }
  .atfd-branch-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #fbbf24;
  }
  .atfd-branch-target {
    font-size: 0.76rem;
    color: #94a3b8;
    margin-top: 0.15rem;
  }
  .atfd-caption {
    font-size: 0.78rem;
    color: #64748b;
    text-align: center;
    margin: 0.55rem 0 0.15rem 0;
  }
</style>
"""


def inject_theme() -> None:
    """Inject lightweight global CSS styling for ArchTrace."""
    st.markdown(_APP_CSS, unsafe_allow_html=True)


def badge_html(text: str, tone: str = "neutral") -> str:
    """Return a compact inline HTML pill badge."""
    tone_cls = {
        "ok": "at-badge-ok",
        "warn": "at-badge-warn",
        "high": "at-badge-high",
        "info": "at-badge-info",
    }.get(tone, "")
    return f'<span class="at-badge {tone_cls}">{html.escape(text)}</span>'


def render_page_header(title: str, subtitle: str, *, right_badge: str = "") -> None:
    """Render a crisp top-of-page header with optional status badge."""
    right_html = badge_html(right_badge, "info") if right_badge else ""
    st.markdown(
        f"""
        <div class="at-header">
          <div>
            <h1>{html.escape(title)}</h1>
            <p class="at-header-sub">{html.escape(subtitle)}</p>
          </div>
          <div>{right_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_coverage_strip(
    coverage: AnalysisCoverage,
    *,
    syntax_errors: int = 0,
    empty_files: int = 0,
) -> None:
    """Render an honest Python vs non-Python analysis coverage strip."""
    if coverage.total_files_scanned <= 0:
        return
    pct = coverage.python_share_pct
    non_py = coverage.non_python_file_count
    ext_parts = [
        f"{ext} ({cnt})" for ext, cnt in coverage.skipped_by_extension[:6]
    ]
    ext_text = ", ".join(ext_parts) if ext_parts else "none"
    extras: list[str] = []
    if syntax_errors:
        extras.append(f"{syntax_errors} syntax error(s)")
    if empty_files:
        extras.append(f"{empty_files} empty")
    if coverage.skipped_binary_or_large_count:
        extras.append(f"{coverage.skipped_binary_or_large_count} binary/large")
    if coverage.skipped_blocked_count:
        extras.append(f"{coverage.skipped_blocked_count} blocked sensitive")
    extra_str = f" · Excluded: {', '.join(extras)}" if extras else ""

    tone = "ok" if pct >= 80 else ("warn" if pct >= 40 else "high")
    label = f"{pct:.0f}% Python coverage"
    detail = (
        f"AST-analyzed <b>{coverage.analyzed_python_files}</b> of "
        f"<b>{coverage.total_files_scanned}</b> non-ignored files."
    )
    if non_py > 0:
        detail += f" Unanalyzed non-Python files ({non_py}): {html.escape(ext_text)}."
    detail += html.escape(extra_str)

    st.markdown(
        f"""
        <div class="at-card">
          <div class="at-card-title">{badge_html(label, tone)} Analysis Coverage (Python AST only)</div>
          <div class="at-cov-track"><div class="at-cov-fill" style="width:{max(2.0, min(100.0, pct)):.1f}%"></div></div>
          <div class="at-card-meta">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
