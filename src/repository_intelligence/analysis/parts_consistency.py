"""Cross-section consistency checks for Project Parts results.

Feature flows, coverage, and entry-point classifications are produced by
different parts of the pipeline; this module verifies they agree with each
other so contradictory states surface as honest notes instead of silent
misleading UI.  Checks are deliberately conservative — they only flag
structural contradictions, never stylistic ones.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from repository_intelligence.analysis.app_architecture import ArchFlow
    from repository_intelligence.analysis.project_architecture import (
        ProjectArchitecture,
    )

_BRANCH_PREFIX = "branch via"


def _entry_key(entry) -> tuple[str, int, str]:
    # Include kind: one file:line can legitimately host several detected
    # entry kinds (e.g. streamlit_app + script_candidate), and only the
    # exact classified entry would be a real contradiction.
    return (entry.file_path, entry.line_number, entry.kind)


def check_parts_consistency(parts: ProjectArchitecture) -> list[str]:
    """Return human-readable contradictions found in ``parts``.

    An empty list means flows, coverage, dev/unreachable/unclear
    classifications, and branch labeling are mutually consistent.
    """
    problems: list[str] = []

    flow_entries = {
        _entry_key(flow.entry) for flow in parts.flows if flow.entry is not None
    }
    dev_keys = {_entry_key(e) for e in parts.dev_entries}
    unclear_keys = {_entry_key(e) for e in parts.unclear_entries}
    unreachable_keys = {_entry_key(e) for e in parts.unreachable_entries}

    # 1. Every traced coverage entry must be backed by at least one flow,
    #    and every uncovered entry must explain why.
    for cov in parts.coverage:
        if cov.status == "traced":
            if cov.entry is not None and _entry_key(cov.entry) not in flow_entries:
                problems.append(
                    "Coverage marks an entry point as traced but no flow "
                    f"references it ({cov.entry.file_path}:"
                    f"{cov.entry.line_number})."
                )
        elif cov.status == "uncovered" and not cov.reason:
            problems.append(
                "An uncovered entry point has no explanation for why "
                "it could not be traced."
            )

    # 2. No flow may originate from code classified as dev, unclear, or
    #    unreachable — that would contradict the coverage section.
    for flow in parts.flows:
        if flow.entry is None:
            continue
        key = _entry_key(flow.entry)
        if key in dev_keys:
            problems.append(
                f"Flow '{flow.title}' originates from an entry point "
                "classified as a developer utility."
            )
        elif key in unclear_keys:
            problems.append(
                f"Flow '{flow.title}' originates from an unverified "
                "entry-point guess."
            )
        elif key in unreachable_keys:
            problems.append(
                f"Flow '{flow.title}' originates from code classified "
                "as unreachable."
            )

    # 3. A node flagged as a branch must have at least one labeled
    #    outgoing edge — a branch flag without branch evidence would be
    #    a fabricated decision point.
    for flow in parts.flows:
        _check_branch_evidence(flow, problems)

    return problems


def _check_branch_evidence(flow: ArchFlow, problems: list[str]) -> None:
    labeled_sources = {
        edge.src for edge in flow.edges if edge.label.startswith(_BRANCH_PREFIX)
    }
    for node in flow.nodes:
        if not node.branch:
            continue
        if node.node_id in labeled_sources:
            continue
        # Topology flows may flag branch sources whose conditional edges
        # carry router labels in a different phrasing; only flag when the
        # node has multiple outgoing edges AND none are labeled at all.
        out = [e for e in flow.edges if e.src == node.node_id]
        if len({e.dst for e in out}) >= 2 and not any(e.label for e in out):
            problems.append(
                f"Flow '{flow.title}' marks '{node.title or node.label}' "
                "as a branch but none of its outgoing edges carry "
                "condition evidence."
            )
