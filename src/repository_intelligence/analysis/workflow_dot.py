"""Graphviz DOT renderers for Execution Flow diagrams.

``render_langgraph_dot`` draws the *declared* LangGraph topology (nodes,
normal edges, conditional branches). ``render_ego_dot`` draws a focused
caller/callee neighborhood around one function. Pure string generation —
Streamlit's ``st.graphviz_chart`` lays out DOT client-side.
"""

from __future__ import annotations

import html
import re

from repository_intelligence.analysis.workflows import (
    LangGraphTopology,
)

_MAX_EGO_NODES = 24


def render_langgraph_dot(
    topology: LangGraphTopology,
    *,
    highlight_node: str | None = None,
) -> str:
    """Render a LangGraph workflow's declared node/edge structure."""
    lines = [
        'digraph "langgraph" {',
        '  rankdir=TB;',
        '  bgcolor="transparent";',
        '  pad=0.35;',
        '  nodesep=0.4;',
        '  ranksep=0.6;',
        '  node [fontname="Helvetica", fontsize=10, shape=box, style="rounded,filled",'
        ' fillcolor="#f8fafc", color="#64748b"];',
        '  edge [fontname="Helvetica", fontsize=9, color="#94a3b8"];',
    ]
    node_set = set(topology.nodes)
    for edge in topology.edges:
        node_set.update((edge.src, edge.dst))
        if edge.router:
            node_set.add(edge.router)

    for label in sorted(node_set):
        attrs = []
        if label == topology.entry_label or label == highlight_node:
            attrs = [
                'shape=ellipse',
                'fillcolor="#dbeafe"',
                'color="#2563eb"',
                'penwidth=2',
            ]
        elif any(e.router == label for e in topology.edges):
            attrs = [
                'shape=diamond',
                'fillcolor="#fef3c7"',
                'color="#d97706"',
            ]
        stmt = (
            f'  "{_dot_id(label)}" [label="{_esc(_short(label))}"'
            + (", " + ", ".join(attrs) if attrs else "")
            + "];"
        )
        lines.append(stmt)

    for edge in topology.edges:
        dst = edge.dst if edge.dst != "?" else "__unknown__"
        if dst == "__unknown__":
            lines.append(
                f'  "{_dot_id(edge.src)}" -> "__unknown__"'
                ' [style=dashed, label="decides (unresolved)", color="#d97706"];'
            )
            continue
        if edge.conditional:
            # Route through the router-function diamond to show the decision.
            lines.append(
                f'  "{_dot_id(edge.src)}" -> "{_dot_id(edge.router)}"'
                ' [style=dashed, color="#d97706", penwidth=1.4];'
            )
            lines.append(
                f'  "{_dot_id(edge.router)}" -> "{_dot_id(dst)}"'
                f' [style=dashed, color="#d97706", label="{_esc(edge.router)}()"];'
            )
        else:
            lines.append(
                f'  "{_dot_id(edge.src)}" -> "{_dot_id(dst)}";'
            )
    if any(e.dst == "?" for e in topology.edges):
        lines.append(
            '  "__unknown__" [label="unresolved target", shape=note,'
            ' style="filled,dashed", fillcolor="#fef3c7", color="#d97706"];'
        )
    lines.append("}")
    return "\n".join(lines)


def render_ego_dot(
    center_id: str,
    center_label: str,
    callers: list[tuple[str, str]],
    callees: list[tuple[str, str]],
    *,
    highlight_id: str | None = None,
) -> str:
    """Render a focused caller/callee diagram around one function.

    ``callers``/``callees`` are ``(node_id, label)`` pairs, capped for
    readability. Callers sit to the left, callees to the right.
    """
    callers = callers[:_MAX_EGO_NODES // 2]
    callees = callees[:_MAX_EGO_NODES // 2]
    lines = [
        'digraph "ego" {',
        '  rankdir=LR;',
        '  bgcolor="transparent";',
        '  pad=0.35;',
        '  nodesep=0.35;',
        '  ranksep=0.7;',
        '  node [fontname="Helvetica", fontsize=9, shape=box,'
        ' style="rounded,filled", fillcolor="#f8fafc", color="#64748b"];',
        '  edge [fontname="Helvetica", fontsize=8, color="#94a3b8"];',
    ]
    lines.append(
        f'  "{_dot_id(center_id)}" [label="{_esc(center_label)}",'
        ' shape=ellipse, style="filled", fillcolor="#dbeafe",'
        ' color="#2563eb", penwidth=2];'
    )
    for node_id, label in callers:
        lines.append(
            f'  "{_dot_id(node_id)}" [label="{_esc(_short(label))}",'
            ' fillcolor="#eff6ff", color="#3b82f6"];'
        )
        lines.append(
            f'  "{_dot_id(node_id)}" -> "{_dot_id(center_id)}";'
        )
    for node_id, label in callees:
        lines.append(
            f'  "{_dot_id(node_id)}" [label="{_esc(_short(label))}",'
            ' fillcolor="#f8fafc", color="#64748b"];'
        )
        lines.append(
            f'  "{_dot_id(center_id)}" -> "{_dot_id(node_id)}";'
        )
    if highlight_id and highlight_id != center_id:
        # Penwidth highlight applied by re-declaring the node.
        lines.append(
            f'  "{_dot_id(highlight_id)}" [penwidth=3, color="#d97706"];'
        )
    lines.append("}")
    return "\n".join(lines)


def _short(label: str) -> str:
    """Compact a node label for diagram display."""
    return label if len(label) <= 42 else label[:39] + "..."


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _dot_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_")
    return cleaned or "node"
