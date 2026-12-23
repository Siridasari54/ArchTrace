"""Render application-architecture flows as Graphviz DOT strings.

Pure string generation — no Graphviz binary required. Streamlit's
``st.graphviz_chart`` lays out the DOT client-side via Graphviz WASM.
"""

from __future__ import annotations

import html
import re

from repository_intelligence.analysis.app_architecture import (
    ArchFlow,
    ArchNode,
)
from repository_intelligence.analysis.system_architecture import (
    ArchComponent,
    SystemArchitecture,
)

_KIND_STYLE = {
    "start": {
        "shape": "ellipse",
        "fill": "#dbeafe",
        "color": "#2563eb",
        "style": "filled",
    },
    "stage": {
        "shape": "box",
        "fill": "#f8fafc",
        "color": "#64748b",
        "style": "rounded,filled",
    },
    "external": {
        "shape": "hexagon",
        "fill": "#ffedd5",
        "color": "#ea580c",
        "style": "filled",
    },
    "storage": {
        "shape": "cylinder",
        "fill": "#dcfce7",
        "color": "#16a34a",
        "style": "filled",
    },
    "output": {
        "shape": "box",
        "fill": "#f5f3ff",
        "color": "#6d28d9",
        "style": "rounded,filled,dashed",
    },
}

_CLUSTER_COLORS = ("#f1f5f9", "#fefce8", "#f0fdf4", "#fff7ed", "#fdf2f8")
_MAX_NODES_PER_CLUSTER_LABEL = 40


_SYSTEM_ROLE_STYLE = {
    "entry_point": {
        "shape": "ellipse",
        "fill": "#dbeafe",
        "color": "#2563eb",
        "style": "filled",
    },
    "user_interface": {
        "shape": "box",
        "fill": "#fdf2f8",
        "color": "#db2777",
        "style": "rounded,filled",
    },
    "api_layer": {
        "shape": "box",
        "fill": "#e0f2fe",
        "color": "#0284c7",
        "style": "rounded,filled",
    },
    "ai_workflow": {
        "shape": "box",
        "fill": "#f5f3ff",
        "color": "#7c3aed",
        "style": "rounded,filled",
    },
    "core_logic": {
        "shape": "box",
        "fill": "#f8fafc",
        "color": "#64748b",
        "style": "rounded,filled",
    },
    "storage": {
        "shape": "cylinder",
        "fill": "#dcfce7",
        "color": "#16a34a",
        "style": "filled",
    },
    "external": {
        "shape": "hexagon",
        "fill": "#ffedd5",
        "color": "#ea580c",
        "style": "filled",
    },
}


def render_system_dot(
    architecture: SystemArchitecture,
    *,
    highlight_component_id: str | None = None,
) -> str:
    """Return a Graphviz DOT digraph for the system component diagram."""
    lines = [
        'digraph "system" {',
        '  rankdir=LR;',
        '  bgcolor="transparent";',
        '  pad=0.4;',
        '  nodesep=0.45;',
        '  ranksep=0.9;',
        '  node [fontname="Helvetica", fontsize=10];',
        '  edge [fontname="Helvetica", fontsize=9, color="#94a3b8"];',
    ]
    by_id = {c.component_id: c for c in architecture.components}
    for component in architecture.components:
        lines.append(f"  {_system_node_stmt(component, highlight_component_id)}")
    for edge in architecture.edges:
        if edge.src not in by_id or edge.dst not in by_id:
            continue
        if edge.kind == "calls":
            plural = "s" if edge.weight != 1 else ""
            label = (
                f' [label="{edge.weight} call site{plural}",'
                ' color="#ea580c", style=bold]'
            )
        else:
            plural = "s" if edge.weight != 1 else ""
            label = (
                f' [label="{edge.weight} import{plural}"]'
                if edge.weight > 1
                else ""
            )
        lines.append(
            f'  "{_dot_id(edge.src)}" -> "{_dot_id(edge.dst)}"{label};'
        )
    lines.append("}")
    return "\n".join(lines)


def _system_node_stmt(component: ArchComponent, highlight: str | None) -> str:
    """One DOT node statement styled by component role."""
    style = _SYSTEM_ROLE_STYLE.get(component.role, _SYSTEM_ROLE_STYLE["core_logic"])
    attrs = [
        f'shape={style["shape"]}',
        f'style="{style["style"]}"',
        f'fillcolor="{style["fill"]}"',
        f'color="{style["color"]}"',
    ]
    if highlight is not None and component.component_id == highlight:
        attrs += ['penwidth=3', 'color="#d97706"', 'fillcolor="#fef3c7"']
    label = _esc(component.label)
    return (
        f'"{_dot_id(component.component_id)}" [label="{label}", '
        f'{", ".join(attrs)}];'
    )


def render_flow_dot(flow: ArchFlow, *, highlight_node_id: str | None = None) -> str:
    """Return a Graphviz DOT digraph for one architecture flow."""
    lines = [
        f'digraph "{_dot_id(flow.flow_id)}" {{',
        '  rankdir=TB;',
        '  bgcolor="transparent";',
        '  pad=0.35;',
        '  nodesep=0.35;',
        '  ranksep=0.55;',
        '  edge [fontname="Helvetica", fontsize=9, color="#94a3b8"];',
        '  node [fontname="Helvetica", fontsize=10];',
    ]

    stage_nodes = [n for n in flow.nodes if n.kind == "stage" and n.module]
    modules = _ordered_modules(stage_nodes)

    # Emit stage nodes grouped into per-module clusters.
    emitted: set[str] = set()
    for idx, module in enumerate(modules):
        members = [n for n in stage_nodes if n.module == module]
        cluster_id = f"cluster_{_dot_id(module)}_{idx}"
        label = module if len(module) <= _MAX_NODES_PER_CLUSTER_LABEL else module[:37] + "..."
        color = _CLUSTER_COLORS[idx % len(_CLUSTER_COLORS)]
        lines.append(f"  subgraph {cluster_id} {{")
        lines.append(f'    label="{_esc(label)}";')
        lines.append('    style="rounded,filled";')
        lines.append(f'    fillcolor="{color}";')
        lines.append('    fontname="Helvetica";')
        lines.append('    fontsize=10;')
        lines.append('    color="#cbd5e1";')
        for node in members:
            lines.append(f"    {_node_stmt(node, highlight_node_id)}")
            emitted.add(node.node_id)
        lines.append("  }")

    for node in flow.nodes:
        if node.node_id not in emitted:
            lines.append(f"  {_node_stmt(node, highlight_node_id)}")

    for edge in flow.edges:
        label = f' [label="{_esc(edge.label)}"]' if edge.label else ""
        lines.append(
            f'  "{_dot_id(edge.src)}" -> "{_dot_id(edge.dst)}"{label};'
        )

    lines.append("}")
    return "\n".join(lines)


def _ordered_modules(nodes: list[ArchNode]) -> list[str]:
    """Return module names ordered by first appearance in the flow."""
    seen: list[str] = []
    for node in nodes:
        if node.module and node.module not in seen:
            seen.append(node.module)
    return seen


def _node_stmt(node: ArchNode, highlight: str | None) -> str:
    """Return one DOT node statement with kind styling."""
    style = _KIND_STYLE.get(node.kind, _KIND_STYLE["stage"])
    attrs = [
        f'shape={style["shape"]}',
        f'style="{style["style"]}"',
        f'fillcolor="{style["fill"]}"',
        f'color="{style["color"]}"',
    ]
    if highlight is not None and node.node_id == highlight:
        attrs += ['penwidth=3', 'color="#d97706"', 'fillcolor="#fef3c7"']
    label = _node_label(node)
    return f'"{_dot_id(node.node_id)}" [label="{label}", {", ".join(attrs)}];'


def _node_label(node: ArchNode) -> str:
    """Two-line node label: name plus a compact source location."""
    location = ""
    if node.file_path:
        name = node.file_path.rsplit("/", 1)[-1]
        location = f"{name}:{node.line_number}" if node.line_number else name
    if location:
        return f"{_esc(node.label)}\\n{_esc(location)}"
    return _esc(node.label)


def _esc(text: str) -> str:
    """Escape a string for a DOT double-quoted label."""
    return html.escape(str(text), quote=True)


def _dot_id(raw: str) -> str:
    """Return a DOT-safe identifier for a node or cluster id."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_")
    return cleaned or "node"
