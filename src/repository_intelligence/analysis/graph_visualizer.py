"""Plotly visualization helpers for NetworkX dependency and call graphs."""

from __future__ import annotations

import networkx as nx
import plotly.graph_objects as go

from repository_intelligence.analysis.layout import hierarchical_layout

_LEGEND_TEXT = (
    "Red = selected node · Orange = direct neighbor · "
    "Arrows point from importer/caller to imported/callee"
)


def build_dependency_figure(
    graph: nx.DiGraph,
    *,
    title: str,
    highlight_node: str | None = None,
    empty_message: str = "No relationships detected for the current selection.",
) -> go.Figure:
    """Create an interactive Plotly figure for a directed NetworkX graph."""
    fig = go.Figure()
    if graph.number_of_nodes() == 0:
        fig.add_annotation(
            text=empty_message,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 14},
        )
        fig.update_layout(
            title=title,
            xaxis={"visible": False},
            yaxis={"visible": False},
            margin={"l": 20, "r": 20, "t": 45, "b": 20},
            height=420,
        )
        return fig

    pos = hierarchical_layout(graph)
    neighbors = _direct_neighbors(graph, highlight_node)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    arrow_annotations: list[dict[str, object]] = []

    for src, dst in graph.edges():
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        edge_x.extend([float(x0), float(x1), None])
        edge_y.extend([float(y0), float(y1), None])
        arrow_annotations.append(
            {
                "ax": float(x0),
                "ay": float(y0),
                "x": float(x1),
                "y": float(y1),
                "xref": "x",
                "yref": "y",
                "axref": "x",
                "ayref": "y",
                "showarrow": True,
                "arrowhead": 2,
                "arrowsize": 1.1,
                "arrowwidth": 1.2,
                "arrowcolor": "#94a3b8",
                "standoff": 10,
                "startstandoff": 8,
            }
        )

    if edge_x:
        fig.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line={"width": 1.4, "color": "#94a3b8"},
                hoverinfo="none",
                showlegend=False,
            )
        )

    node_x: list[float] = []
    node_y: list[float] = []
    labels: list[str] = []
    hover_texts: list[str] = []
    colors: list[str] = []

    for node_id, data in graph.nodes(data=True):
        x, y = pos[node_id]
        node_x.append(float(x))
        node_y.append(float(y))
        short_label = str(data.get("qualified_name") or data.get("label") or node_id)
        if len(short_label) > 30:
            short_label = "..." + short_label[-27:]
        labels.append(short_label)

        in_deg = graph.in_degree(node_id)
        out_deg = graph.out_degree(node_id)
        file_info = data.get("file_path")
        line_info = data.get("start_line")
        details = [f"<b>{node_id}</b>", f"Incoming: {in_deg} | Outgoing: {out_deg}"]
        if file_info and line_info:
            details.append(f"Location: {file_info}:{line_info}")
        hover_texts.append("<br>".join(details))

        if highlight_node and node_id == highlight_node:
            colors.append("#ef4444")
        elif highlight_node and node_id in neighbors:
            colors.append("#f59e0b")
        elif out_deg > 0 and in_deg > 0:
            colors.append("#3b82f6")
        elif out_deg > 0:
            colors.append("#8b5cf6")
        else:
            colors.append("#10b981")

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=labels,
            textposition="top center",
            textfont={"size": 11, "color": "#1e293b"},
            hovertext=hover_texts,
            hoverinfo="text",
            marker={
                "size": 15,
                "color": colors,
                "line": {"width": 1.5, "color": "#1e293b"},
            },
            showlegend=False,
        )
    )

    legend_annotation = {
        "text": _LEGEND_TEXT,
        "xref": "paper",
        "yref": "paper",
        "x": 0.01,
        "y": 0.01,
        "xanchor": "left",
        "yanchor": "bottom",
        "showarrow": False,
        "font": {"size": 11, "color": "#64748b"},
    }

    fig.update_layout(
        title=title,
        annotations=[*arrow_annotations, legend_annotation],
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        margin={"l": 30, "r": 30, "t": 50, "b": 40},
        height=520,
        hovermode="closest",
    )
    return fig


def _direct_neighbors(graph: nx.DiGraph, node: str | None) -> set[str]:
    """Return direct predecessors and successors of a node, if present."""
    if not node or node not in graph:
        return set()
    neighbors = set(graph.predecessors(node))
    neighbors.update(graph.successors(node))
    neighbors.discard(node)
    return neighbors
