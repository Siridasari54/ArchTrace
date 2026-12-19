"""Hierarchical layout helpers for directed dependency and call graphs."""

from __future__ import annotations

import networkx as nx


def hierarchical_layout(
    graph: nx.DiGraph,
    *,
    horizontal_spacing: float = 1.6,
    vertical_spacing: float = 1.4,
) -> dict[str, tuple[float, float]]:
    """Assign top-to-bottom layered positions for a directed graph.

    Uses longest-path layering over a topological ordering so arrows point
    downward. Falls back to a spaced spring layout for graphs containing
    cycles (e.g. recursive call graphs).
    """
    if graph.number_of_nodes() == 0:
        return {}
    if graph.number_of_nodes() == 1:
        return {next(iter(graph.nodes())): (0.0, 0.0)}

    try:
        order = list(nx.topological_sort(graph))
    except nx.NetworkXException:
        return nx.spring_layout(graph, seed=42, k=2.0)

    layer: dict[str, int] = {node: 0 for node in graph.nodes()}
    for node in order:
        predecessors = list(graph.predecessors(node))
        if predecessors:
            layer[node] = max(layer[pred] for pred in predecessors) + 1

    layers: dict[int, list[str]] = {}
    for node, level in layer.items():
        layers.setdefault(level, []).append(node)

    positions: dict[str, tuple[float, float]] = {}
    for level, nodes in layers.items():
        nodes.sort()
        width = len(nodes)
        for index, node in enumerate(nodes):
            x = (index - (width - 1) / 2) * horizontal_spacing
            positions[node] = (x, -float(level) * vertical_spacing)
    return positions
