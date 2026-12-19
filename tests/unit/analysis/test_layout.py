"""Unit tests for hierarchical graph layout."""

from __future__ import annotations

import networkx as nx

from repository_intelligence.analysis.layout import hierarchical_layout


def test_dag_layout_orders_layers_top_to_bottom() -> None:
    graph = nx.DiGraph()
    graph.add_edge("app.py", "services/auth.py")
    graph.add_edge("services/auth.py", "models/user.py")
    graph.add_edge("app.py", "models/user.py")

    pos = hierarchical_layout(graph)

    assert pos["app.py"][1] > pos["services/auth.py"][1]
    assert pos["services/auth.py"][1] > pos["models/user.py"][1]
    assert pos["app.py"][1] == 0.0


def test_layout_spreads_nodes_within_same_layer() -> None:
    graph = nx.DiGraph()
    graph.add_edge("root.py", "a.py")
    graph.add_edge("root.py", "b.py")
    graph.add_edge("root.py", "c.py")

    pos = hierarchical_layout(graph)

    layer_xs = {pos["a.py"][0], pos["b.py"][0], pos["c.py"][0]}
    assert len(layer_xs) == 3
    assert all(pos[n][1] == pos["a.py"][1] for n in ("a.py", "b.py", "c.py"))


def test_cyclic_graph_falls_back_without_error() -> None:
    graph = nx.DiGraph()
    graph.add_edge("a.py", "b.py")
    graph.add_edge("b.py", "a.py")

    pos = hierarchical_layout(graph)

    assert set(pos) == {"a.py", "b.py"}
