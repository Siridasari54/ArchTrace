"""Unit tests for module-level architecture aggregation."""

from __future__ import annotations

import networkx as nx

from repository_intelligence.insights.architecture import (
    build_module_dependency_graph,
    module_key,
)


def test_module_key_mapping() -> None:
    assert module_key("services/auth.py") == "services"
    assert module_key("pkg/sub/mod.py") == "pkg"
    assert module_key("app.py") == "app"
    assert module_key("__init__.py") == "__init__"


def test_build_module_dependency_graph_aggregates_edges() -> None:
    file_graph = nx.DiGraph()
    file_graph.add_edge("services/auth.py", "models/user.py")
    file_graph.add_edge("services/logic.py", "models/user.py")
    file_graph.add_edge("services/logic.py", "services/auth.py")
    file_graph.add_edge("app.py", "services/auth.py")

    module_graph = build_module_dependency_graph(file_graph)

    assert set(module_graph.nodes()) == {"services", "models", "app"}
    assert module_graph.nodes["services"]["file_count"] == 2
    assert module_graph.has_edge("services", "models")
    assert module_graph["services"]["models"]["weight"] == 2
    assert module_graph.has_edge("app", "services")
    assert not module_graph.has_edge("services", "services")
