"""Unit tests for module-level architecture aggregation."""

from __future__ import annotations

import networkx as nx

from repository_intelligence.insights.architecture import (
    build_module_dependency_graph,
    choose_module_key_fn,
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


def test_choose_module_key_fn_keeps_top_level_for_multi_package_repos() -> None:
    paths = ["services/auth.py", "models/user.py", "app.py"]
    key_fn = choose_module_key_fn(paths)
    assert key_fn is module_key
    assert key_fn("services/auth.py") == "services"


def test_choose_module_key_fn_splits_single_package_repos() -> None:
    paths = [
        "orchestrator/main.py",
        "orchestrator/agents/github.py",
        "orchestrator/tests/test_x.py",
    ]
    key_fn = choose_module_key_fn(paths)
    assert key_fn("orchestrator/main.py") == "orchestrator"
    assert key_fn("orchestrator/agents/github.py") == "orchestrator/agents"
    assert key_fn("orchestrator/tests/test_x.py") == "orchestrator/tests"


def test_build_module_dependency_graph_accepts_custom_key_fn() -> None:
    file_graph = nx.DiGraph()
    file_graph.add_edge("pkg/a/x.py", "pkg/b/y.py")
    file_graph.add_edge("pkg/a/z.py", "pkg/b/y.py")

    module_graph = build_module_dependency_graph(
        file_graph, key_fn=lambda p: "/".join(p.split("/")[:2])
    )

    assert set(module_graph.nodes()) == {"pkg/a", "pkg/b"}
    assert module_graph.has_edge("pkg/a", "pkg/b")
    assert module_graph["pkg/a"]["pkg/b"]["weight"] == 2
