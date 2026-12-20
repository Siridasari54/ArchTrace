"""Tests for Execution Flow workflow discovery, topology, and DOT output."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.analysis.entry_points import (
    EntryPoint,
    detect_entry_points,
)
from repository_intelligence.analysis.function_inspector import (
    describe_profile,
    function_profile,
)
from repository_intelligence.analysis.workflow_dot import (
    render_ego_dot,
    render_langgraph_dot,
)
from repository_intelligence.analysis.workflows import (
    build_app_workflows,
    developer_utility_entries,
    parse_langgraph_topology,
)
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.services.dependency_service import DependencyService

from tests.unit.explainer.conftest import build_analysis, build_ingestion_result


def _seed_flow_repo(repo_dir: Path) -> None:
    (repo_dir / "graph").mkdir(parents=True)
    (repo_dir / "scripts").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "graph" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "graph" / "wf.py").write_text(
        "from langgraph.graph import StateGraph\n\n"
        "def route(state):\n"
        "    return 'a'\n\n"
        "def node_a(state):\n"
        "    return state\n\n"
        "def node_b(state):\n"
        "    return state\n\n"
        "graph = StateGraph(dict)\n"
        "graph.add_node('start_node', node_a)\n"
        "graph.add_node('end_node', node_b)\n"
        "graph.set_entry_point('start_node')\n"
        "graph.add_edge('start_node', 'end_node')\n"
        "graph.add_conditional_edges('start_node', route, {'a': 'end_node'})\n"
        "graph.add_conditional_edges('end_node', lambda s: s.get('x'), {True: 'start_node'})\n",
        encoding="utf-8",
    )
    (repo_dir / "scripts" / "seed_db.py").write_text(
        "def seed() -> None:\n    pass\n\n"
        "if __name__ == '__main__':\n    seed()\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_wf.py").write_text(
        "def test_x() -> None:\n    assert True\n", encoding="utf-8"
    )


def _build(tmp_path: Path):
    repo_dir = tmp_path / "flow-app"
    _seed_flow_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__flow-app")
    settings = RepositorySettings(metadata_db_path=tmp_path / "flow.db")
    dep = DependencyService(settings=settings)
    file_graph = dep.build_file_dependency_graph(analysis)
    call_graph, call_sites = dep.build_call_graph(repo_dir, analysis)
    report = detect_entry_points(ingestion, settings=settings)
    return ingestion, analysis, file_graph, call_graph, call_sites, report


def test_parse_langgraph_topology_edges(tmp_path: Path) -> None:
    _, _, _, _, _, report = _build(tmp_path)
    entry = next(e for e in report.entries if e.kind == "langgraph_workflow")

    topo = parse_langgraph_topology(entry)

    assert topo is not None
    assert topo.entry_label == "start_node"
    assert "start_node" in topo.nodes and "end_node" in topo.nodes
    assert "route" in topo.nodes  # router function surfaced as decision
    normal = [e for e in topo.edges if not e.conditional]
    cond = [e for e in topo.edges if e.conditional]
    assert any(e.src == "start_node" and e.dst == "end_node" for e in normal)
    assert any(e.router == "route" and e.dst == "end_node" for e in cond)
    # Lambda routers fall back to a generic label, and non-string
    # path-map keys still yield destinations.
    assert any(e.router == "conditional_router" and e.dst == "start_node" for e in cond)


def test_parse_langgraph_topology_ignores_non_langgraph() -> None:
    entry = EntryPoint(
        kind="route_handler",
        name="x",
        file_path="a.py",
        line_number=1,
        flow_edges=("a -> b",),
    )
    assert parse_langgraph_topology(entry) is None


def test_build_app_workflows_excludes_dev_scripts(tmp_path: Path) -> None:
    ingestion, analysis, file_graph, call_graph, call_sites, report = _build(tmp_path)

    workflows = build_app_workflows(
        ingestion,
        analysis,
        file_graph=file_graph,
        call_graph=call_graph,
        call_sites=call_sites,
        entry_report=report,
    )

    assert workflows
    assert all("seed_db" not in w.file_path for w in workflows)
    wf = next(w for w in workflows if w.entry_kind == "langgraph_workflow")
    assert wf.topology is not None
    assert wf.kind_label == "AI workflow"
    assert wf.trigger_label


def test_developer_utilities_lists_dev_scripts(tmp_path: Path) -> None:
    *_, report = _build(tmp_path)
    utilities = developer_utility_entries(report)
    assert any("seed_db.py" in e.file_path for e in utilities)
    assert not any("test_wf" in e.file_path for e in utilities)


def test_render_langgraph_dot_valid(tmp_path: Path) -> None:
    _, _, _, _, _, report = _build(tmp_path)
    entry = next(e for e in report.entries if e.kind == "langgraph_workflow")
    topo = parse_langgraph_topology(entry)
    assert topo is not None

    dot = render_langgraph_dot(topo)

    assert dot.startswith("digraph")
    assert "->" in dot
    assert "dashed" in dot  # conditional branch styling
    assert 'shape=diamond' in dot  # router decision node


def test_render_ego_dot_valid() -> None:
    dot = render_ego_dot(
        "app.py::main",
        "main (app.py:1)",
        callers=[("app.py::boot", "boot (app.py:5)")],
        callees=[("app.py::helper", "helper (app.py:9)")],
    )
    assert dot.startswith("digraph")
    assert "->" in dot
    assert "ellipse" in dot


def test_function_profile_and_description(tmp_path: Path) -> None:
    _, _, _, call_graph, call_sites, report = _build(tmp_path)
    node_id = next(iter(call_graph.nodes()))
    profile = function_profile(
        call_graph, node_id, call_sites=call_sites, entry_report=report
    )
    assert profile is not None
    text = describe_profile(profile)
    assert profile.file_path in text
    assert "function" in text.lower() or "method" in text.lower() or "code" in text.lower()


def test_function_profile_unknown_node(tmp_path: Path) -> None:
    _, _, _, call_graph, _, _ = _build(tmp_path)
    assert function_profile(call_graph, "missing.py::nope") is None
