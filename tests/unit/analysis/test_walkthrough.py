"""Tests for entry-point resolution and execution walkthrough steps."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.analysis.entry_points import (
    EntryPoint,
    detect_entry_points,
)
from repository_intelligence.analysis.walkthrough import (
    build_entry_point_walkthroughs,
    resolve_entry_point_nodes,
)
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.services.dependency_service import DependencyService

from tests.unit.explainer.conftest import build_analysis, build_ingestion_result


def _repo(tmp_path: Path, files: dict[str, str]):
    """Write source files into a repo dir and return (dir, ingestion, graph)."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    for rel_path, content in files.items():
        target = repo_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir)
    dep_service = DependencyService(
        RepositorySettings(metadata_db_path=tmp_path / "dep.db")
    )
    graph, _ = dep_service.build_call_graph(repo_dir, analysis)
    return repo_dir, ingestion, graph


_APP_FILES = {
    "app.py": (
        "from services.auth import authenticate\n\n"
        "def main() -> None:\n"
        "    user = authenticate('alice')\n"
        "    print(user)\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    ),
    "services/__init__.py": "",
    "services/auth.py": (
        "def authenticate(user: str) -> str:\n    return user\n"
    ),
}


def test_main_guard_entry_resolves_to_module_node(tmp_path: Path) -> None:
    _, ingestion, graph = _repo(tmp_path, _APP_FILES)
    report = detect_entry_points(ingestion)

    main_entry = next(e for e in report.confirmed if e.kind == "script_main")
    node_ids = resolve_entry_point_nodes(main_entry, graph)

    assert node_ids == ("app.py::<module>",)


def test_walkthrough_traces_callees_as_readable_steps(tmp_path: Path) -> None:
    _, ingestion, graph = _repo(tmp_path, _APP_FILES)
    report = detect_entry_points(ingestion)

    walkthroughs = build_entry_point_walkthroughs(
        report.confirmed, graph, max_depth=3
    )

    assert walkthroughs
    wt = walkthroughs[0]
    assert wt.entry.kind == "script_main"
    assert wt.paths, "expected at least one callee path"
    first_path = wt.paths[0]
    names = [step.name for step in first_path]
    assert names[0].endswith("(top-level)")
    assert "main" in names
    assert "authenticate" in names
    # Steps are readable: name + file + line, never raw node IDs.
    for step in first_path:
        assert "::" not in step.name
        assert step.file_path.endswith(".py")
        assert step.line_number >= 1


def test_route_handler_resolves_to_function_node(tmp_path: Path) -> None:
    files = {
        "web.py": (
            "from flask import Flask\n\n"
            "app = Flask(__name__)\n\n"
            "@app.get('/health')\n"
            "def health() -> str:\n"
            "    return 'ok'\n"
        )
    }
    _, ingestion, graph = _repo(tmp_path, files)
    report = detect_entry_points(ingestion)

    route = next(e for e in report.confirmed if e.kind == "route_handler")
    node_ids = resolve_entry_point_nodes(route, graph)

    assert node_ids == ("web.py::health",)


def test_unresolved_entry_point_yields_empty_walkthrough(tmp_path: Path) -> None:
    _, ingestion, graph = _repo(tmp_path, _APP_FILES)
    orphan = EntryPoint(
        kind="script_candidate",
        name="missing.py",
        file_path="does/not/exist.py",
        line_number=1,
        confidence="best_effort",
    )

    assert resolve_entry_point_nodes(orphan, graph) == ()
    walkthroughs = build_entry_point_walkthroughs([orphan], graph)
    assert walkthroughs[0].paths == ()


def test_entry_point_with_no_internal_calls_yields_empty_paths(
    tmp_path: Path,
) -> None:
    files = {"lonely.py": "x = 1\n"}
    _, ingestion, graph = _repo(tmp_path, files)
    entry = EntryPoint(
        kind="script_candidate",
        name="lonely.py",
        file_path="lonely.py",
        line_number=1,
        confidence="best_effort",
    )

    walkthroughs = build_entry_point_walkthroughs([entry], graph)

    assert walkthroughs[0].paths == ()
