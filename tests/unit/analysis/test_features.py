"""Tests for evidence-backed feature detection from entry points."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.analysis.entry_points import detect_entry_points
from repository_intelligence.analysis.features import detect_features
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.services.dependency_service import DependencyService

from tests.unit.explainer.conftest import build_analysis, build_ingestion_result


def _repo(tmp_path: Path, files: dict[str, str]):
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


def test_detect_features_maps_entry_to_traced_functions(tmp_path: Path) -> None:
    _, ingestion, graph = _repo(tmp_path, _APP_FILES)
    report = detect_entry_points(ingestion)

    features = detect_features(report.entries, graph)

    assert features
    script = next(f for f in features if f.kind == "script_main")
    assert script.file_path == "app.py"
    assert script.line_number >= 1
    assert script.confidence == "confirmed"
    joined = " ".join(script.functions)
    assert "main" in joined
    assert "authenticate" in joined
    # Every function label carries a real file:line citation.
    for label in script.functions:
        assert "(" in label and ".py:" in label
    assert "services/auth.py" in script.files


def test_detect_features_marks_best_effort_confidence(tmp_path: Path) -> None:
    files = {"main.py": "print('hi')\n"}
    _, ingestion, graph = _repo(tmp_path, files)
    report = detect_entry_points(ingestion)

    features = detect_features(report.entries, graph)

    best_effort = [f for f in features if f.confidence == "best_effort"]
    assert best_effort, "expected at least one best-effort feature"
    assert all(f.kind_label for f in best_effort)


def test_detect_features_unresolved_entry_has_empty_trace(
    tmp_path: Path,
) -> None:
    _, ingestion, graph = _repo(tmp_path, _APP_FILES)
    from repository_intelligence.analysis.entry_points import EntryPoint

    orphan = EntryPoint(
        kind="script_candidate",
        name="ghost.py",
        file_path="ghost.py",
        line_number=1,
        confidence="best_effort",
    )
    features = detect_features([orphan], graph)

    assert len(features) == 1
    assert features[0].functions == ()
    assert features[0].file_path == "ghost.py"


def test_detect_features_dedupes_identical_entries(tmp_path: Path) -> None:
    _, ingestion, graph = _repo(tmp_path, _APP_FILES)
    report = detect_entry_points(ingestion)
    entries = list(report.entries) + list(report.entries[:1])

    features = detect_features(entries, graph)
    keys = [(f.kind, f.name, f.file_path, f.line_number) for f in features]
    assert len(keys) == len(set(keys))


def test_detect_features_traces_langgraph_node_targets_and_edges(tmp_path: Path) -> None:
    files = {
        "workflow.py": (
            "from langgraph.graph import StateGraph\n\n"
            "def fetch_data(state):\n"
            "    return helper(state)\n\n"
            "def helper(state):\n"
            "    return state\n\n"
            "def summarize(state):\n"
            "    return state\n\n"
            "wf = StateGraph(dict)\n"
            "wf.add_node('fetch', fetch_data)\n"
            "wf.add_node('summarize', summarize)\n"
            "wf.set_entry_point('fetch')\n"
            "wf.add_edge('fetch', 'summarize')\n"
        )
    }
    _, ingestion, graph = _repo(tmp_path, files)
    report = detect_entry_points(ingestion)
    features = detect_features(report.entries, graph)

    wf_feat = next(f for f in features if f.kind == "langgraph_workflow")
    assert wf_feat.flow_edges == ("fetch -> summarize",)
    joined = " ".join(wf_feat.functions)
    assert "fetch_data" in joined
    assert "helper" in joined
    assert "summarize" in joined


def test_detects_custom_fastapi_apirouter_and_include_router(tmp_path: Path) -> None:
    files = {
        "routes.py": (
            "from fastapi import APIRouter, FastAPI\n\n"
            "app = FastAPI()\n"
            "users_api = APIRouter()\n\n"
            "@users_api.get('/users')\n"
            "def list_users():\n"
            "    return []\n\n"
            "app.include_router(users_api, prefix='/v1')\n"
        )
    }
    _, ingestion, graph = _repo(tmp_path, files)
    report = detect_entry_points(ingestion)
    assert any(e.kind == "route_handler" and e.name == "list_users" for e in report.confirmed)
    app_ep = next(e for e in report.confirmed if e.kind == "framework_app")
    assert "/v1" in app_ep.detail
    features = detect_features(report.entries, graph)
    assert any(f.kind == "route_handler" and "list_users" in " ".join(f.functions) for f in features)
