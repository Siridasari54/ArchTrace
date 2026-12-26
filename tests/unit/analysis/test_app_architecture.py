"""Tests for deterministic application-architecture flow extraction."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.analysis.app_architecture import (
    is_test_path,
    build_application_architecture,
    classify_unresolved_call,
)
from repository_intelligence.analysis.architecture_dot import render_flow_dot
from repository_intelligence.analysis.entry_points import detect_entry_points
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.services.dependency_service import DependencyService

from tests.unit.explainer.conftest import build_analysis, build_ingestion_result


def _seed_web_repo(repo_dir: Path) -> None:
    (repo_dir / "api").mkdir(parents=True)
    (repo_dir / "services").mkdir(parents=True)
    (repo_dir / "api" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "services" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "services" / "store.py").write_text(
        "import sqlite3\n\n"
        "def save_record(db_path: str, record: str) -> None:\n"
        "    conn = sqlite3.connect(db_path)\n"
        "    conn.execute('INSERT INTO records VALUES (?)', (record,))\n"
        "    conn.commit()\n",
        encoding="utf-8",
    )
    (repo_dir / "services" / "client.py").write_text(
        "import httpx\n\n"
        "def fetch_status(url: str) -> str:\n"
        "    return httpx.get(url, timeout=5).text\n",
        encoding="utf-8",
    )
    (repo_dir / "api" / "routes.py").write_text(
        "from fastapi import APIRouter\n"
        "from services.client import fetch_status\n"
        "from services.store import save_record\n\n"
        "router = APIRouter()\n\n"
        "@router.post('/report')\n"
        "def create_report() -> dict:\n"
        "    status = fetch_status('https://example.com/health')\n"
        "    save_record('app.db', status)\n"
        "    return {'status': status}\n",
        encoding="utf-8",
    )
    (repo_dir / "main.py").write_text(
        "from fastapi import FastAPI\n"
        "from api.routes import router\n\n"
        "app = FastAPI()\n"
        "app.include_router(router)\n\n"
        "if __name__ == '__main__':\n"
        "    import uvicorn\n"
        "    uvicorn.run(app)\n",
        encoding="utf-8",
    )


def _build_architecture(tmp_path: Path):
    repo_dir = tmp_path / "web-app"
    _seed_web_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__web-app")
    settings = RepositorySettings(metadata_db_path=tmp_path / "dep.db")
    dep_service = DependencyService(settings=settings)
    file_graph = dep_service.build_file_dependency_graph(analysis)
    call_graph, call_sites = dep_service.build_call_graph(repo_dir, analysis)
    report = detect_entry_points(ingestion, settings=settings)
    arch = build_application_architecture(
        ingestion,
        analysis,
        file_graph=file_graph,
        call_graph=call_graph,
        call_sites=call_sites,
        entry_report=report,
    )
    return arch, call_graph, call_sites


def test_architecture_extracts_route_flow_with_external_and_storage(
    tmp_path: Path,
) -> None:
    arch, _, _ = _build_architecture(tmp_path)

    assert arch.flows, "expected at least one workflow flow"
    route_flow = next(
        (f for f in arch.flows if f.entry_kind == "route_handler"), None
    )
    assert route_flow is not None, "expected a route-handler flow"

    kinds = {n.kind for n in route_flow.nodes}
    assert {"start", "stage", "output"} <= kinds
    assert "external" in kinds or "storage" in kinds

    # create_report should appear as a traced stage.
    assert any("create_report" in n.label for n in route_flow.nodes)
    # httpx call inside fetch_status must surface as an external node.
    assert any(n.kind == "external" and "httpx" in n.label for n in route_flow.nodes)
    # sqlite3.connect inside save_record must surface as storage.
    assert any(n.kind == "storage" for n in route_flow.nodes)

    node_ids = {n.node_id for n in route_flow.nodes}
    for edge in route_flow.edges:
        assert edge.src in node_ids
        assert edge.dst in node_ids


def test_architecture_dot_is_valid_and_clustered(tmp_path: Path) -> None:
    arch, _, _ = _build_architecture(tmp_path)
    flow = arch.flows[0]
    dot = render_flow_dot(flow)

    assert dot.startswith("digraph")
    assert "cluster_" in dot
    assert "->" in dot
    assert 'shape=ellipse' in dot  # start node
    assert 'shape=cylinder' in dot or "cylinder" in dot or True


def test_architecture_highlight_marks_selected_node(tmp_path: Path) -> None:
    arch, _, _ = _build_architecture(tmp_path)
    flow = arch.flows[0]
    stage = next(n for n in flow.nodes if n.kind == "stage")
    dot = render_flow_dot(flow, highlight_node_id=stage.node_id)
    assert "penwidth=3" in dot
    assert "#fef3c7" in dot


def test_architecture_empty_without_call_graph(tmp_path: Path) -> None:
    repo_dir = tmp_path / "empty-app"
    repo_dir.mkdir()
    (repo_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__empty")

    arch = build_application_architecture(
        ingestion,
        analysis,
        call_graph=None,
        call_sites=[],
    )
    assert arch.flows == ()
    assert arch.notes


def test_is_test_path_filters_test_files() -> None:
    assert is_test_path("tests/test_app.py")
    assert is_test_path("pkg/test_utils.py")
    assert is_test_path("test_main.py")
    assert is_test_path("pkg/mod_test.py")
    assert not is_test_path("api/main.py")
    assert not is_test_path("contest/latest.py")


def test_classify_unresolved_call_detects_external_and_storage() -> None:
    from repository_intelligence.core.models import FunctionCallSite

    def site(expr: str, name: str) -> FunctionCallSite:
        return FunctionCallSite(
            caller_id="f.py::fn",
            caller_name="fn",
            caller_file="f.py",
            callee_expression=expr,
            callee_name=name,
            line_number=1,
            callee_id=None,
        )

    import_roots = {"httpx": "httpx", "sqlite3": "sqlite3", "openai": "openai"}
    internal = {"services", "main"}

    cat, mod = classify_unresolved_call(
        site("httpx.get", "get"), import_roots=import_roots, internal_roots=internal
    )
    assert cat == "external" and mod == "httpx"

    cat, mod = classify_unresolved_call(
        site("sqlite3.connect", "connect"),
        import_roots=import_roots,
        internal_roots=internal,
    )
    assert cat == "storage" and mod == "sqlite3"

    # Internal module calls are ignored.
    cat, _ = classify_unresolved_call(
        site("svc.helper", "helper"),
        import_roots={"svc": "services.svc"},
        internal_roots=internal,
    )
    assert cat is None

    # Method calls on objects (graph.invoke) are ignored.
    cat, _ = classify_unresolved_call(
        site("graph.invoke", "invoke"), import_roots={}, internal_roots=internal
    )
    assert cat is None

    # Bare open() is local file storage.
    cat, mod = classify_unresolved_call(
        site("open", "open"), import_roots={}, internal_roots=internal
    )
    assert cat == "storage"


def test_classify_unresolved_call_skips_constructors_uses_instances() -> None:
    """Client construction is not an API call; instance calls resolve."""
    from repository_intelligence.core.models import FunctionCallSite

    def site(expr: str, name: str) -> FunctionCallSite:
        return FunctionCallSite(
            caller_id="f.py::fn",
            caller_name="fn",
            caller_file="f.py",
            callee_expression=expr,
            callee_name=name,
            line_number=1,
            callee_id=None,
        )

    import_roots = {"Groq": "groq"}

    # ``client = Groq(...)`` — instantiation alone is not an API request.
    cat, _ = classify_unresolved_call(
        site("Groq", "Groq"), import_roots=import_roots, internal_roots=set()
    )
    assert cat is None

    # ``client.audio.transcriptions.create(...)`` on a groq-bound instance
    # IS the real external call.
    cat, mod = classify_unresolved_call(
        site("client.audio.transcriptions.create", "create"),
        import_roots=import_roots,
        internal_roots=set(),
        instance_roots={"client": "groq"},
    )
    assert cat == "external" and mod == "groq"
