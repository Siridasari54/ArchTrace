"""Tests for entry-point and framework-registration detection."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.analysis.entry_points import detect_entry_points

from tests.unit.explainer.conftest import build_ingestion_result


def _repo(tmp_path: Path, files: dict[str, str]):
    """Write source files into a repo dir and return its ingestion result."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    for rel_path, content in files.items():
        target = repo_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return build_ingestion_result(repo_dir)


def test_detects_main_guard_as_confirmed(tmp_path: Path) -> None:
    result = _repo(
        tmp_path,
        {
            "run.py": (
                "def main() -> None:\n"
                "    print('hi')\n\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            )
        },
    )

    report = detect_entry_points(result)

    assert any(e.kind == "script_main" and e.confidence == "confirmed"
               for e in report.confirmed)


def test_detects_flask_app_and_route_handlers(tmp_path: Path) -> None:
    result = _repo(
        tmp_path,
        {
            "app.py": (
                "from flask import Flask\n\n"
                "app = Flask(__name__)\n\n"
                "@app.get('/health')\n"
                "def health():\n"
                "    return 'ok'\n\n"
                "@app.route('/items', methods=['GET'])\n"
                "def items():\n"
                "    return []\n"
            )
        },
    )

    report = detect_entry_points(result)
    kinds = {e.kind for e in report.confirmed}

    assert "framework_app" in kinds
    routes = [e for e in report.confirmed if e.kind == "route_handler"]
    assert len(routes) == 2
    assert all(e.file_path == "app.py" and e.line_number > 1 for e in routes)
    assert any("/health" in e.detail for e in routes)


def test_detects_fastapi_routes(tmp_path: Path) -> None:
    result = _repo(
        tmp_path,
        {
            "main.py": (
                "from fastapi import FastAPI\n\n"
                "app = FastAPI()\n\n"
                "@app.post('/items')\n"
                "def create_item():\n"
                "    return {}\n"
            )
        },
    )

    report = detect_entry_points(result)

    assert any(e.kind == "framework_app" for e in report.confirmed)
    assert any(
        e.kind == "route_handler" and "POST" not in e.detail
        for e in report.confirmed
    )


def test_detects_router_style_routes(tmp_path: Path) -> None:
    result = _repo(
        tmp_path,
        {
            "api.py": (
                "from fastapi import APIRouter\n\n"
                "router = APIRouter()\n\n"
                "@router.get('/ping')\n"
                "def ping():\n"
                "    return 'pong'\n"
            )
        },
    )

    report = detect_entry_points(result)

    route = next(e for e in report.confirmed if e.kind == "route_handler")
    assert route.name == "ping"
    assert "Router" in route.detail


def test_detects_django_hooks(tmp_path: Path) -> None:
    result = _repo(
        tmp_path,
        {
            "project/urls.py": "urlpatterns = []\n",
            "project/settings.py": "INSTALLED_APPS = []\n",
            "manage.py": (
                "import sys\n"
                "from django.core.management import execute_from_command_line\n"
                "execute_from_command_line(sys.argv)\n"
            ),
        },
    )

    report = detect_entry_points(result)
    kinds = {e.kind for e in report.confirmed}

    assert {"django_urls", "django_settings", "django_management"} <= kinds


def test_detects_langgraph_workflow_nodes(tmp_path: Path) -> None:
    result = _repo(
        tmp_path,
        {
            "workflow.py": (
                "from langgraph.graph import StateGraph\n\n"
                "graph = StateGraph(dict)\n"
                "graph.add_node('fetch', fetch_fn)\n"
                "graph.add_node('summarize', sum_fn)\n"
            )
        },
    )

    report = detect_entry_points(result)
    workflow = next(
        e for e in report.confirmed if e.kind == "langgraph_workflow"
    )

    assert "fetch" in workflow.detail and "summarize" in workflow.detail


def test_streamlit_script_is_best_effort(tmp_path: Path) -> None:
    result = _repo(
        tmp_path, {"dashboard.py": "import streamlit as st\nst.write('hi')\n"}
    )

    report = detect_entry_points(result)

    assert any(
        e.kind == "streamlit_app" and e.confidence == "best_effort"
        for e in report.best_effort
    )


def test_common_script_names_are_best_effort_candidates(tmp_path: Path) -> None:
    result = _repo(tmp_path, {"app.py": "print('hello')\n"})

    report = detect_entry_points(result)

    assert any(
        e.kind == "script_candidate" and e.confidence == "best_effort"
        for e in report.best_effort
    )


def test_plain_library_has_no_confirmed_entry_points(tmp_path: Path) -> None:
    result = _repo(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/core.py": "def helper() -> int:\n    return 1\n",
        },
    )

    report = detect_entry_points(result)

    assert report.confirmed == ()
    assert all(e.confidence == "best_effort" for e in report.entries)


def test_unparseable_files_are_skipped(tmp_path: Path) -> None:
    result = _repo(tmp_path, {"broken.py": "def broken(:\n"})

    report = detect_entry_points(result)

    assert report.entries == ()


def test_function_level_streamlit_import_is_not_an_entry(tmp_path: Path) -> None:
    """A library module that lazily imports streamlit inside a function
    (e.g. to read session_state) is not a Streamlit app entry point."""
    result = _repo(
        tmp_path,
        {
            "pipeline.py": (
                "def query(q):\n"
                "    try:\n"
                "        import streamlit as st\n"
                "        if 'x' in st.session_state:\n"
                "            pass\n"
                "    except Exception:\n"
                "        pass\n"
            )
        },
    )

    report = detect_entry_points(result)

    assert not any(e.kind == "streamlit_app" for e in report.entries)


def test_streamlit_component_module_without_module_calls(tmp_path: Path) -> None:
    """UI helper modules that use st.* only inside functions are not
    runnable app entries."""
    result = _repo(
        tmp_path,
        {
            "widgets.py": (
                "import streamlit as st\n"
                "def render():\n"
                "    st.subheader('Hi')\n"
            )
        },
    )

    report = detect_entry_points(result)

    assert not any(e.kind == "streamlit_app" for e in report.entries)
