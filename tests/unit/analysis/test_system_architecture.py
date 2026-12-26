"""Tests for system-level architecture extraction and DOT rendering."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.analysis.architecture_dot import render_system_dot
from repository_intelligence.analysis.system_architecture import (
    build_system_architecture,
)
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.services.dependency_service import DependencyService

from tests.unit.explainer.conftest import (
    build_analysis,
    build_ingestion_result,
    seed_repo,
)


def _build(tmp_path: Path, slug: str = "octocat__sys-app"):
    repo_dir = tmp_path / "sys-app"
    seed_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug=slug)
    settings = RepositorySettings(metadata_db_path=tmp_path / "sys.db")
    dep_service = DependencyService(settings=settings)
    file_graph = dep_service.build_file_dependency_graph(analysis)
    call_graph, call_sites = dep_service.build_call_graph(repo_dir, analysis)
    return ingestion, analysis, file_graph, call_graph, call_sites, settings


def test_system_architecture_groups_modules_and_import_edges(
    tmp_path: Path,
) -> None:
    ingestion, analysis, file_graph, call_graph, call_sites, settings = _build(
        tmp_path
    )

    arch = build_system_architecture(
        ingestion,
        analysis,
        file_graph=file_graph,
        call_graph=call_graph,
        call_sites=call_sites,
    )

    labels = {c.label for c in arch.components}
    assert {"app", "services", "models"} <= labels
    assert all(c.files for c in arch.components)

    # app.py imports services.auth; services/auth.py imports models.user.
    kinds = {(e.src, e.dst, e.kind) for e in arch.edges}
    comp_of = {c.label: c.component_id for c in arch.components}
    assert (comp_of["app"], comp_of["services"], "import") in kinds
    assert (comp_of["services"], comp_of["models"], "import") in kinds


def test_system_architecture_adds_external_and_storage_components(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "sys-app"
    repo_dir.mkdir()
    (repo_dir / "worker.py").write_text(
        "import sqlite3\n"
        "import requests\n\n"
        "def run() -> str:\n"
        "    body = requests.get('https://example.com').text\n"
        "    sqlite3.connect('app.db').execute('SELECT 1')\n"
        "    return body\n\n"
        "if __name__ == '__main__':\n"
        "    run()\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__sys-app2")
    settings = RepositorySettings(metadata_db_path=tmp_path / "sys2.db")
    dep_service = DependencyService(settings=settings)
    file_graph = dep_service.build_file_dependency_graph(analysis)
    call_graph, call_sites = dep_service.build_call_graph(repo_dir, analysis)

    arch = build_system_architecture(
        ingestion,
        analysis,
        file_graph=file_graph,
        call_graph=call_graph,
        call_sites=call_sites,
    )

    roles = {c.role for c in arch.components}
    assert "external" in roles
    assert "storage" in roles
    call_edges = [e for e in arch.edges if e.kind == "calls"]
    assert call_edges, "expected module -> external/storage call edges"
    worker = next(c for c in arch.components if c.label == "worker")
    assert worker.external_calls
    assert worker.storage_calls


def test_system_architecture_excludes_test_only_modules(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sys-app"
    seed_repo(repo_dir)
    (repo_dir / "tests").mkdir()
    (repo_dir / "tests" / "test_auth.py").write_text(
        "def test_x() -> None:\n    assert True\n", encoding="utf-8"
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__sys-app3")
    settings = RepositorySettings(metadata_db_path=tmp_path / "sys3.db")
    dep_service = DependencyService(settings=settings)
    file_graph = dep_service.build_file_dependency_graph(analysis)

    arch = build_system_architecture(
        ingestion, analysis, file_graph=file_graph
    )

    assert all("test" not in c.label.lower() for c in arch.components)


def test_render_system_dot_produces_digraph(tmp_path: Path) -> None:
    ingestion, analysis, file_graph, call_graph, call_sites, _ = _build(tmp_path)
    arch = build_system_architecture(
        ingestion,
        analysis,
        file_graph=file_graph,
        call_graph=call_graph,
        call_sites=call_sites,
    )

    dot = render_system_dot(arch)

    assert dot.startswith('digraph "system"')
    assert "->" in dot
    for component in arch.components:
        assert f'"{component.component_id}"' in dot
