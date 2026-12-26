"""Tests for deterministic repository evidence collection."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.explainer import collect_project_evidence

from .conftest import build_analysis, build_ingestion_result, seed_repo


def test_collect_project_evidence_from_seeded_repo(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sample-app"
    seed_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir)

    evidence = collect_project_evidence(ingestion, analysis)

    assert evidence.repository_slug == "octocat__sample-app"
    assert evidence.repo_url == "https://github.com/octocat/sample-app"
    assert evidence.total_files == analysis.stats.total_files
    assert evidence.total_functions == analysis.stats.total_functions
    assert evidence.total_classes == 1
    assert evidence.total_methods == 1
    assert evidence.total_imports == analysis.stats.total_imports

    dir_map = dict(evidence.top_level_dirs)
    assert dir_map.get("services") == 1
    assert dir_map.get("models") == 1
    assert dir_map.get("(root)") >= 1

    import_map = dict(evidence.top_imports)
    assert "models.user" in import_map
    assert "services.auth" in import_map

    assert "app.py" in evidence.entry_point_candidates
    dep_paths = {path for path, _ in evidence.dependency_files}
    assert "requirements.txt" in dep_paths
    assert any("requests==2.31.0" in content for _, content in evidence.dependency_files)

    assert "Sample App" in evidence.readme_excerpt

    important_paths = {item.file_path for item in evidence.important_files}
    assert "app.py" in important_paths
    assert all(item.reason for item in evidence.important_files)


def test_evidence_finds_nested_dependency_and_doc_files(tmp_path: Path) -> None:
    repo_dir = tmp_path / "nested-app"
    (repo_dir / "backend" / "pkg").mkdir(parents=True)
    (repo_dir / "web").mkdir()
    (repo_dir / "backend" / "pkg" / "requirements.txt").write_text(
        "flask==3.0.0\n", encoding="utf-8"
    )
    (repo_dir / "web" / "package.json").write_text(
        '{"name": "web"}\n', encoding="utf-8"
    )
    (repo_dir / "web" / "README.md").write_text(
        "# Web frontend\n", encoding="utf-8"
    )
    (repo_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__nested-app")

    evidence = collect_project_evidence(ingestion, analysis)

    dep_paths = {path for path, _ in evidence.dependency_files}
    assert "backend/pkg/requirements.txt" in dep_paths
    assert "web/package.json" in dep_paths
    # Nested README is discovered when no root README exists.
    assert "Web frontend" in evidence.readme_excerpt


def test_evidence_ignores_dependency_files_in_ignored_dirs(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "ignored-deps"
    (repo_dir / ".venv" / "lib").mkdir(parents=True)
    (repo_dir / ".venv" / "lib" / "requirements.txt").write_text(
        "secret==1.0\n", encoding="utf-8"
    )
    (repo_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__ignored-deps")

    evidence = collect_project_evidence(ingestion, analysis)

    assert evidence.dependency_files == ()


def test_evidence_handles_missing_docs_and_deps(tmp_path: Path) -> None:
    repo_dir = tmp_path / "bare"
    repo_dir.mkdir()
    (repo_dir / "mod.py").write_text("x = 1\n", encoding="utf-8")
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__bare")

    evidence = collect_project_evidence(ingestion, analysis)

    assert evidence.readme_excerpt == ""
    assert evidence.dependency_files == ()
    assert evidence.entry_point_candidates == ()
    assert evidence.important_files == ()
    assert evidence.module_dependency_edges == 0


def test_evidence_includes_execution_flows_and_module_connections(
    tmp_path: Path,
) -> None:
    from repository_intelligence.config.settings import RepositorySettings
    from repository_intelligence.services.dependency_service import (
        DependencyService,
    )

    repo_dir = tmp_path / "flow-app"
    (repo_dir / "pkg" / "core").mkdir(parents=True)
    (repo_dir / "pkg" / "api").mkdir(parents=True)
    (repo_dir / "pkg" / "core" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "pkg" / "api" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "pkg" / "core" / "logic.py").write_text(
        "def process(x: int) -> int:\n    return x * 2\n",
        encoding="utf-8",
    )
    (repo_dir / "pkg" / "api" / "routes.py").write_text(
        "from pkg.core.logic import process\n\n"
        "def handle() -> int:\n    return process(21)\n",
        encoding="utf-8",
    )
    (repo_dir / "main.py").write_text(
        "from pkg.api.routes import handle\n\n"
        "if __name__ == '__main__':\n    print(handle())\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__flow-app")
    settings = RepositorySettings(metadata_db_path=tmp_path / "dep.db")
    dep_service = DependencyService(settings=settings)
    file_graph = dep_service.build_file_dependency_graph(analysis)
    call_graph, _ = dep_service.build_call_graph(repo_dir, analysis)

    evidence = collect_project_evidence(
        ingestion,
        analysis,
        settings=settings,
        file_graph=file_graph,
        call_graph=call_graph,
    )

    assert evidence.execution_flows, "expected traced execution flows"
    assert any("main.py" in flow for flow in evidence.execution_flows)
    assert any("handle" in flow or "process" in flow for flow in evidence.execution_flows)
    assert evidence.module_connections, "expected module dependency edges"
    assert any("->" in edge for edge in evidence.module_connections)


def test_evidence_notable_imports_excludes_stdlib_and_internal(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "imports-app"
    repo_dir.mkdir()
    (repo_dir / "helper.py").write_text("X = 1\n", encoding="utf-8")
    (repo_dir / "main.py").write_text(
        "import os\nimport helper\nimport requests\nimport fastapi\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__imports-app")

    evidence = collect_project_evidence(ingestion, analysis)

    notable = dict(evidence.notable_imports)
    assert "requests" in notable
    assert "fastapi" in notable
    assert "os" not in notable
    assert "helper" not in notable


def test_evidence_key_classes_carry_locations(tmp_path: Path) -> None:
    repo_dir = tmp_path / "classes-app"
    repo_dir.mkdir()
    (repo_dir / "models.py").write_text(
        "class User:\n"
        "    def save(self) -> None:\n"
        "        pass\n\n"
        "class Order:\n"
        "    pass\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__classes-app")

    evidence = collect_project_evidence(ingestion, analysis)

    names = {cls.name for cls in evidence.key_classes}
    assert {"User", "Order"} <= names
    user = next(cls for cls in evidence.key_classes if cls.name == "User")
    assert user.file_path == "models.py"
    assert user.line_number == 1
    assert user.method_count == 1


def test_collect_module_evidence_groups_files_and_functions(tmp_path: Path) -> None:
    from repository_intelligence.explainer.evidence import (
        collect_module_evidence,
    )
    from repository_intelligence.insights.architecture import module_key

    repo_dir = tmp_path / "mod-app"
    (repo_dir / "pkg" / "core").mkdir(parents=True)
    (repo_dir / "pkg" / "core" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "pkg" / "core" / "logic.py").write_text(
        "def process(x: int) -> int:\n    return x * 2\n",
        encoding="utf-8",
    )
    (repo_dir / "main.py").write_text(
        "from pkg.core.logic import process\n\n"
        "def main() -> None:\n    print(process(1))\n",
        encoding="utf-8",
    )
    analysis = build_analysis(repo_dir, slug="octocat__mod-app")

    modules = collect_module_evidence(analysis, key_fn=module_key)

    names = {m.name for m in modules}
    assert "main" in names or "pkg" in names
    core = next((m for m in modules if "process" in {f.name for f in m.functions}), None)
    assert core is not None
    assert any("process" in f.name for f in core.functions)
    assert core.files


def test_evidence_includes_features_tech_usage_and_integrations(
    tmp_path: Path,
) -> None:
    """Guide evidence gains features, per-module usage, and call sites."""
    from repository_intelligence.config.settings import RepositorySettings
    from repository_intelligence.services.dependency_service import (
        DependencyService,
    )

    repo_dir = tmp_path / "guide-app"
    repo_dir.mkdir()
    (repo_dir / "worker.py").write_text(
        "import sqlite3\n"
        "import requests\n\n"
        "def fetch_and_store(url: str) -> str:\n"
        "    body = requests.get(url, timeout=5).text\n"
        "    conn = sqlite3.connect('app.db')\n"
        "    conn.execute('INSERT INTO t VALUES (?)', (body,))\n"
        "    return body\n\n"
        "if __name__ == '__main__':\n"
        "    fetch_and_store('https://example.com')\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__guide-app")
    settings = RepositorySettings(metadata_db_path=tmp_path / "guide.db")
    dep_service = DependencyService(settings=settings)
    call_graph, call_sites = dep_service.build_call_graph(repo_dir, analysis)

    evidence = collect_project_evidence(
        ingestion,
        analysis,
        settings=settings,
        call_graph=call_graph,
        call_sites=call_sites,
    )

    assert evidence.user_features, "expected at least one user-facing feature"
    feature = evidence.user_features[0]
    assert feature.files
    assert feature.steps

    usage = dict(evidence.technology_usage)
    assert "requests" in usage
    assert "worker.py" in usage["requests"]

    integrations = " ".join(evidence.integration_calls)
    assert "storage:" in integrations and "sqlite3" in integrations
    assert "external:" in integrations and "requests" in integrations


def test_evidence_without_call_sites_leaves_feature_fields_empty(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "plain-app"
    seed_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir)

    evidence = collect_project_evidence(ingestion, analysis)

    assert evidence.user_features == ()
    assert evidence.integration_calls == ()


def test_evidence_collects_placeholder_signals_and_code_excerpts(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "stub-app"
    repo_dir.mkdir()
    (repo_dir / "main.py").write_text(
        "def main() -> None:\n"
        "    print('hi')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (repo_dir / "parser.py").write_text(
        "def parse_pdf(path: str) -> str:\n"
        "    # Placeholder: real parsing not implemented yet\n"
        "    raise NotImplementedError('PDF parsing is not implemented')\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__stub-app")

    evidence = collect_project_evidence(ingestion, analysis)

    assert evidence.code_excerpts, "expected code excerpts for entry files"
    assert any("main.py" in label for label, _ in evidence.code_excerpts)
    signals = " ".join(evidence.placeholder_signals)
    assert "NotImplementedError" in signals or "not implemented" in signals.lower()
    assert "parser.py" in signals
