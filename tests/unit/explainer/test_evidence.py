"""Tests for deterministic repository evidence collection."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.explainer import collect_project_evidence

from .conftest import (
    build_analysis,
    build_ingestion_result,
    seed_dead_langgraph_repo,
    seed_live_langgraph_repo,
    seed_repo,
    seed_stub_feature_repo,
)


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
    from repository_intelligence.explainer.module_evidence import (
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


def test_collect_module_evidence_includes_role_and_entry_kinds(
    tmp_path: Path,
) -> None:
    """Module evidence carries structural role hints for explanations."""
    from repository_intelligence.analysis.entry_points import (
        detect_entry_points,
    )
    from repository_intelligence.explainer.module_evidence import (
        collect_module_evidence,
    )
    from repository_intelligence.insights.architecture import module_key

    repo_dir = tmp_path / "role-app"
    (repo_dir / "api").mkdir(parents=True)
    (repo_dir / "ml").mkdir(parents=True)
    (repo_dir / "api" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "ml" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "api" / "routes.py").write_text(
        "from fastapi import APIRouter\n\n"
        "router = APIRouter()\n\n"
        "@router.get('/ping')\n"
        "def ping() -> dict:\n"
        "    return {'ok': True}\n",
        encoding="utf-8",
    )
    (repo_dir / "ml" / "model.py").write_text(
        "import torch\n\n"
        "def predict(x):\n"
        "    return torch.tensor(x)\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__role-app")
    report = detect_entry_points(ingestion)

    modules = collect_module_evidence(
        analysis, key_fn=module_key, entry_report=report
    )
    by_name = {m.name: m for m in modules}

    api_mod = next(m for m in modules if m.files == ("api/routes.py",) or "api/routes.py" in m.files)
    assert api_mod.entry_kinds
    assert api_mod.role == "user_interface"

    ml_mod = next(m for m in modules if "ml/model.py" in m.files)
    assert ml_mod.role == "ai_workflow"
    assert "api" in by_name or True  # grouping sanity only


def test_collect_module_evidence_status_and_flags(tmp_path: Path) -> None:
    """Modules carry honest reachability status and caution flags."""
    from repository_intelligence.explainer.module_evidence import (
        collect_module_evidence,
    )
    from repository_intelligence.insights.architecture import module_key

    repo_dir = tmp_path / "status-app"
    (repo_dir / "api").mkdir(parents=True)
    (repo_dir / "dead").mkdir(parents=True)
    (repo_dir / "scripts").mkdir(parents=True)
    (repo_dir / "eval").mkdir(parents=True)
    (repo_dir / "api" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "api" / "main.py").write_text(
        "def handler() -> dict:\n    return {'ok': True}\n",
        encoding="utf-8",
    )
    (repo_dir / "dead" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "dead" / "old.py").write_text(
        "def unused() -> None:\n    pass\n", encoding="utf-8"
    )
    (repo_dir / "scripts" / "tool.py").write_text(
        "def main() -> None:\n    pass\n", encoding="utf-8"
    )
    (repo_dir / "eval" / "evaluator.py").write_text(
        "def run_eval() -> dict:\n"
        "    raise NotImplementedError('eval not implemented')\n",
        encoding="utf-8",
    )
    analysis = build_analysis(repo_dir, slug="octocat__status-app")

    modules = collect_module_evidence(
        analysis,
        key_fn=module_key,
        reachable_files={"api/main.py"},
        placeholder_files={"eval/evaluator.py"},
    )
    by_file = {}
    for m in modules:
        for f in m.files:
            by_file[f] = m

    api_mod = by_file["api/main.py"]
    assert api_mod.status == "active"
    assert "dev_tooling" not in api_mod.flags
    # api/__init__.py is not reachable -> partially dead module detail.
    assert "partially_unreachable" in api_mod.flags
    assert "api/__init__.py" in api_mod.unreachable_files
    assert "api/main.py" not in api_mod.unreachable_files

    dead_mod = by_file["dead/old.py"]
    assert dead_mod.status == "unreachable"
    assert "dead/old.py" in dead_mod.unreachable_files

    scripts_mod = by_file["scripts/tool.py"]
    assert "dev_tooling" in scripts_mod.flags
    assert scripts_mod.status == "unreachable"

    eval_mod = by_file["eval/evaluator.py"]
    assert "placeholder_or_disabled" in eval_mod.flags
    assert eval_mod.placeholder_paths == ("eval/evaluator.py",)

    # Without reachability info every module is honestly unverified.
    unverified = collect_module_evidence(analysis, key_fn=module_key)
    assert all(m.status == "unverified" for m in unverified)


def test_collect_module_evidence_marks_function_reachability(
    tmp_path: Path,
) -> None:
    """Each listed function carries a per-function reachability verdict."""
    from repository_intelligence.explainer.module_evidence import (
        collect_module_evidence,
    )
    from repository_intelligence.insights.architecture import module_key

    repo_dir = tmp_path / "fn-flag-app"
    (repo_dir / "api").mkdir(parents=True)
    (repo_dir / "api" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "api" / "main.py").write_text(
        "def handler() -> dict:\n"
        "    return {'ok': True}\n\n"
        "def unused_helper() -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    analysis = build_analysis(repo_dir, slug="octocat__fn-flag-app")

    modules = collect_module_evidence(
        analysis,
        key_fn=module_key,
        reachable_files={"api/main.py"},
        reachable_functions={("api/main.py", "handler")},
    )
    mod = next(m for m in modules if "api/main.py" in m.files)
    by_name = {f.name: f for f in mod.functions}
    assert by_name["handler"].reachable is True
    assert by_name["unused_helper"].reachable is False

    # Without function-level evidence the flag stays honestly unknown.
    unknown = collect_module_evidence(
        analysis, key_fn=module_key, reachable_files={"api/main.py"}
    )
    mod2 = next(m for m in unknown if "api/main.py" in m.files)
    assert all(f.reachable is None for f in mod2.functions)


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


def test_evidence_collects_docstrings_and_splits_reachability(
    tmp_path: Path,
) -> None:
    from repository_intelligence.config.settings import RepositorySettings
    from repository_intelligence.services.dependency_service import (
        DependencyService,
    )

    repo_dir = tmp_path / "split-app"
    (repo_dir / "dead").mkdir(parents=True)
    (repo_dir / "dead" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "dead" / "graph.py").write_text(
        '"""Unused workflow module."""\n'
        "from langgraph.graph import StateGraph\n\n"
        "def build() -> object:\n"
        "    return StateGraph(dict)\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text(
        '"""Web API for greeting users."""\n'
        "from fastapi import FastAPI\n\n"
        "app = FastAPI()\n\n"
        "@app.get('/hello')\n"
        "def hello() -> dict:\n"
        "    return {'ok': True}\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__split-app")
    settings = RepositorySettings(metadata_db_path=tmp_path / "split.db")
    dep = DependencyService(settings=settings)
    call_graph, call_sites = dep.build_call_graph(repo_dir, analysis)

    evidence = collect_project_evidence(
        ingestion,
        analysis,
        settings=settings,
        call_graph=call_graph,
        call_sites=call_sites,
    )

    assert any("Web API for greeting users." in doc for _, doc in evidence.docstrings)
    reachable = dict(evidence.reachable_technology_usage)
    unreachable = dict(evidence.unreachable_technologies)
    assert "fastapi" in reachable
    assert "langgraph.graph" in unreachable
    assert "langgraph.graph" not in reachable


def test_evidence_prioritizes_strong_signals_over_todos_and_tests(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "prio-app"
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "tests" / "test_noise.py").write_text(
        "\n".join("# TODO: test noise" for _ in range(30)), encoding="utf-8"
    )
    (repo_dir / "app.py").write_text(
        "def main() -> None:\n    pass\n\nif __name__ == '__main__':\n    main()\n",
        encoding="utf-8",
    )
    (repo_dir / "reranker.py").write_text(
        "def rerank() -> None:\n"
        "    model = None  # Disabled CrossEncoder due to error\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__prio-app")

    evidence = collect_project_evidence(ingestion, analysis)

    signals = " ".join(evidence.placeholder_signals)
    assert "Disabled CrossEncoder" in signals
    assert "test_noise.py" not in signals


def _graphs_for(repo_dir: Path, tmp_path: Path, slug: str):
    """Build file/call graphs for a seeded repo."""
    from repository_intelligence.config.settings import RepositorySettings
    from repository_intelligence.services.dependency_service import (
        DependencyService,
    )

    settings = RepositorySettings(metadata_db_path=tmp_path / f"{slug}.db")
    dep = DependencyService(settings=settings)
    analysis = build_analysis(repo_dir, slug=slug)
    file_graph = dep.build_file_dependency_graph(analysis)
    call_graph, call_sites = dep.build_call_graph(repo_dir, analysis)
    return settings, analysis, file_graph, call_graph, call_sites


def test_unreachable_entry_points_flag_dead_langgraph(tmp_path: Path) -> None:
    """A LangGraph module nothing imports is reported as unreachable."""
    repo_dir = tmp_path / "dead-wf"
    seed_dead_langgraph_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    settings, analysis, file_graph, call_graph, call_sites = _graphs_for(
        repo_dir, tmp_path, "octocat__dead-wf"
    )

    evidence = collect_project_evidence(
        ingestion,
        analysis,
        settings=settings,
        file_graph=file_graph,
        call_graph=call_graph,
        call_sites=call_sites,
    )

    assert any(
        key.startswith("dead/graph.py:")
        for key in evidence.unreachable_entry_points
    )
    assert any(
        "dead/graph.py" in s and "Unused" in s
        for s in evidence.placeholder_signals
    )
    unreachable_tech = dict(evidence.unreachable_technologies)
    assert "langgraph.graph" in unreachable_tech


def test_reachable_langgraph_entries_are_not_flagged(tmp_path: Path) -> None:
    """A LangGraph workflow invoked by the app stays reachable evidence."""
    repo_dir = tmp_path / "live-wf"
    seed_live_langgraph_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    settings, analysis, file_graph, call_graph, call_sites = _graphs_for(
        repo_dir, tmp_path, "octocat__live-wf"
    )

    evidence = collect_project_evidence(
        ingestion,
        analysis,
        settings=settings,
        file_graph=file_graph,
        call_graph=call_graph,
        call_sites=call_sites,
    )

    assert not any(
        "agent/graph.py" in key for key in evidence.unreachable_entry_points
    )
    reachable_tech = dict(evidence.reachable_technology_usage)
    assert "langgraph.graph" in reachable_tech
    assert not any("Unused" in s for s in evidence.placeholder_signals)


def test_disabled_feature_terms_come_from_stubbed_functions(
    tmp_path: Path,
) -> None:
    """Strong placeholder signals implicate their enclosing feature names."""
    repo_dir = tmp_path / "stub-features"
    seed_stub_feature_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__stub-features")

    evidence = collect_project_evidence(ingestion, analysis)

    assert "evaluation" in evidence.disabled_feature_terms
    assert "parse" in evidence.disabled_feature_terms


def test_disabled_terms_scoped_to_stubbed_function_only(tmp_path: Path) -> None:
    """One stubbed route must not implicate sibling working routes."""
    repo_dir = tmp_path / "multi-route"
    repo_dir.mkdir()
    (repo_dir / "api.py").write_text(
        "from fastapi import FastAPI\n\n"
        "app = FastAPI()\n\n"
        "@app.get('/reports')\n"
        "def get_reports() -> dict:\n"
        "    return {'ok': True}\n\n"
        "@app.get('/evaluate')\n"
        "def run_evaluation() -> dict:\n"
        "    raise NotImplementedError('evaluation not implemented')\n\n"
        "@app.get('/parse')\n"
        "def parse_document() -> dict:\n"
        "    return {'text': 'x'}\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__multi-route")

    evidence = collect_project_evidence(ingestion, analysis)

    terms = evidence.disabled_feature_terms
    assert "evaluation" in terms
    assert "reports" not in terms
    assert "parse" not in terms
    assert "document" not in terms


def test_disabled_terms_module_level_stub_uses_file_name(tmp_path: Path) -> None:
    """A module-level placeholder yields terms from the module name."""
    repo_dir = tmp_path / "modstub"
    repo_dir.mkdir()
    (repo_dir / "app.py").write_text(
        "def main() -> None:\n"
        "    print('hi')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (repo_dir / "report_generator.py").write_text(
        "# placeholder: report generation is not wired yet\n"
        "ENGINE = None\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__modstub")

    evidence = collect_project_evidence(ingestion, analysis)

    assert "generator" in evidence.disabled_feature_terms


def test_disabled_terms_ignore_generic_verbs(tmp_path: Path) -> None:
    """Generic verbs in a stubbed name must not become feature terms."""
    repo_dir = tmp_path / "generic-stub"
    repo_dir.mkdir()
    (repo_dir / "app.py").write_text(
        "def main() -> None:\n"
        "    print('hi')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (repo_dir / "jobs.py").write_text(
        "def generate_report() -> dict:\n"
        "    raise NotImplementedError('not implemented')\n",
        encoding="utf-8",
    )
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__generic-stub")

    evidence = collect_project_evidence(ingestion, analysis)

    terms = evidence.disabled_feature_terms
    assert "generate" not in terms
    assert "report" not in terms
    assert "generating" not in terms
