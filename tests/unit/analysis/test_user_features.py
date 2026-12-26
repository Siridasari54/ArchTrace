"""Tests for user-facing feature discovery and grouping."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.analysis.entry_points import detect_entry_points
from repository_intelligence.analysis.user_features import (
    discover_user_features,
    _is_dev_script,
)
from repository_intelligence.config.settings import RepositorySettings

from tests.unit.explainer.conftest import build_analysis, build_ingestion_result


def _seed_feature_repo(repo_dir: Path) -> None:
    (repo_dir / "api").mkdir(parents=True)
    (repo_dir / "services").mkdir(parents=True)
    (repo_dir / "scripts").mkdir(parents=True)
    (repo_dir / "api" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "services" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "services" / "client.py").write_text(
        "import httpx\n\n"
        "def fetch_status(url: str) -> str:\n"
        "    return httpx.get(url, timeout=5).text\n\n"
        "def unused_admin_call(url: str) -> str:\n"
        "    return httpx.delete(url, timeout=5).text\n",
        encoding="utf-8",
    )
    (repo_dir / "api" / "routes.py").write_text(
        "from fastapi import APIRouter\n"
        "from services.client import fetch_status\n\n"
        "router = APIRouter()\n\n"
        "@router.post('/report')\n"
        "def create_report() -> dict:\n"
        "    return {'status': fetch_status('https://example.com')}\n\n"
        "@router.get('/report/status')\n"
        "def report_status() -> dict:\n"
        "    return {'ok': True}\n\n"
        "@router.get('/health')\n"
        "def health() -> dict:\n"
        "    return {'ok': True}\n",
        encoding="utf-8",
    )
    (repo_dir / "scripts" / "ingest.py").write_text(
        "import sqlite3\n\n"
        "def run() -> None:\n"
        "    sqlite3.connect('app.db').execute('SELECT 1')\n\n"
        "if __name__ == '__main__':\n"
        "    run()\n",
        encoding="utf-8",
    )
    (repo_dir / "scripts" / "seed_data.py").write_text(
        "def seed() -> None:\n"
        "    pass\n\n"
        "if __name__ == '__main__':\n"
        "    seed()\n",
        encoding="utf-8",
    )
    (repo_dir / "tests").mkdir()
    (repo_dir / "tests" / "test_routes.py").write_text(
        "def test_placeholder() -> None:\n"
        "    assert True\n",
        encoding="utf-8",
    )


def _discover(tmp_path: Path):
    repo_dir = tmp_path / "feature-app"
    _seed_feature_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__feature-app")
    settings = RepositorySettings(metadata_db_path=tmp_path / "feat.db")
    from repository_intelligence.services.dependency_service import (
        DependencyService,
    )

    dep_service = DependencyService(settings=settings)
    call_graph, call_sites = dep_service.build_call_graph(repo_dir, analysis)
    report = detect_entry_points(ingestion, settings=settings)
    features = discover_user_features(
        ingestion,
        analysis,
        call_graph=call_graph,
        call_sites=call_sites,
        entry_report=report,
    )
    return features, report


def test_routes_with_same_prefix_remain_separate(tmp_path: Path) -> None:
    features, _ = _discover(tmp_path)

    route_features = [f for f in features if f.entry_kinds == ("route_handler",)]
    assert len(route_features) == 3
    assert all(len(feature.entry_points) == 1 for feature in route_features)
    assert {feature.title_hint for feature in route_features} == {
        "API route /report",
        "API route /report/status",
        "API route /health",
    }


def test_standalone_script_is_not_a_user_feature(
    tmp_path: Path,
) -> None:
    features, _ = _discover(tmp_path)

    script_features = [f for f in features if "script_main" in f.entry_kinds]
    assert not script_features
    assert not any("seed_data" in ep for f in features for ep in f.entry_points)
    assert not any("ingest.py" in ep for f in features for ep in f.entry_points)


def test_external_and_storage_calls_classified(tmp_path: Path) -> None:
    features, _ = _discover(tmp_path)

    route_feature = next(
        f for f in features if any("create_report" in ep for ep in f.entry_points)
    )
    assert any("httpx" in c for c in route_feature.external_calls)

    assert not any("delete" in c for c in route_feature.external_calls)
    assert not any(f.storage_calls for f in features)


def test_feature_steps_and_files_are_verified(tmp_path: Path) -> None:
    features, _ = _discover(tmp_path)

    for feature in features:
        assert feature.steps, f"{feature.title_hint} has no traced steps"
        assert feature.files
        assert feature.entry_points

    route_feature = next(
        f for f in features if any("create_report" in ep for ep in f.entry_points)
    )
    assert any("create_report" in s for s in route_feature.steps)
    assert any("fetch_status" in s for s in route_feature.steps)


def test_no_call_graph_returns_empty(tmp_path: Path) -> None:
    repo_dir = tmp_path / "bare"
    repo_dir.mkdir()
    (repo_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__bare")
    settings = RepositorySettings(metadata_db_path=tmp_path / "bare.db")
    report = detect_entry_points(ingestion, settings=settings)

    features = discover_user_features(
        ingestion,
        analysis,
        call_graph=None,
        call_sites=[],
        entry_report=report,
    )
    assert features == ()


def test_is_dev_script_prefixes() -> None:
    from repository_intelligence.analysis.entry_points import EntryPoint

    def entry(path: str) -> EntryPoint:
        return EntryPoint(
            kind="script_main",
            name="main",
            file_path=path,
            line_number=1,
            detail="__main__ guard",
            confidence="confirmed",
        )

    assert _is_dev_script(entry("scripts/seed_data.py"))
    assert _is_dev_script(entry("eval_bench.py"))
    assert _is_dev_script(entry("test_smoke.py"))
    assert _is_dev_script(entry("scripts/ingest.py"))
