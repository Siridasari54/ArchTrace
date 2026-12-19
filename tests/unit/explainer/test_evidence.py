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
