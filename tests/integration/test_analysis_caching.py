"""Integration tests for fingerprint-based analysis caching (Phase 7)."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.services.code_intelligence_service import (
    CodeIntelligenceService,
)


def _seed_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "app.py").write_text(
        "def main() -> None:\n    print('hi')\n",
        encoding="utf-8",
    )


def test_analyze_repository_reuses_cached_analysis(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sample"
    _seed_repo(repo_dir)
    service = CodeIntelligenceService(
        settings=RepositorySettings(metadata_db_path=tmp_path / "repomind.db")
    )

    first = service.analyze_repository(repo_dir, repository_slug="owner__sample")
    second = service.analyze_repository(repo_dir, repository_slug="owner__sample")

    assert second == first


def test_cache_invalidated_when_files_change(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sample"
    _seed_repo(repo_dir)
    service = CodeIntelligenceService(
        settings=RepositorySettings(metadata_db_path=tmp_path / "repomind.db")
    )

    first = service.analyze_repository(repo_dir, repository_slug="owner__sample")
    assert first.stats.total_functions == 1

    (repo_dir / "app.py").write_text(
        "def main() -> None:\n    print('hi')\n\n\ndef helper() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    second = service.analyze_repository(repo_dir, repository_slug="owner__sample")

    assert second.stats.total_functions == 2


def test_force_refresh_bypasses_cache(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sample"
    _seed_repo(repo_dir)
    service = CodeIntelligenceService(
        settings=RepositorySettings(metadata_db_path=tmp_path / "repomind.db")
    )

    service.analyze_repository(repo_dir, repository_slug="owner__sample")
    refreshed = service.analyze_repository(
        repo_dir, repository_slug="owner__sample", force_refresh=True
    )

    assert refreshed.stats.total_functions == 1
