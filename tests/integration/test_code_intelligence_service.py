"""Integration tests for the Phase 2 CodeIntelligenceService workflow."""

from __future__ import annotations

from pathlib import Path

import pytest

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import RepositoryNotFoundError
from repository_intelligence.services.code_intelligence_service import (
    CodeIntelligenceService,
)


def _seed_python_project(repo_dir: Path) -> None:
    (repo_dir / "models").mkdir(parents=True)
    (repo_dir / "services").mkdir(parents=True)
    (repo_dir / "__pycache__").mkdir(parents=True)

    (repo_dir / "models" / "user.py").write_text(
        "class User:\n"
        "    def __init__(self, username: str) -> None:\n"
        "        self.username = username\n",
        encoding="utf-8",
    )
    (repo_dir / "services" / "auth.py").write_text(
        "from models.user import User\n"
        "\n"
        "def authenticate(username: str) -> User:\n"
        "    return User(username)\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text(
        "from services.auth import authenticate\n"
        "\n"
        "def main() -> None:\n"
        "    user = authenticate('alice')\n"
        "    print(user.username)\n",
        encoding="utf-8",
    )
    (repo_dir / "empty.py").write_text("", encoding="utf-8")
    (repo_dir / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")
    (repo_dir / "__pycache__" / "ignored.py").write_text("x = 1\n", encoding="utf-8")


class TestCodeIntelligenceServiceIntegration:
    """End-to-end tests for AST analysis, SQLite persistence, search, and references."""

    def test_analyzes_persists_searches_and_finds_references(
        self, tmp_path: Path
    ) -> None:
        repo_dir = tmp_path / "sample-repo"
        _seed_python_project(repo_dir)
        db_path = tmp_path / "db" / "repomind.db"

        settings = RepositorySettings(
            clone_base_dir=tmp_path / "clones",
            metadata_db_path=db_path,
        )
        service = CodeIntelligenceService(settings=settings)

        analysis = service.analyze_repository(
            repo_dir, repository_slug="octocat__sample-repo"
        )

        assert analysis.stats.total_files == 5
        assert analysis.stats.parsed_files == 3
        assert analysis.stats.empty_files == 1
        assert analysis.stats.syntax_error_files == 1
        assert analysis.stats.total_functions == 2
        assert analysis.stats.total_classes == 1
        assert analysis.stats.total_methods == 1
        assert analysis.stats.total_imports == 2

        stored = service.get_stored_analysis("octocat__sample-repo")
        assert stored == analysis

        stats = service.get_repository_stats("octocat__sample-repo")
        assert stats == analysis.stats

        matches = service.search_symbols("octocat__sample-repo", "auth")
        assert len(matches) == 1
        assert matches[0].name == "authenticate"
        assert matches[0].file_path == "services/auth.py"
        assert matches[0].start_line == 3

        user_refs = service.find_references(repo_dir, "User")
        assert [(r.file_path, r.line_number, r.reference_kind) for r in user_refs] == [
            ("services/auth.py", 1, "import"),
            ("services/auth.py", 3, "name"),
            ("services/auth.py", 4, "call"),
        ]

        auth_refs = service.find_references(repo_dir, "authenticate")
        assert [(r.file_path, r.line_number, r.reference_kind) for r in auth_refs] == [
            ("app.py", 1, "import"),
            ("app.py", 4, "call"),
        ]

    def test_raises_when_repository_directory_missing(self, tmp_path: Path) -> None:
        service = CodeIntelligenceService(
            RepositorySettings(metadata_db_path=tmp_path / "repomind.db")
        )

        with pytest.raises(RepositoryNotFoundError):
            service.analyze_repository(tmp_path / "does-not-exist")

        with pytest.raises(RepositoryNotFoundError):
            service.find_references(tmp_path / "does-not-exist", "User")
