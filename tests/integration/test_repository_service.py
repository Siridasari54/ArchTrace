"""Integration tests for the complete Phase 1 RepositoryService workflow."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import (
    InvalidRepositoryPathError,
    InvalidRepositoryURLError,
    RepositoryAlreadyExistsError,
)
from repository_intelligence.services.repository_service import RepositoryService


def _create_seed_repository(repo_dir: Path) -> None:
    """Create a realistic repository fixture for offline end-to-end tests."""
    (repo_dir / ".git" / "objects").mkdir(parents=True)
    (repo_dir / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo_dir / "services").mkdir()
    (repo_dir / "models").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "__pycache__").mkdir()
    (repo_dir / "node_modules").mkdir()

    (repo_dir / "app.py").write_text("from services.auth import login\n", encoding="utf-8")
    (repo_dir / "services" / "auth.py").write_text(
        "def login(user: str) -> bool:\n    return bool(user)\n",
        encoding="utf-8",
    )
    (repo_dir / "models" / "user.py").write_text(
        "class User:\n    pass\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_auth.py").write_text(
        "def test_login():\n    assert True\n",
        encoding="utf-8",
    )
    (repo_dir / "__pycache__" / "auth.cpython-311.pyc").write_bytes(b"\x00\x01")
    (repo_dir / "node_modules" / "ignored.py").write_text("x = 1\n", encoding="utf-8")
    (repo_dir / "README.md").write_text("# Sample Project\n", encoding="utf-8")


class TestRepositoryServiceIntegration:
    """End-to-end tests for RepositoryService using an offline repository fixture."""

    def test_end_to_end_ingestion_and_safe_file_reading(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seed_repo = tmp_path / "seed" / "sample-project"
        _create_seed_repository(seed_repo)

        monkeypatch.setattr("shutil.which", lambda _: "git")

        def fake_git_clone(
            cmd: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            assert kwargs.get("shell") is False
            if "config" in cmd:
                assert cmd[-3:] == ["config", "--get", "remote.origin.url"]
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout="https://github.com/octocat/sample-project.git\n",
                    stderr="",
                )
            assert cmd == [
                "git",
                "-c",
                "protocol.file.allow=never",
                "-c",
                "core.hooksPath=/dev/null",
                "clone",
                "--no-recurse-submodules",
                "--depth",
                "20",
                "--",
                "https://github.com/octocat/sample-project.git",
                cmd[-1],
            ]

            target_dir = Path(cmd[-1])
            shutil.copytree(seed_repo, target_dir)
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="",
                stderr="",
            )

        monkeypatch.setattr(subprocess, "run", fake_git_clone)

        settings = RepositorySettings(clone_base_dir=tmp_path / "cloned")
        service = RepositoryService(settings=settings)

        result = service.ingest_repository("https://github.com/octocat/sample-project")

        assert result.repository.owner == "octocat"
        assert result.repository.name == "sample-project"
        assert result.local_path == (
            tmp_path / "cloned" / "octocat__sample-project"
        ).resolve()
        assert result.file_paths == [
            "app.py",
            "models/user.py",
            "services/auth.py",
            "tests/test_auth.py",
        ]
        assert result.total_files == 4
        assert "__pycache__" not in result.tree.rendered
        assert "node_modules" not in result.tree.rendered
        assert ".git" not in result.tree.rendered
        assert "sample-project/" in result.tree.rendered

        file_content = service.read_file(result.local_path, "services/auth.py")
        assert file_content.relative_path == "services/auth.py"
        assert "def login(user: str) -> bool:" in file_content.content

        with pytest.raises(InvalidRepositoryPathError):
            service.read_file(result.local_path, "../../outside.txt")

        with pytest.raises(RepositoryAlreadyExistsError):
            service.ingest_repository("https://github.com/octocat/sample-project")

        reused = service.ingest_repository(
            "https://github.com/octocat/sample-project",
            reuse_existing=True,
        )
        assert reused.file_paths == result.file_paths

    def test_invalid_url_stops_workflow_before_cloning(self, tmp_path: Path) -> None:
        service = RepositoryService(
            RepositorySettings(clone_base_dir=tmp_path / "cloned")
        )
        with pytest.raises(InvalidRepositoryURLError):
            service.ingest_repository("https://evil.example.com/org/repo")

        assert not (tmp_path / "cloned").exists()
