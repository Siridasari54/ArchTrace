"""Unit tests for GitHub URL validation and repository cloning."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import (
    InvalidRepositoryURLError,
    RepositoryAlreadyExistsError,
    RepositoryCloneError,
)
from repository_intelligence.ingestion.repository_cloner import RepositoryCloner


class TestURLValidation:
    """Tests for RepositoryCloner.validate_url."""

    @pytest.mark.parametrize(
        ("url", "expected_owner", "expected_name", "expected_normalized"),
        [
            (
                "https://github.com/octocat/Hello-World",
                "octocat",
                "Hello-World",
                "https://github.com/octocat/Hello-World.git",
            ),
            (
                "https://github.com/octocat/hello-world.git",
                "octocat",
                "hello-world",
                "https://github.com/octocat/hello-world.git",
            ),
            (
                "  https://github.com/my-org/sample.project/  ",
                "my-org",
                "sample.project",
                "https://github.com/my-org/sample.project.git",
            ),
        ],
    )
    def test_accepts_valid_github_https_urls(
        self,
        url: str,
        expected_owner: str,
        expected_name: str,
        expected_normalized: str,
    ) -> None:
        cloner = RepositoryCloner()
        ref = cloner.validate_url(url)

        assert ref.owner == expected_owner
        assert ref.name == expected_name
        assert ref.host == "github.com"
        assert ref.normalized_url == expected_normalized
        assert ref.slug == f"{expected_owner}__{expected_name}"

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "   ",
            "http://github.com/octocat/Hello-World",
            "git@github.com:octocat/Hello-World.git",
            "ssh://git@github.com/octocat/Hello-World.git",
            "file:///tmp/repo",
            "https://gitlab.com/octocat/Hello-World",
            "https://user:token@github.com/octocat/Hello-World",
            "https://github.com:443/octocat/Hello-World",
            "https://github.com/octocat",
            "https://github.com/octocat/Hello-World/tree/main",
            "https://github.com/octocat/Hello-World?tab=readme",
            "https://github.com/octocat/Hello-World#section",
            "https://github.com/octocat/..",
            "https://github.com/octocat/repo..name",
            "https://github.com/octocat/Hello World",
        ],
    )
    def test_rejects_invalid_or_unsupported_urls(self, bad_url: str) -> None:
        cloner = RepositoryCloner()
        with pytest.raises(InvalidRepositoryURLError):
            cloner.validate_url(bad_url)

    def test_error_message_redacts_embedded_credentials(self) -> None:
        cloner = RepositoryCloner()
        with pytest.raises(InvalidRepositoryURLError) as exc_info:
            cloner.validate_url("https://secretuser:secrettoken@github.com/org/repo")

        assert "secrettoken" not in str(exc_info.value)


class TestRepositoryCloning:
    """Tests for RepositoryCloner.clone using mocked git execution."""

    def test_clones_repository_safely_without_shell(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = RepositorySettings(clone_base_dir=tmp_path / "repos")
        cloner = RepositoryCloner(settings)
        repo_ref = cloner.validate_url("https://github.com/octocat/sample-project")

        monkeypatch.setattr("shutil.which", lambda _: "git")
        run_mock = MagicMock(
            return_value=subprocess.CompletedProcess(
                args=["git"],
                returncode=0,
                stdout="",
                stderr="",
            )
        )
        monkeypatch.setattr(subprocess, "run", run_mock)

        target_path = cloner.clone(repo_ref)

        expected_target = (tmp_path / "repos" / "octocat__sample-project").resolve()
        assert target_path == expected_target

        called_args, called_kwargs = run_mock.call_args
        assert called_args[0] == [
            "git",
            "-c",
            "protocol.file.allow=never",
            "-c",
            "core.hooksPath=/dev/null",
            "clone",
            "--no-recurse-submodules",
            "--depth",
            str(settings.clone_depth),
            "--",
            "https://github.com/octocat/sample-project.git",
            str(expected_target),
        ]
        assert called_kwargs["shell"] is False
        assert called_kwargs["timeout"] == settings.clone_timeout_seconds
        assert called_kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"

    def test_raises_when_existing_repo_not_reused(self, tmp_path: Path) -> None:
        clone_base = tmp_path / "repos"
        existing = clone_base / "octocat__sample-project"
        existing.mkdir(parents=True)
        (existing / "app.py").write_text("print('hi')\n", encoding="utf-8")

        cloner = RepositoryCloner(RepositorySettings(clone_base_dir=clone_base))
        repo_ref = cloner.validate_url("https://github.com/octocat/sample-project")

        with pytest.raises(RepositoryAlreadyExistsError):
            cloner.clone(repo_ref)

    def test_reuses_existing_repo_when_requested(self, tmp_path: Path) -> None:
        clone_base = tmp_path / "repos"
        existing = clone_base / "octocat__sample-project"
        existing.mkdir(parents=True)
        (existing / "app.py").write_text("print('hi')\n", encoding="utf-8")

        cloner = RepositoryCloner(RepositorySettings(clone_base_dir=clone_base))
        repo_ref = cloner.validate_url("https://github.com/octocat/sample-project")

        returned = cloner.clone(repo_ref, reuse_existing=True)
        assert returned == existing.resolve()

    def test_cleans_up_partial_directory_on_clone_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clone_base = tmp_path / "repos"
        cloner = RepositoryCloner(RepositorySettings(clone_base_dir=clone_base))
        repo_ref = cloner.validate_url("https://github.com/octocat/broken-repo")

        monkeypatch.setattr("shutil.which", lambda _: "git")

        def fake_run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            Path(cmd[-1]).mkdir(parents=True, exist_ok=True)
            (Path(cmd[-1]) / "partial.txt").write_text("partial", encoding="utf-8")
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=128,
                stdout="",
                stderr="fatal: repository not found",
            )

        monkeypatch.setattr(subprocess, "run", fake_run)

        with pytest.raises(RepositoryCloneError, match="not found or not accessible"):
            cloner.clone(repo_ref)

        assert not (clone_base / "octocat__broken-repo").exists()

    def test_raises_on_clone_timeout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clone_base = tmp_path / "repos"
        cloner = RepositoryCloner(
            RepositorySettings(clone_base_dir=clone_base, clone_timeout_seconds=5)
        )
        repo_ref = cloner.validate_url("https://github.com/octocat/slow-repo")

        monkeypatch.setattr("shutil.which", lambda _: "git")

        def fake_timeout(*_: object, **__: object) -> None:
            raise subprocess.TimeoutExpired(cmd=["git"], timeout=5)

        monkeypatch.setattr(subprocess, "run", fake_timeout)

        with pytest.raises(RepositoryCloneError, match="Timed out"):
            cloner.clone(repo_ref)

    def test_raises_when_git_executable_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cloner = RepositoryCloner(RepositorySettings(clone_base_dir=tmp_path / "repos"))
        repo_ref = cloner.validate_url("https://github.com/octocat/sample-project")
        monkeypatch.setattr("shutil.which", lambda _: None)

        with pytest.raises(RepositoryCloneError, match="Git executable"):
            cloner.clone(repo_ref)

    def test_refuses_to_clone_into_package_source_directory(self) -> None:
        package_src = Path(__file__).resolve().parents[3] / "src" / "repository_intelligence"
        cloner = RepositoryCloner(RepositorySettings(clone_base_dir=package_src))
        repo_ref = cloner.validate_url("https://github.com/octocat/sample-project")

        with pytest.raises(RepositoryCloneError, match="source-code package"):
            cloner.resolve_target_path(repo_ref)

    def test_reports_rate_limit_errors_clearly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clone_base = tmp_path / "repos"
        cloner = RepositoryCloner(RepositorySettings(clone_base_dir=clone_base))
        repo_ref = cloner.validate_url("https://github.com/octocat/rate-limited")

        monkeypatch.setattr("shutil.which", lambda _: "git")

        def fake_run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=128,
                stdout="",
                stderr="remote: error: API rate limit exceeded for 1.2.3.4.",
            )

        monkeypatch.setattr(subprocess, "run", fake_run)

        with pytest.raises(RepositoryCloneError, match="rate limit"):
            cloner.clone(repo_ref)

    def test_reports_missing_or_private_repository_clearly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clone_base = tmp_path / "repos"
        cloner = RepositoryCloner(RepositorySettings(clone_base_dir=clone_base))
        repo_ref = cloner.validate_url("https://github.com/octocat/private-repo")

        monkeypatch.setattr("shutil.which", lambda _: "git")

        def fake_run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=128,
                stdout="",
                stderr="fatal: repository 'https://github.com/octocat/private-repo.git/' not found",
            )

        monkeypatch.setattr(subprocess, "run", fake_run)

        with pytest.raises(RepositoryCloneError, match="not found or not accessible"):
            cloner.clone(repo_ref)
