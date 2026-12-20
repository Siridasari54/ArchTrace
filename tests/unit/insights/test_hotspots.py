"""Unit tests for Git change-frequency hotspot analysis."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from repository_intelligence.insights.hotspots import (
    GitHotspotAnalyzer,
    parse_hotspot_log,
)

_SAMPLE_LOG = """\
abc1234|2024-05-02
src/a.py
src/b.py
README.md

def5678|2024-05-01
src/a.py
"""


def test_parse_hotspot_log_counts_python_files() -> None:
    result = parse_hotspot_log(_SAMPLE_LOG)

    assert result.commits_scanned == 2
    assert [(h.file_path, h.commit_count) for h in result.hotspots] == [
        ("src/a.py", 2),
        ("src/b.py", 1),
    ]
    assert result.hotspots[0].last_commit_date == "2024-05-02"
    assert result.hotspots[1].last_commit_date == "2024-05-02"


def test_parse_hotspot_log_empty() -> None:
    result = parse_hotspot_log("")
    assert result.hotspots == ()
    assert result.commits_scanned == 0
    assert result.note


def test_analyze_without_git_metadata(tmp_path: Path) -> None:
    result = GitHotspotAnalyzer().analyze(tmp_path)
    assert result.hotspots == ()
    assert result.note


@pytest.mark.skipif(shutil.which("git") is None, reason="git executable required")
def test_analyze_real_git_history(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"], cwd=repo, check=True
    )

    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "b.py").write_text("y = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "first"], cwd=repo, check=True, capture_output=True
    )

    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "second"], cwd=repo, check=True, capture_output=True
    )

    result = GitHotspotAnalyzer().analyze(repo)

    assert result.commits_scanned == 2
    assert result.hotspots[0].file_path == "a.py"
    assert result.hotspots[0].commit_count == 2
    assert result.hotspots[1].file_path == "b.py"
    assert result.hotspots[1].commit_count == 1


def test_analyze_deepens_shallow_clone(tmp_path: Path, monkeypatch) -> None:
    """A shallow clone triggers one bounded `git fetch --deepen`."""
    from types import SimpleNamespace

    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    (root / ".git" / "shallow").write_text("", encoding="utf-8")

    calls: list[tuple[str, ...]] = []

    def fake_run_git(repo_root, *args, timeout=30):
        calls.append(args)
        if args[0] == "rev-list":
            return SimpleNamespace(returncode=0, stdout="3\n")
        if args[0] == "fetch":
            return SimpleNamespace(returncode=0, stdout="")
        if args[0] == "log":
            return SimpleNamespace(
                returncode=0,
                stdout="abc1234|2024-01-01\nsrc/a.py\n",
            )
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(
        "repository_intelligence.insights.hotspots.run_git", fake_run_git
    )
    monkeypatch.setattr(shutil, "which", lambda _: "git")

    # Default analyze() must NOT run blocking network fetches.
    GitHotspotAnalyzer(max_commits=10).analyze(root)
    assert not any(args[0] == "fetch" for args in calls)

    result = GitHotspotAnalyzer(max_commits=10).analyze(root, deepen=True)

    assert any(args[0] == "fetch" and "--deepen" in args for args in calls)
    assert result.hotspots[0].file_path == "src/a.py"
    assert result.hotspots[0].commit_count == 1


def test_analyze_skips_deepen_when_history_sufficient(
    tmp_path: Path, monkeypatch
) -> None:
    """No fetch happens when the shallow clone already has enough commits."""
    from types import SimpleNamespace

    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    (root / ".git" / "shallow").write_text("", encoding="utf-8")

    calls: list[tuple[str, ...]] = []

    def fake_run_git(repo_root, *args, timeout=30):
        calls.append(args)
        if args[0] == "rev-list":
            return SimpleNamespace(returncode=0, stdout="50\n")
        if args[0] == "log":
            return SimpleNamespace(returncode=0, stdout="")
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(
        "repository_intelligence.insights.hotspots.run_git", fake_run_git
    )
    monkeypatch.setattr(shutil, "which", lambda _: "git")

    GitHotspotAnalyzer(max_commits=10).analyze(root)

    assert not any(args[0] == "fetch" for args in calls)
