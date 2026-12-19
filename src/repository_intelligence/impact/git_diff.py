"""Git diff and baseline source extraction for Phase 5 change detection."""

from __future__ import annotations

import shutil
from pathlib import Path

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import FileReadError
from repository_intelligence.core.git import run_git
from repository_intelligence.impact.models import GitDiffEntry, GitDiffReport
from repository_intelligence.ingestion.file_reader import SafeFileReader


def detect_git_changes(
    repo_path: Path | str,
    *,
    settings: RepositorySettings | None = None,
    file_reader: SafeFileReader | None = None,
) -> GitDiffReport:
    """Identify changed Python files via Git diff against HEAD or HEAD~1."""
    cfg = settings or RepositorySettings()
    reader = file_reader or SafeFileReader(cfg)
    root = Path(repo_path).resolve()

    if not (root / ".git").exists() or shutil.which("git") is None:
        return GitDiffReport(
            baseline_source="no_git_baseline",
            entries=(),
            note=(
                "No Git metadata or git executable found. Select files/functions "
                "manually or provide a baseline version to compare."
            ),
        )

    if not _git_ref_exists(root, "HEAD"):
        return GitDiffReport(
            baseline_source="no_git_baseline",
            entries=(),
            note="Repository has no commits (HEAD not found).",
        )

    working_entries = _collect_working_tree_changes(root, cfg, reader)
    if working_entries:
        return GitDiffReport(
            baseline_source="git_working_tree",
            entries=tuple(working_entries),
            note="Compared current working tree files against HEAD.",
        )

    if _git_ref_exists(root, "HEAD~1"):
        commit_entries = _collect_commit_diff_changes(root, cfg, reader)
        if commit_entries:
            return GitDiffReport(
                baseline_source="git_last_commit",
                entries=tuple(commit_entries),
                note="Working tree is clean; compared HEAD against HEAD~1.",
            )
        return GitDiffReport(
            baseline_source="git_last_commit",
            entries=(),
            note="Working tree is clean and no Python changes were found in HEAD~1..HEAD.",
        )

    return GitDiffReport(
        baseline_source="single_commit_shallow",
        entries=(),
        note=(
            "Working tree is clean and repository has only one commit (e.g. shallow clone). "
            "Select a file/function below or compare against a baseline snippet."
        ),
    )


def _git_ref_exists(repo_root: Path, ref: str) -> bool:
    proc = run_git(repo_root, "rev-parse", "--verify", ref, timeout=15)
    return proc.returncode == 0


def _git_show_file(repo_root: Path, ref: str, rel_path: str) -> str | None:
    proc = run_git(repo_root, "show", f"{ref}:{rel_path}", timeout=15)
    if proc.returncode != 0:
        return None
    return proc.stdout


def _is_supported_python_path(rel_path: str, settings: RepositorySettings) -> bool:
    path = Path(rel_path)
    if any(part in settings.ignored_dirs for part in path.parts):
        return False
    return path.suffix.lower() in settings.supported_extensions


def _collect_working_tree_changes(
    repo_root: Path,
    settings: RepositorySettings,
    reader: SafeFileReader,
) -> list[GitDiffEntry]:
    proc = run_git(repo_root, "status", "--porcelain")
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    entries: list[GitDiffEntry] = []
    for raw_line in proc.stdout.splitlines():
        if len(raw_line) < 4:
            continue
        code = raw_line[:2]
        path_part = raw_line[3:].strip()
        if " -> " in path_part:
            path_part = path_part.split(" -> ", 1)[1].strip()
        rel_path = path_part.replace("\\", "/")
        if not _is_supported_python_path(rel_path, settings):
            continue

        if "?" in code or "A" in code:
            status = "added"
            old_content = None
            new_content = _safe_read_working_file(reader, repo_root, rel_path)
        elif "D" in code:
            status = "deleted"
            old_content = _git_show_file(repo_root, "HEAD", rel_path)
            new_content = None
        else:
            status = "modified"
            old_content = _git_show_file(repo_root, "HEAD", rel_path)
            new_content = _safe_read_working_file(reader, repo_root, rel_path)

        entries.append(
            GitDiffEntry(
                file_path=rel_path,
                status=status,
                old_content=old_content,
                new_content=new_content,
            )
        )
    entries.sort(key=lambda item: item.file_path)
    return entries


def _collect_commit_diff_changes(
    repo_root: Path,
    settings: RepositorySettings,
    reader: SafeFileReader,
) -> list[GitDiffEntry]:
    proc = run_git(repo_root, "diff", "--name-status", "HEAD~1", "HEAD")
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    entries: list[GitDiffEntry] = []
    for raw_line in proc.stdout.splitlines():
        parts = raw_line.split("\t")
        if len(parts) < 2:
            continue
        code = parts[0]
        rel_path = parts[-1].replace("\\", "/")
        if not _is_supported_python_path(rel_path, settings):
            continue

        if code.startswith("A"):
            status = "added"
            old_content = None
            new_content = _git_show_file(repo_root, "HEAD", rel_path) or _safe_read_working_file(
                reader, repo_root, rel_path
            )
        elif code.startswith("D"):
            status = "deleted"
            old_content = _git_show_file(repo_root, "HEAD~1", rel_path)
            new_content = None
        else:
            status = "modified"
            old_content = _git_show_file(repo_root, "HEAD~1", rel_path)
            new_content = _git_show_file(repo_root, "HEAD", rel_path) or _safe_read_working_file(
                reader, repo_root, rel_path
            )

        entries.append(
            GitDiffEntry(
                file_path=rel_path,
                status=status,
                old_content=old_content,
                new_content=new_content,
            )
        )
    entries.sort(key=lambda item: item.file_path)
    return entries


def _safe_read_working_file(
    reader: SafeFileReader, repo_root: Path, rel_path: str
) -> str | None:
    try:
        return reader.read_file(repo_root, rel_path).content
    except FileReadError:
        return None
