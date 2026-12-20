"""Git diff and baseline source extraction for Phase 5 change detection."""

from __future__ import annotations

import shutil
from pathlib import Path

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import FileReadError
from repository_intelligence.core.git import run_git
from repository_intelligence.impact.models import GitDiffEntry, GitDiffReport
from repository_intelligence.ingestion.file_reader import SafeFileReader


def list_git_commits(
    repo_path: Path | str,
    *,
    limit: int = 15,
) -> list[tuple[str, str, str, str]]:
    """Return recent commits as ``(sha, short_sha, date, subject)`` tuples."""
    root = Path(repo_path).resolve()
    if not (root / ".git").exists() or shutil.which("git") is None:
        return []
    proc = run_git(
        root,
        "log",
        f"--max-count={max(1, limit)}",
        "--date=short",
        "--pretty=format:%H|%h|%ad|%s",
        timeout=15,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    commits: list[tuple[str, str, str, str]] = []
    for line in proc.stdout.splitlines():
        parts = line.split("|", 3)
        if len(parts) == 4:
            commits.append((parts[0], parts[1], parts[2], parts[3].strip()))
    return commits


def detect_git_changes(
    repo_path: Path | str,
    *,
    settings: RepositorySettings | None = None,
    file_reader: SafeFileReader | None = None,
    base_ref: str | None = None,
    head_ref: str | None = None,
) -> GitDiffReport:
    """Identify changed Python files via Git diff (explicit refs, working tree, or HEAD~1)."""
    cfg = settings or RepositorySettings()
    reader = file_reader or SafeFileReader(cfg)
    root = Path(repo_path).resolve()

    if not (root / ".git").exists() or shutil.which("git") is None:
        return GitDiffReport(
            baseline_source="no_git_baseline",
            entries=(),
            note=(
                "No Git metadata or git executable found. Paste a unified diff "
                "or select files/functions manually."
            ),
        )

    if not _git_ref_exists(root, "HEAD"):
        return GitDiffReport(
            baseline_source="no_git_baseline",
            entries=(),
            note="Repository has no commits (HEAD not found).",
        )

    if base_ref:
        clean_base = base_ref.strip()
        clean_head = (head_ref or "HEAD").strip()
        if not _git_ref_exists(root, clean_base):
            return GitDiffReport(
                baseline_source="git_ref_range",
                entries=(),
                note=f"Base ref '{clean_base}' not found in local clone.",
            )
        if not _git_ref_exists(root, clean_head):
            return GitDiffReport(
                baseline_source="git_ref_range",
                entries=(),
                note=f"Head ref '{clean_head}' not found in local clone.",
            )
        range_entries = _collect_commit_diff_changes(
            root, cfg, reader, base_ref=clean_base, head_ref=clean_head
        )
        note = (
            f"Compared `{clean_base}` → `{clean_head}` "
            f"({len(range_entries)} Python file(s) changed)."
        )
        return GitDiffReport(
            baseline_source="git_ref_range",
            entries=tuple(range_entries),
            note=note,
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
                note="Working tree is clean; compared HEAD~1 → HEAD.",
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
            "Working tree is clean and repository has only one commit (shallow clone). "
            "Paste a unified PR diff or select files/functions manually."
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
    *,
    base_ref: str = "HEAD~1",
    head_ref: str = "HEAD",
) -> list[GitDiffEntry]:
    proc = run_git(repo_root, "diff", "--name-status", base_ref, head_ref)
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
            new_content = _git_show_file(repo_root, head_ref, rel_path) or _safe_read_working_file(
                reader, repo_root, rel_path
            )
        elif code.startswith("D"):
            status = "deleted"
            old_content = _git_show_file(repo_root, base_ref, rel_path)
            new_content = None
        else:
            status = "modified"
            old_content = _git_show_file(repo_root, base_ref, rel_path)
            new_content = _git_show_file(repo_root, head_ref, rel_path) or _safe_read_working_file(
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


def parse_unified_diff(
    diff_text: str,
    repo_path: Path | str,
    *,
    settings: RepositorySettings | None = None,
    file_reader: SafeFileReader | None = None,
) -> GitDiffReport:
    """Apply a pasted unified PR/git diff in memory against repo files (no repo mutation)."""
    cfg = settings or RepositorySettings()
    reader = file_reader or SafeFileReader(cfg)
    root = Path(repo_path).resolve()

    if not diff_text or not diff_text.strip():
        return GitDiffReport(
            baseline_source="unified_diff",
            entries=(),
            note="Paste a unified diff (from `git diff` or a GitHub PR `.diff`) to analyze.",
        )

    import re

    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    chunks: list[tuple[str, str, list[list[str]]]] = []
    cur_old = ""
    cur_new = ""
    cur_hunks: list[list[str]] = []
    cur_hunk: list[str] | None = None

    def _flush() -> None:
        nonlocal cur_old, cur_new, cur_hunks, cur_hunk
        if cur_hunk is not None:
            cur_hunks.append(cur_hunk)
            cur_hunk = None
        if cur_old or cur_new:
            chunks.append((cur_old, cur_new, cur_hunks))
        cur_old, cur_new, cur_hunks = "", "", []

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            _flush()
            continue
        if line.startswith("--- "):
            cur_old = line[4:].strip().removeprefix("a/")
            continue
        if line.startswith("+++ "):
            cur_new = line[4:].strip().removeprefix("b/")
            continue
        if hunk_re.match(line):
            if cur_hunk is not None:
                cur_hunks.append(cur_hunk)
            cur_hunk = [line]
            continue
        if cur_hunk is not None and (
            line.startswith((" ", "+", "-", "\\")) or line == ""
        ):
            cur_hunk.append(line)
    _flush()

    entries: list[GitDiffEntry] = []
    for old_path, new_path, hunks in chunks:
        if new_path == "/dev/null":
            rel_path = old_path.replace("\\", "/")
            status = "deleted"
        elif old_path == "/dev/null":
            rel_path = new_path.replace("\\", "/")
            status = "added"
        else:
            rel_path = (new_path or old_path).replace("\\", "/")
            status = "modified"
        if not rel_path or not _is_supported_python_path(rel_path, cfg):
            continue

        base_src = None if status == "added" else _safe_read_working_file(reader, root, rel_path)
        if status == "deleted":
            entries.append(
                GitDiffEntry(file_path=rel_path, status="deleted", old_content=base_src, new_content=None)
            )
            continue
        if status == "added":
            added_lines = [
                h_line[1:]
                for hunk in hunks
                for h_line in hunk[1:]
                if h_line.startswith("+")
            ]
            entries.append(
                GitDiffEntry(
                    file_path=rel_path,
                    status="added",
                    old_content=None,
                    new_content="\n".join(added_lines) + ("\n" if added_lines else ""),
                )
            )
            continue
        if base_src is None:
            continue
        patched = _apply_hunks_in_memory(base_src, hunks, hunk_re)
        entries.append(
            GitDiffEntry(
                file_path=rel_path,
                status="modified",
                old_content=base_src,
                new_content=patched,
            )
        )

    entries.sort(key=lambda item: item.file_path)
    note = (
        f"Parsed unified diff: {len(entries)} Python file(s) matched in repository."
        if entries
        else "No supported Python file changes found in the pasted unified diff."
    )
    return GitDiffReport(
        baseline_source="unified_diff",
        entries=tuple(entries),
        note=note,
    )


def _apply_hunks_in_memory(
    base_source: str,
    hunks: list[list[str]],
    hunk_re,
) -> str:
    """Best-effort in-memory unified hunk application without touching disk."""
    lines = base_source.splitlines()
    offset = 0
    for hunk in hunks:
        if not hunk:
            continue
        m = hunk_re.match(hunk[0])
        if not m:
            continue
        old_start = max(0, int(m.group(1)) - 1 + offset)
        new_chunk: list[str] = []
        consumed = 0
        for h_line in hunk[1:]:
            if h_line.startswith("+"):
                new_chunk.append(h_line[1:])
            elif h_line.startswith("-"):
                consumed += 1
            elif h_line.startswith(" "):
                new_chunk.append(h_line[1:])
                consumed += 1
            elif h_line == "":
                new_chunk.append("")
                consumed += 1
        end = min(len(lines), old_start + consumed)
        lines[old_start:end] = new_chunk
        offset += len(new_chunk) - (end - old_start)
    return "\n".join(lines) + ("\n" if base_source.endswith("\n") else "")


def _safe_read_working_file(
    reader: SafeFileReader, repo_root: Path, rel_path: str
) -> str | None:
    try:
        return reader.read_file(repo_root, rel_path).content
    except FileReadError:
        return None
