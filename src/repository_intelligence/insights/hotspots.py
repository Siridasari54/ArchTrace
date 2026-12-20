"""Git change-frequency hotspot analysis using local repository history."""

from __future__ import annotations

import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from repository_intelligence.core.git import run_git

_COMMIT_HEADER = re.compile(r"^[0-9a-f]{4,40}\|\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True, slots=True)
class FileHotspot:
    """A Python file ranked by how often it appears in Git history."""

    file_path: str
    commit_count: int
    last_commit_date: str = ""


@dataclass(frozen=True, slots=True)
class GitHotspotResult:
    """Hotspot analysis output with scan metadata and an optional note."""

    hotspots: tuple[FileHotspot, ...] = field(default_factory=tuple)
    commits_scanned: int = 0
    note: str = ""


class GitHotspotAnalyzer:
    """Count per-file commit frequency from `git log` on a local clone."""

    def __init__(self, *, max_commits: int = 500) -> None:
        if max_commits <= 0:
            raise ValueError("max_commits must be a positive integer.")
        self._max_commits = max_commits

    def analyze(
        self, repo_path: Path | str, *, deepen: bool = False
    ) -> GitHotspotResult:
        """Return Python files ordered by commit frequency, newest history first."""
        root = Path(repo_path).resolve()
        if not (root / ".git").exists() or shutil.which("git") is None:
            return GitHotspotResult(
                note="No Git metadata or git executable found; hotspots unavailable."
            )

        if deepen:
            self._ensure_sufficient_history(root)
        proc = run_git(
            root,
            "log",
            f"--max-count={self._max_commits}",
            "--date=short",
            "--pretty=format:%h|%ad",
            "--name-only",
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return GitHotspotResult(
                note="No commit history available for hotspot analysis."
            )
        return parse_hotspot_log(proc.stdout)

    def _ensure_sufficient_history(self, root: Path) -> None:
        """Deepen a shallow clone once so hotspot counts are meaningful.

        Repos cloned with ``--depth 1`` only see the latest commit. When the
        clone is still shallow and has fewer commits than we scan, fetch a
        deeper history (bounded by ``max_commits``). Failures are ignored —
        the analysis still runs on whatever history exists.
        """
        if not (root / ".git" / "shallow").exists():
            return
        count_proc = run_git(root, "rev-list", "--count", "HEAD", timeout=15)
        try:
            commit_count = int(count_proc.stdout.strip() or "0")
        except ValueError:
            return
        if commit_count >= self._max_commits:
            return
        run_git(
            root,
            "fetch",
            "--deepen",
            str(self._max_commits),
            timeout=120,
        )


def parse_hotspot_log(log_output: str) -> GitHotspotResult:
    """Parse `git log --name-only` output into per-file commit counts."""
    counts: Counter[str] = Counter()
    last_dates: dict[str, str] = {}
    commits_scanned = 0
    current_date = ""

    for raw_line in log_output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _COMMIT_HEADER.match(line):
            commits_scanned += 1
            current_date = line.split("|", 1)[1]
            continue
        path = line.replace("\\", "/")
        suffix = PurePosixPath(path).suffix.lower()
        if suffix != ".py":
            continue
        counts[path] += 1
        last_dates.setdefault(path, current_date)

    hotspots = tuple(
        FileHotspot(
            file_path=path,
            commit_count=count,
            last_commit_date=last_dates.get(path, ""),
        )
        for path, count in sorted(
            counts.items(), key=lambda item: (-item[1], item[0])
        )
    )
    return GitHotspotResult(
        hotspots=hotspots,
        commits_scanned=commits_scanned,
        note="" if hotspots else "No Python file changes found in Git history.",
    )
