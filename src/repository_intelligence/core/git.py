"""Shared read-only Git subprocess helper for local repository history."""

from __future__ import annotations

import subprocess
from pathlib import Path


def run_git(repo_root: Path, *args: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    """Run a read-only git command inside repo_root without a shell."""
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        shell=False,
        timeout=timeout,
    )
