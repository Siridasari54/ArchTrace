"""Shared read-only Git subprocess helper for local repository history."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def run_git(repo_root: Path, *args: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    """Run a read-only git command inside repo_root without a shell."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        check=False,
        timeout=timeout,
        env=env,
    )
