"""Unit tests for the SQLite analysis fingerprint cache."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.core.models import CollectedFile
from repository_intelligence.storage.analysis_cache import (
    SQLiteAnalysisCache,
    compute_analysis_fingerprint,
)


def test_fingerprint_changes_with_file_content(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")
    files = [CollectedFile(relative_path="a.py", size_bytes=6)]

    first = compute_analysis_fingerprint(tmp_path, files)
    target.write_text("x = 2\n", encoding="utf-8")
    second = compute_analysis_fingerprint(tmp_path, files)

    assert first != second


def test_cache_set_and_get_fingerprint(tmp_path: Path) -> None:
    cache = SQLiteAnalysisCache(tmp_path / "repomind.db")

    assert cache.get_fingerprint("owner__repo") is None
    cache.set_fingerprint("owner__repo", "abc123")
    assert cache.get_fingerprint("owner__repo") == "abc123"

    cache.set_fingerprint("owner__repo", "def456")
    assert cache.get_fingerprint("owner__repo") == "def456"
