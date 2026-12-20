"""Unit tests for repository file collection and filtering."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from repository_intelligence.config.settings import DEFAULT_IGNORED_DIRS, RepositorySettings
from repository_intelligence.core.exceptions import RepositoryNotFoundError
from repository_intelligence.ingestion.file_collector import FileCollector


class TestFileCollector:
    """Tests for FileCollector traversal and filtering rules."""

    def test_collects_nested_python_files_deterministically(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "repo"
        (repo / "services" / "nested").mkdir(parents=True)
        (repo / "models").mkdir(parents=True)

        (repo / "app.py").write_text("print('app')\n", encoding="utf-8")
        (repo / "services" / "auth.py").write_text("def auth(): pass\n", encoding="utf-8")
        (repo / "services" / "nested" / "tokens.py").write_text(
            "TOKEN = 'x'\n", encoding="utf-8"
        )
        (repo / "models" / "user.py").write_text("class User: pass\n", encoding="utf-8")
        (repo / "README.md").write_text("# readme\n", encoding="utf-8")
        (repo / "notes.txt").write_text("notes\n", encoding="utf-8")

        collector = FileCollector()
        collected = collector.collect(repo)

        assert [item.relative_path for item in collected] == [
            "app.py",
            "models/user.py",
            "services/auth.py",
            "services/nested/tokens.py",
        ]

    def test_ignores_configured_directories(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "main.py").write_text("x = 1\n", encoding="utf-8")

        for ignored in DEFAULT_IGNORED_DIRS:
            ignored_dir = repo / ignored
            ignored_dir.mkdir(parents=True, exist_ok=True)
            (ignored_dir / "ignored.py").write_text("x = 2\n", encoding="utf-8")

        nested_ignored = repo / "pkg" / "__pycache__"
        nested_ignored.mkdir(parents=True)
        (nested_ignored / "cached.py").write_text("x = 3\n", encoding="utf-8")

        collector = FileCollector()
        collected = collector.collect(repo)

        assert [item.relative_path for item in collected] == ["main.py"]

    def test_skips_files_exceeding_max_size_limit(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "small.py").write_text("a = 1\n", encoding="utf-8")
        (repo / "large.py").write_text("x = '" + ("a" * 500) + "'\n", encoding="utf-8")

        settings = RepositorySettings(max_file_size_bytes=100)
        collector = FileCollector(settings)
        collected, skipped = collector.collect_with_stats(repo)

        assert [item.relative_path for item in collected] == ["small.py"]
        assert skipped == 1

    def test_skips_binary_files_with_py_extension(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "valid.py").write_text("def ok():\n    return True\n", encoding="utf-8")
        (repo / "binary.py").write_bytes(b"\x00\x01\x02binary-payload")

        collector = FileCollector()
        collected = collector.collect(repo)

        assert [item.relative_path for item in collected] == ["valid.py"]

    def test_handles_empty_repository(self, tmp_path: Path) -> None:
        repo = tmp_path / "empty_repo"
        repo.mkdir()
        (repo / "empty_dir").mkdir()

        collector = FileCollector()
        collected, skipped = collector.collect_with_stats(repo)

        assert collected == []
        assert skipped == 0

    def test_raises_for_missing_repository_path(self, tmp_path: Path) -> None:
        collector = FileCollector()
        with pytest.raises(RepositoryNotFoundError):
            collector.collect(tmp_path / "does_not_exist")

    def test_skips_symlinks_pointing_outside_repository(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        inside = repo / "inside.py"
        inside.write_text("ok = True\n", encoding="utf-8")

        outside = tmp_path / "outside.py"
        outside.write_text("secret = True\n", encoding="utf-8")

        link_path = repo / "escape.py"
        try:
            os.symlink(outside, link_path)
        except OSError:
            # Fallback when Windows developer mode / symlink privileges are absent
            (repo / "escape.py").write_text("placeholder\n", encoding="utf-8")
            original_resolve = Path.resolve

            def fake_resolve(self: Path, strict: bool = False) -> Path:
                if self.name == "escape.py":
                    return outside.resolve()
                return original_resolve(self, strict=strict)

            monkeypatch.setattr(Path, "resolve", fake_resolve)

        collector = FileCollector()
        collected = collector.collect(repo)

        assert [item.relative_path for item in collected] == ["inside.py"]

    def test_handles_inaccessible_directory_gracefully(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "repo"
        locked = repo / "locked"
        locked.mkdir(parents=True)
        (repo / "ok.py").write_text("x = 1\n", encoding="utf-8")
        (locked / "hidden.py").write_text("x = 2\n", encoding="utf-8")

        original_iterdir = Path.iterdir

        def fake_iterdir(self: Path):
            if self.name == "locked":
                raise PermissionError("Access denied")
            return original_iterdir(self)

        monkeypatch.setattr(Path, "iterdir", fake_iterdir)

        collector = FileCollector()
        collected = collector.collect(repo)

        assert [item.relative_path for item in collected] == ["ok.py"]

    def test_collect_with_coverage_reports_honest_extension_breakdown(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
        (repo / "ui.tsx").write_text("export const A = 1;\n", encoding="utf-8")
        (repo / "api.ts").write_text("export const b = 2;\n", encoding="utf-8")
        (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")

        collector = FileCollector()
        collected, skipped, coverage = collector.collect_with_coverage(repo)

        assert [f.relative_path for f in collected] == ["app.py"]
        assert skipped == 3
        assert coverage.analyzed_python_files == 1
        assert coverage.non_python_file_count == 2
        assert coverage.skipped_blocked_count == 1
        assert coverage.python_share_pct == pytest.approx(33.3, abs=0.1)
        assert dict(coverage.skipped_by_extension) == {".ts": 1, ".tsx": 1}
