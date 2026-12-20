"""Unit tests for safe repository file reading."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import (
    FileEncodingError,
    FileReadError,
    FileSizeLimitError,
    InvalidRepositoryPathError,
    RepositoryFileNotFoundError,
    RepositoryNotFoundError,
)
from repository_intelligence.ingestion.file_reader import SafeFileReader


class TestSafeFileReader:
    """Tests for SafeFileReader path safety and error handling."""

    def test_reads_valid_nested_file(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        (repo / "services").mkdir(parents=True)
        target = repo / "services" / "auth.py"
        target.write_text("def login():\n    return True\n", encoding="utf-8")

        reader = SafeFileReader()
        result = reader.read_file(repo, "services/auth.py")

        assert result.relative_path == "services/auth.py"
        assert "def login():" in result.content
        assert result.line_count == 2
        assert result.encoding == "utf-8"
        assert result.size_bytes > 0

    def test_raises_for_missing_file(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        reader = SafeFileReader()

        with pytest.raises(RepositoryFileNotFoundError):
            reader.read_file(repo, "missing.py")

    def test_raises_for_missing_repository_root(self, tmp_path: Path) -> None:
        reader = SafeFileReader()
        with pytest.raises(RepositoryNotFoundError):
            reader.read_file(tmp_path / "no_repo", "app.py")

    def test_raises_when_target_is_directory(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        (repo / "pkg").mkdir(parents=True)
        reader = SafeFileReader()

        with pytest.raises(FileReadError):
            reader.read_file(repo, "pkg")

    @pytest.mark.parametrize(
        "malicious_path",
        [
            "",
            "   ",
            "../outside.txt",
            "services/../../outside.txt",
            "..\\outside.txt",
            "/etc/passwd",
            "\\Windows\\win.ini",
            "C:\\Windows\\win.ini",
            "app.py\x00.txt",
        ],
    )
    def test_blocks_path_traversal_and_absolute_paths(
        self, tmp_path: Path, malicious_path: str
    ) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (tmp_path / "outside.txt").write_text("secret", encoding="utf-8")

        reader = SafeFileReader()
        with pytest.raises(InvalidRepositoryPathError):
            reader.read_file(repo, malicious_path)

    def test_blocks_symlink_escaping_repository_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        outside = tmp_path / "secret.py"
        outside.write_text("SECRET = '123'\n", encoding="utf-8")
        link_file = repo / "leak.py"

        try:
            os.symlink(outside, link_file)
        except OSError:
            link_file.write_text("placeholder", encoding="utf-8")
            original_resolve = Path.resolve

            def fake_resolve(self: Path, strict: bool = False) -> Path:
                if self.name == "leak.py":
                    return outside.resolve()
                return original_resolve(self, strict=strict)

            monkeypatch.setattr(Path, "resolve", fake_resolve)

        reader = SafeFileReader()
        with pytest.raises(InvalidRepositoryPathError):
            reader.read_file(repo, "leak.py")

    def test_raises_on_encoding_error(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "bad_encoding.py").write_bytes(b"\xff\xfe\xfd")

        reader = SafeFileReader()
        with pytest.raises(FileEncodingError):
            reader.read_file(repo, "bad_encoding.py")

    def test_raises_on_binary_null_byte_file(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "binary.py").write_bytes(b"abc\x00def")

        reader = SafeFileReader()
        with pytest.raises(FileEncodingError):
            reader.read_file(repo, "binary.py")

    def test_raises_when_file_exceeds_size_limit(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "big.py").write_text("x" * 200, encoding="utf-8")

        reader = SafeFileReader(RepositorySettings(max_file_size_bytes=50))
        with pytest.raises(FileSizeLimitError):
            reader.read_file(repo, "big.py")

    def test_raises_file_read_error_on_permission_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        target = repo / "locked.py"
        target.write_text("x = 1\n", encoding="utf-8")

        original_read_bytes = Path.read_bytes

        def fake_read_bytes(self: Path) -> bytes:
            if self.name == "locked.py":
                raise PermissionError("Permission denied")
            return original_read_bytes(self)

        monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)

        reader = SafeFileReader()
        with pytest.raises(FileReadError, match="Unable to read file"):
            reader.read_file(repo, "locked.py")

    def test_blocks_sensitive_files(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        (repo / "certs").mkdir(parents=True)
        (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (repo / "certs" / "server.pem").write_text("pem", encoding="utf-8")
        (repo / "keys").mkdir()
        (repo / "keys" / "server.key").write_text("key", encoding="utf-8")
        (repo / "ok.py").write_text("x = 1\n", encoding="utf-8")

        reader = SafeFileReader()
        for rel in (".env", "certs/server.pem", "keys/server.key"):
            with pytest.raises(InvalidRepositoryPathError, match="sensitive"):
                reader.read_file(repo, rel)

        # Non-sensitive files still read fine.
        assert reader.read_file(repo, "ok.py").content.strip() == "x = 1"

    def test_is_blocked_file_patterns(self) -> None:
        settings = RepositorySettings()
        assert settings.is_blocked_file(".env")
        assert settings.is_blocked_file("config/.env.local")
        assert settings.is_blocked_file("certs/server.pem")
        assert settings.is_blocked_file("keys/id_rsa")
        assert settings.is_blocked_file("secrets/prod.json")
        assert settings.is_blocked_file("src/app.py") is False
