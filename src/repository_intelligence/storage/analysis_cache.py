"""Lightweight SQLite-backed caching of repository analysis fingerprints."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from repository_intelligence.core.models import CollectedFile
from repository_intelligence.storage._db import sqlite_connection

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS analysis_cache (
    slug TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    analyzed_at TEXT NOT NULL
);
"""


def compute_analysis_fingerprint(
    repo_root: Path,
    files: Sequence[CollectedFile],
) -> str:
    """Compute a stable content hash over collected repository files."""
    digest = hashlib.sha256()
    for item in sorted(files, key=lambda f: f.relative_path):
        file_path = repo_root / item.relative_path
        digest.update(item.relative_path.encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(file_path.read_bytes())
        except OSError:
            digest.update(b"<unreadable>")
        digest.update(b"\0")
    return digest.hexdigest()


class SQLiteAnalysisCache:
    """Store analysis fingerprints so unchanged repositories skip re-parsing."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._initialize_schema()

    def _connect(self):
        """Open a SQLite connection and ensure it is closed afterwards."""
        return sqlite_connection(
            self._db_path, label="SQLite cache", row_factory=True
        )

    def _initialize_schema(self) -> None:
        """Create the analysis cache table if it does not exist."""
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def get_fingerprint(self, repository_slug: str) -> str | None:
        """Return the stored analysis fingerprint for a repository slug."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT fingerprint FROM analysis_cache WHERE slug = ?",
                (repository_slug,),
            ).fetchone()
        return str(row["fingerprint"]) if row is not None else None

    def set_fingerprint(self, repository_slug: str, fingerprint: str) -> None:
        """Record the analysis fingerprint for a repository slug."""
        analyzed_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analysis_cache (slug, fingerprint, analyzed_at)
                VALUES (?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    fingerprint = excluded.fingerprint,
                    analyzed_at = excluded.analyzed_at
                """,
                (repository_slug, fingerprint, analyzed_at),
            )
