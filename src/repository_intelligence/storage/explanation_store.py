"""SQLite persistence for cached AI project explanations and guides."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from repository_intelligence.storage._db import sqlite_connection

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS project_explanations (
    slug TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'overview',
    fingerprint TEXT NOT NULL,
    markdown TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    PRIMARY KEY (slug, kind)
);
"""
_LEGACY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS project_explanations (
    slug TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    markdown TEXT NOT NULL,
    generated_at TEXT NOT NULL
);
"""


class SQLiteExplanationStore:
    """Cache generated explanations keyed by repo slug + kind + fingerprint."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._initialize_schema()

    def _connect(self):
        """Open a SQLite connection and ensure it is closed afterwards."""
        return sqlite_connection(
            self._db_path, label="SQLite explanation store"
        )

    def _initialize_schema(self) -> None:
        """Create the table, migrating the pre-kind single-column schema."""
        with self._connect() as conn:
            has_kind = self._table_has_kind_column(conn)
            if has_kind is False:
                conn.executescript(_LEGACY_SCHEMA_SQL)
                conn.executescript(
                    """
                    ALTER TABLE project_explanations RENAME TO project_explanations_legacy;
                    """
                )
                conn.executescript(_SCHEMA_SQL)
                conn.executescript(
                    """
                    INSERT INTO project_explanations (slug, kind, fingerprint, markdown, generated_at)
                    SELECT slug, 'overview', fingerprint, markdown, generated_at
                    FROM project_explanations_legacy;
                    DROP TABLE project_explanations_legacy;
                    """
                )
            else:
                conn.executescript(_SCHEMA_SQL)

    @staticmethod
    def _table_has_kind_column(conn: sqlite3.Connection) -> bool | None:
        """Return True/False if the table exists, None if it does not."""
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name='project_explanations'"
        ).fetchone()
        if row is None:
            return None
        columns = {
            r[1] for r in conn.execute("PRAGMA table_info(project_explanations)")
        }
        return "kind" in columns

    def get(
        self, repository_slug: str, fingerprint: str, *, kind: str = "overview"
    ) -> str | None:
        """Return cached Markdown when slug+kind+fingerprint all match."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT markdown FROM project_explanations "
                "WHERE slug = ? AND kind = ? AND fingerprint = ?",
                (repository_slug, kind, fingerprint),
            ).fetchone()
        return str(row[0]) if row is not None else None

    def save(
        self,
        repository_slug: str,
        fingerprint: str,
        markdown: str,
        *,
        kind: str = "overview",
    ) -> None:
        """Insert or replace the cached explanation for slug+kind."""
        generated_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO project_explanations
                    (slug, kind, fingerprint, markdown, generated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(slug, kind) DO UPDATE SET
                    fingerprint = excluded.fingerprint,
                    markdown = excluded.markdown,
                    generated_at = excluded.generated_at
                """,
                (repository_slug, kind, fingerprint, markdown, generated_at),
            )
