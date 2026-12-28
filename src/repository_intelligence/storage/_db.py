"""Shared SQLite connection helper for RepoMind storage modules."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from repository_intelligence.core.exceptions import MetadataStorageError


@contextmanager
def sqlite_connection(
    db_path: Path | str,
    *,
    label: str = "SQLite",
    row_factory: bool = False,
    foreign_keys: bool = False,
) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection, ensure parent dirs exist, and close it after use."""
    path = Path(db_path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with closing(sqlite3.connect(path, timeout=5.0)) as conn:
            conn.execute("PRAGMA busy_timeout = 5000")
            if str(path) != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL")
            if row_factory:
                conn.row_factory = sqlite3.Row
            if foreign_keys:
                conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                yield conn
    except sqlite3.Error as exc:
        raise MetadataStorageError(f"{label} operation failed: {exc}") from exc
