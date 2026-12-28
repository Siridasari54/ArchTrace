"""SQLite metadata storage for extracted Python code intelligence.

Write path (``save_analysis``) lives here; schema in ``sqlite_schema``;
read/reconstruction queries in ``sqlite_read``.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from repository_intelligence.core.models import (
    FunctionInfo,
    RepositoryAnalysisResult,
    RepositoryCodeStats,
    SymbolMatch,
)
from repository_intelligence.storage._db import sqlite_connection
from repository_intelligence.storage.sqlite_read import (
    compute_repository_stats,  # noqa: F401  (re-export)
    load_analysis,
    search_symbols,
)



class SQLiteMetadataStore:
    """Persist and query extracted repository code metadata using built-in sqlite3."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._initialize_schema()

    @property
    def db_path(self) -> Path:
        """Return the configured SQLite database file path."""
        return self._db_path

    def _connect(self):
        """Open a SQLite connection with foreign keys enabled and ensure closure."""
        return sqlite_connection(
            self._db_path,
            label="SQLite",
            row_factory=True,
            foreign_keys=True,
        )

    def _initialize_schema(self) -> None:
        """Create metadata tables and indexes if they do not exist."""
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def save_analysis(self, analysis: RepositoryAnalysisResult) -> None:
        """Insert or replace stored AST metadata for a repository."""
        analyzed_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM repositories WHERE slug = ?",
                (analysis.repository_slug,),
            )
            cursor = conn.execute(
                """
                INSERT INTO repositories (slug, repo_path, analyzed_at)
                VALUES (?, ?, ?)
                """,
                (analysis.repository_slug, str(analysis.repo_path), analyzed_at),
            )
            repository_id = int(cursor.lastrowid)

            for file_result in analysis.files:
                file_cursor = conn.execute(
                    """
                    INSERT INTO files (repository_id, file_path, is_empty, syntax_error)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        repository_id,
                        file_result.file_path,
                        int(file_result.is_empty),
                        file_result.syntax_error,
                    ),
                )
                file_id = int(file_cursor.lastrowid)

                self._insert_functions(conn, file_id, file_result.functions)
                for cls in file_result.classes:
                    conn.execute(
                        """
                        INSERT INTO classes (
                            file_id, name, bases_json, start_line, end_line
                        )
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            file_id,
                            cls.name,
                            json.dumps(list(cls.bases)),
                            cls.start_line,
                            cls.end_line,
                        ),
                    )
                    self._insert_functions(conn, file_id, cls.methods)

                if file_result.imports:
                    conn.executemany(
                        """
                        INSERT INTO imports (
                            file_id, module, name, alias, is_from_import,
                            start_line, end_line
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                file_id,
                                imp.module,
                                imp.name,
                                imp.alias,
                                int(imp.is_from_import),
                                imp.start_line,
                                imp.end_line,
                            )
                            for imp in file_result.imports
                        ],
                    )

    @staticmethod
    def _insert_functions(
        conn: sqlite3.Connection,
        file_id: int,
        functions: tuple[FunctionInfo, ...],
    ) -> None:
        if not functions:
            return
        conn.executemany(
            """
            INSERT INTO functions (
                file_id, name, class_name, parameters_json, return_annotation,
                return_expressions_json, is_async, start_line, end_line
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    file_id,
                    fn.name,
                    fn.class_name,
                    json.dumps(list(fn.parameters)),
                    fn.return_annotation,
                    json.dumps(list(fn.return_expressions)),
                    int(fn.is_async),
                    fn.start_line,
                    fn.end_line,
                )
                for fn in functions
            ],
        )

    def get_analysis(self, repository_slug: str) -> RepositoryAnalysisResult | None:
        """Retrieve complete stored AST metadata for a repository slug."""
        with self._connect() as conn:
            return load_analysis(conn, repository_slug)

    def get_stats(self, repository_slug: str) -> RepositoryCodeStats | None:
        """Return summary statistics for a stored repository analysis."""
        analysis = self.get_analysis(repository_slug)
        return analysis.stats if analysis is not None else None

    def search_symbols(
        self,
        repository_slug: str,
        query: str,
        *,
        symbol_type: str | None = None,
    ) -> list[SymbolMatch]:
        """Search stored functions, classes, and methods by name (case-insensitive)."""
        with self._connect() as conn:
            return search_symbols(
                conn,
                repository_slug,
                query,
                symbol_type=symbol_type,
            )

    def list_repositories(self) -> list[str]:
        """Return all repository slugs stored in the metadata database."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT slug FROM repositories ORDER BY slug"
            ).fetchall()
        return [str(row["slug"]) for row in rows]


"""SQLite schema for the code-intelligence metadata store."""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS repositories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT UNIQUE NOT NULL,
    repo_path TEXT NOT NULL,
    analyzed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repository_id INTEGER NOT NULL,
    file_path TEXT NOT NULL,
    is_empty INTEGER NOT NULL,
    syntax_error TEXT,
    FOREIGN KEY (repository_id) REFERENCES repositories(id) ON DELETE CASCADE,
    UNIQUE (repository_id, file_path)
);

CREATE TABLE IF NOT EXISTS functions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    class_name TEXT,
    parameters_json TEXT NOT NULL,
    return_annotation TEXT,
    return_expressions_json TEXT NOT NULL,
    is_async INTEGER NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS classes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    bases_json TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS imports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL,
    module TEXT NOT NULL,
    name TEXT,
    alias TEXT,
    is_from_import INTEGER NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_files_repo ON files(repository_id);
CREATE INDEX IF NOT EXISTS idx_functions_file_name ON functions(file_id, name);
CREATE INDEX IF NOT EXISTS idx_classes_file_name ON classes(file_id, name);
CREATE INDEX IF NOT EXISTS idx_imports_file ON imports(file_id);
"""
