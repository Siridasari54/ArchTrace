"""SQLite metadata storage for extracted Python code intelligence."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from repository_intelligence.core.models import (
    ClassInfo,
    FileParseResult,
    FunctionInfo,
    ImportInfo,
    RepositoryAnalysisResult,
    RepositoryCodeStats,
    SymbolMatch,
)
from repository_intelligence.storage._db import sqlite_connection

_SCHEMA_SQL = """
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
            conn.executescript(_SCHEMA_SQL)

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
            repo_row = conn.execute(
                "SELECT id, slug, repo_path FROM repositories WHERE slug = ?",
                (repository_slug,),
            ).fetchone()
            if repo_row is None:
                return None

            repo_id = int(repo_row["id"])
            file_rows = conn.execute(
                """
                SELECT id, file_path, is_empty, syntax_error
                FROM files
                WHERE repository_id = ?
                ORDER BY file_path
                """,
                (repo_id,),
            ).fetchall()

            func_rows = conn.execute(
                """
                SELECT f.file_path, fn.*
                FROM functions fn
                JOIN files f ON fn.file_id = f.id
                WHERE f.repository_id = ?
                ORDER BY f.file_path, fn.start_line, fn.name
                """,
                (repo_id,),
            ).fetchall()

            class_rows = conn.execute(
                """
                SELECT f.file_path, c.*
                FROM classes c
                JOIN files f ON c.file_id = f.id
                WHERE f.repository_id = ?
                ORDER BY f.file_path, c.start_line, c.name
                """,
                (repo_id,),
            ).fetchall()

            import_rows = conn.execute(
                """
                SELECT f.file_path, i.*
                FROM imports i
                JOIN files f ON i.file_id = f.id
                WHERE f.repository_id = ?
                ORDER BY f.file_path, i.start_line, i.module
                """,
                (repo_id,),
            ).fetchall()

        functions_by_file: dict[int, list[FunctionInfo]] = defaultdict(list)
        methods_by_class: dict[tuple[int, str], list[FunctionInfo]] = defaultdict(list)
        for row in func_rows:
            fn = FunctionInfo(
                name=row["name"],
                file_path=row["file_path"],
                start_line=int(row["start_line"]),
                end_line=int(row["end_line"]),
                parameters=tuple(json.loads(row["parameters_json"])),
                return_annotation=row["return_annotation"],
                return_expressions=tuple(json.loads(row["return_expressions_json"])),
                is_async=bool(row["is_async"]),
                class_name=row["class_name"],
            )
            file_id = int(row["file_id"])
            if fn.class_name is None:
                functions_by_file[file_id].append(fn)
            else:
                methods_by_class[(file_id, fn.class_name)].append(fn)

        classes_by_file: dict[int, list[ClassInfo]] = defaultdict(list)
        for row in class_rows:
            file_id = int(row["file_id"])
            cls_name = row["name"]
            classes_by_file[file_id].append(
                ClassInfo(
                    name=cls_name,
                    file_path=row["file_path"],
                    start_line=int(row["start_line"]),
                    end_line=int(row["end_line"]),
                    bases=tuple(json.loads(row["bases_json"])),
                    methods=tuple(methods_by_class.get((file_id, cls_name), ())),
                )
            )

        imports_by_file: dict[int, list[ImportInfo]] = defaultdict(list)
        for row in import_rows:
            file_id = int(row["file_id"])
            imports_by_file[file_id].append(
                ImportInfo(
                    module=row["module"],
                    file_path=row["file_path"],
                    start_line=int(row["start_line"]),
                    end_line=int(row["end_line"]),
                    name=row["name"],
                    alias=row["alias"],
                    is_from_import=bool(row["is_from_import"]),
                )
            )

        files = tuple(
            FileParseResult(
                file_path=row["file_path"],
                functions=tuple(functions_by_file.get(int(row["id"]), ())),
                classes=tuple(classes_by_file.get(int(row["id"]), ())),
                imports=tuple(imports_by_file.get(int(row["id"]), ())),
                is_empty=bool(row["is_empty"]),
                syntax_error=row["syntax_error"],
            )
            for row in file_rows
        )
        stats = compute_repository_stats(files)
        return RepositoryAnalysisResult(
            repository_slug=repo_row["slug"],
            repo_path=Path(repo_row["repo_path"]),
            files=files,
            stats=stats,
        )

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
        cleaned = query.strip()
        if not cleaned:
            return []

        escaped = (
            cleaned.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        )
        like_pattern = f"%{escaped}%"
        matches: list[SymbolMatch] = []

        with self._connect() as conn:
            if symbol_type in (None, "function", "method"):
                type_filter = ""
                params: list[object] = [repository_slug, like_pattern]
                if symbol_type == "function":
                    type_filter = "AND fn.class_name IS NULL"
                elif symbol_type == "method":
                    type_filter = "AND fn.class_name IS NOT NULL"

                func_rows = conn.execute(
                    f"""
                    SELECT
                        f.file_path,
                        fn.name,
                        fn.class_name,
                        fn.parameters_json,
                        fn.return_annotation,
                        fn.is_async,
                        fn.start_line,
                        fn.end_line
                    FROM functions fn
                    JOIN files f ON fn.file_id = f.id
                    JOIN repositories r ON f.repository_id = r.id
                    WHERE r.slug = ?
                      AND LOWER(fn.name) LIKE LOWER(?) ESCAPE '\\'
                      {type_filter}
                    ORDER BY f.file_path, fn.start_line, fn.name
                    """,
                    params,
                ).fetchall()

                for row in func_rows:
                    fn_info = FunctionInfo(
                        name=row["name"],
                        file_path=row["file_path"],
                        start_line=int(row["start_line"]),
                        end_line=int(row["end_line"]),
                        parameters=tuple(json.loads(row["parameters_json"])),
                        return_annotation=row["return_annotation"],
                        is_async=bool(row["is_async"]),
                        class_name=row["class_name"],
                    )
                    matches.append(
                        SymbolMatch(
                            name=fn_info.name,
                            symbol_type="method" if fn_info.class_name else "function",
                            file_path=fn_info.file_path,
                            start_line=fn_info.start_line,
                            end_line=fn_info.end_line,
                            class_name=fn_info.class_name,
                            signature=fn_info.signature,
                        )
                    )

            if symbol_type in (None, "class"):
                class_rows = conn.execute(
                    """
                    SELECT
                        f.file_path,
                        c.name,
                        c.bases_json,
                        c.start_line,
                        c.end_line
                    FROM classes c
                    JOIN files f ON c.file_id = f.id
                    JOIN repositories r ON f.repository_id = r.id
                    WHERE r.slug = ?
                      AND LOWER(c.name) LIKE LOWER(?) ESCAPE '\\'
                    ORDER BY f.file_path, c.start_line, c.name
                    """,
                    (repository_slug, like_pattern),
                ).fetchall()

                for row in class_rows:
                    bases = json.loads(row["bases_json"])
                    base_text = f"({', '.join(bases)})" if bases else ""
                    matches.append(
                        SymbolMatch(
                            name=row["name"],
                            symbol_type="class",
                            file_path=row["file_path"],
                            start_line=int(row["start_line"]),
                            end_line=int(row["end_line"]),
                            class_name=None,
                            signature=f"class {row['name']}{base_text}",
                        )
                    )

        cleaned_lower = cleaned.lower()

        def _rank_key(item: SymbolMatch) -> tuple[int, int, int, int, str, int]:
            name_lower = item.name.lower()
            if name_lower == cleaned_lower:
                match_rank = 0
            elif name_lower.startswith(cleaned_lower):
                match_rank = 1
            elif f"_{cleaned_lower}" in name_lower or f".{cleaned_lower}" in name_lower:
                match_rank = 2
            else:
                match_rank = 3
            parts = item.file_path.replace("\\", "/").split("/")
            fname = parts[-1]
            is_test = int(
                fname.startswith("test_")
                or fname.endswith("_test.py")
                or "tests" in parts
            )
            kind_rank = {"class": 0, "function": 1, "method": 2}.get(
                item.symbol_type, 3
            )
            return (
                match_rank,
                is_test,
                kind_rank,
                len(item.name),
                item.file_path,
                item.start_line,
            )

        matches.sort(key=_rank_key)
        return matches

    def list_repositories(self) -> list[str]:
        """Return all repository slugs stored in the metadata database."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT slug FROM repositories ORDER BY slug"
            ).fetchall()
        return [str(row["slug"]) for row in rows]


def compute_repository_stats(files: tuple[FileParseResult, ...]) -> RepositoryCodeStats:
    """Compute aggregate code intelligence statistics across parsed files."""
    total_files = len(files)
    empty_files = sum(1 for item in files if item.is_empty)
    syntax_error_files = sum(1 for item in files if item.syntax_error is not None)
    parsed_files = total_files - empty_files - syntax_error_files
    total_functions = sum(len(item.functions) for item in files)
    total_classes = sum(len(item.classes) for item in files)
    total_methods = sum(
        len(cls.methods) for item in files for cls in item.classes
    )
    total_imports = sum(len(item.imports) for item in files)
    return RepositoryCodeStats(
        total_files=total_files,
        parsed_files=parsed_files,
        empty_files=empty_files,
        syntax_error_files=syntax_error_files,
        total_functions=total_functions,
        total_classes=total_classes,
        total_methods=total_methods,
        total_imports=total_imports,
    )
