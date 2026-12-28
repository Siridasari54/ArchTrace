"""Read-side queries for the SQLite metadata store.

Row→model reconstruction for ``get_analysis`` and ranked symbol search,
kept separate from the store class and write path.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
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


def load_analysis(
    conn: sqlite3.Connection, repository_slug: str
) -> RepositoryAnalysisResult | None:
    """Retrieve complete stored AST metadata for a repository slug."""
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


def search_symbols(
    conn: sqlite3.Connection,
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
