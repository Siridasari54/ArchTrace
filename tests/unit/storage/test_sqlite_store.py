"""Unit tests for SQLiteMetadataStore."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.core.models import (
    ClassInfo,
    FileParseResult,
    FunctionInfo,
    ImportInfo,
    RepositoryAnalysisResult,
)
from repository_intelligence.storage.sqlite_store import (
    SQLiteMetadataStore,
    compute_repository_stats,
)


def _build_sample_analysis(repo_path: Path) -> RepositoryAnalysisResult:
    files = (
        FileParseResult(
            file_path="app.py",
            functions=(
                FunctionInfo(
                    name="run_app",
                    file_path="app.py",
                    start_line=5,
                    end_line=8,
                    parameters=("debug: bool = False",),
                    return_annotation="None",
                    return_expressions=("None",),
                ),
            ),
            imports=(
                ImportInfo(
                    module="services.auth",
                    name="AuthService",
                    file_path="app.py",
                    start_line=1,
                    end_line=1,
                    is_from_import=True,
                ),
            ),
        ),
        FileParseResult(
            file_path="broken.py",
            syntax_error="SyntaxError at line 1: invalid syntax",
        ),
        FileParseResult(file_path="empty.py", is_empty=True),
        FileParseResult(
            file_path="services/auth.py",
            classes=(
                ClassInfo(
                    name="AuthService",
                    file_path="services/auth.py",
                    start_line=1,
                    end_line=6,
                    bases=("BaseService",),
                    methods=(
                        FunctionInfo(
                            name="authenticate",
                            file_path="services/auth.py",
                            start_line=2,
                            end_line=4,
                            parameters=("self", "user: str"),
                            return_annotation="bool",
                            return_expressions=("True",),
                            class_name="AuthService",
                        ),
                    ),
                ),
            ),
        ),
    )
    return RepositoryAnalysisResult(
        repository_slug="octocat__sample",
        repo_path=repo_path,
        files=files,
        stats=compute_repository_stats(files),
    )


class TestSQLiteMetadataStore:
    """Verify SQLite persistence, retrieval, and symbol search."""

    def test_saves_and_retrieves_complete_repository_analysis(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "metadata" / "repomind.db"
        store = SQLiteMetadataStore(db_path)
        analysis = _build_sample_analysis(tmp_path / "repo")

        store.save_analysis(analysis)
        loaded = store.get_analysis("octocat__sample")

        assert loaded is not None
        assert loaded == analysis
        assert loaded.stats.total_files == 4
        assert loaded.stats.parsed_files == 2
        assert loaded.stats.empty_files == 1
        assert loaded.stats.syntax_error_files == 1
        assert loaded.stats.total_functions == 1
        assert loaded.stats.total_classes == 1
        assert loaded.stats.total_methods == 1
        assert loaded.stats.total_imports == 1
        assert store.list_repositories() == ["octocat__sample"]

    def test_replaces_existing_analysis_cleanly_on_resave(
        self, tmp_path: Path
    ) -> None:
        store = SQLiteMetadataStore(tmp_path / "repomind.db")
        first = _build_sample_analysis(tmp_path / "repo")
        store.save_analysis(first)

        updated_files = (
            FileParseResult(
                file_path="only.py",
                functions=(
                    FunctionInfo(
                        name="ping",
                        file_path="only.py",
                        start_line=1,
                        end_line=2,
                    ),
                ),
            ),
        )
        second = RepositoryAnalysisResult(
            repository_slug="octocat__sample",
            repo_path=tmp_path / "repo",
            files=updated_files,
            stats=compute_repository_stats(updated_files),
        )
        store.save_analysis(second)

        loaded = store.get_analysis("octocat__sample")
        assert loaded == second
        assert store.get_stats("missing__repo") is None

    def test_searches_symbols_by_name_and_type_case_insensitively(
        self, tmp_path: Path
    ) -> None:
        store = SQLiteMetadataStore(tmp_path / "repomind.db")
        store.save_analysis(_build_sample_analysis(tmp_path / "repo"))

        auth_matches = store.search_symbols("octocat__sample", "auth")
        assert [(m.symbol_type, m.name, m.file_path, m.start_line) for m in auth_matches] == [
            ("class", "AuthService", "services/auth.py", 1),
            ("method", "authenticate", "services/auth.py", 2),
        ]

        methods_only = store.search_symbols(
            "octocat__sample", "auth", symbol_type="method"
        )
        assert len(methods_only) == 1
        assert methods_only[0].symbol_type == "method"
        assert methods_only[0].class_name == "AuthService"

        # Underscore should match literally, not as a SQL single-char wildcard
        underscore_matches = store.search_symbols("octocat__sample", "run_app")
        assert [m.name for m in underscore_matches] == ["run_app"]
        assert store.search_symbols("octocat__sample", "runXapp") == []
        assert store.search_symbols("octocat__sample", "   ") == []
