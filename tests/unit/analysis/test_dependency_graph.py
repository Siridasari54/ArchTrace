"""Unit tests for FileDependencyGraphBuilder and internal import resolution."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.analysis.dependency_graph import (
    FileDependencyGraphBuilder,
)
from repository_intelligence.core.models import (
    FileParseResult,
    ImportInfo,
    RepositoryAnalysisResult,
)
from repository_intelligence.storage.sqlite_store import compute_repository_stats


def _analysis_from_imports(
    imports_by_file: dict[str, tuple[ImportInfo, ...]],
) -> RepositoryAnalysisResult:
    files = tuple(
        FileParseResult(file_path=path, imports=imports)
        for path, imports in sorted(imports_by_file.items())
    )
    return RepositoryAnalysisResult(
        repository_slug="test__repo",
        repo_path=Path("repo"),
        files=files,
        stats=compute_repository_stats(files),
    )


class TestFileDependencyGraphBuilder:
    """Verify internal import resolution, external filtering, and cycle safety."""

    def test_resolves_internal_imports_and_ignores_external_libraries(self) -> None:
        analysis = _analysis_from_imports(
            {
                "app.py": (
                    ImportInfo(
                        module="os",
                        file_path="app.py",
                        start_line=1,
                        end_line=1,
                    ),
                    ImportInfo(
                        module="services.auth",
                        name="login",
                        is_from_import=True,
                        file_path="app.py",
                        start_line=2,
                        end_line=2,
                    ),
                ),
                "services/auth.py": (
                    ImportInfo(
                        module="..models",
                        name="user",
                        is_from_import=True,
                        file_path="services/auth.py",
                        start_line=1,
                        end_line=1,
                    ),
                    ImportInfo(
                        module="json",
                        file_path="services/auth.py",
                        start_line=2,
                        end_line=2,
                    ),
                ),
                "models/__init__.py": (),
                "models/user.py": (),
            }
        )

        builder = FileDependencyGraphBuilder()
        graph = builder.build_graph(analysis)

        assert set(graph.nodes()) == {
            "app.py",
            "models/__init__.py",
            "models/user.py",
            "services/auth.py",
        }
        assert sorted(graph.edges()) == [
            ("app.py", "services/auth.py"),
            ("services/auth.py", "models/user.py"),
        ]

        deps = builder.get_file_dependencies(graph, "services/auth.py")
        assert deps.imports == ("models/user.py",)
        assert deps.imported_by == ("app.py",)
        assert builder.get_transitive_dependents(graph, "models/user.py") == [
            "app.py",
            "services/auth.py",
        ]

    def test_handles_circular_imports_safely(self) -> None:
        analysis = _analysis_from_imports(
            {
                "a.py": (
                    ImportInfo(
                        module="b",
                        file_path="a.py",
                        start_line=1,
                        end_line=1,
                    ),
                ),
                "b.py": (
                    ImportInfo(
                        module="a",
                        file_path="b.py",
                        start_line=1,
                        end_line=1,
                    ),
                ),
            }
        )

        builder = FileDependencyGraphBuilder()
        graph = builder.build_graph(analysis)

        cycles = builder.find_circular_dependencies(graph)
        assert len(cycles) == 1
        assert set(cycles[0]) == {"a.py", "b.py"}
        assert builder.get_transitive_dependents(graph, "a.py") == ["b.py"]
