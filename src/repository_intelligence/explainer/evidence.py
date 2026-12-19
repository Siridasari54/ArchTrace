"""Deterministic repository evidence collection for the Project Explainer."""

from __future__ import annotations

from collections import Counter
from pathlib import Path, PurePosixPath

import networkx as nx

from repository_intelligence.analysis.entry_points import detect_entry_points
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.models import (
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)
from repository_intelligence.explainer.models import (
    ImportantFile,
    KeyFunction,
    ProjectEvidence,
)
from repository_intelligence.ingestion.file_reader import SafeFileReader

_DOC_CANDIDATES = (
    "README.md",
    "README.rst",
    "README.txt",
    "readme.md",
)
_DEP_FILE_CANDIDATES = (
    "requirements.txt",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "Pipfile",
    "environment.yml",
)
_ENTRY_POINT_NAMES = {
    "main.py",
    "app.py",
    "__main__.py",
    "run.py",
    "manage.py",
    "wsgi.py",
    "asgi.py",
}
_MAX_TOP_IMPORTS = 15
_MAX_IMPORTANT_FILES = 5
_MAX_ENTRY_POINTS = 20
_MAX_KEY_FUNCTIONS = 12
_SNIPPET_CHARS = 1500


def collect_project_evidence(
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
    *,
    settings: RepositorySettings | None = None,
    file_graph: nx.DiGraph | None = None,
) -> ProjectEvidence:
    """Collect verifiable repository facts for LLM-backed project explanation."""
    cfg = settings or RepositorySettings()
    reader = SafeFileReader(cfg)
    root = repo_result.local_path
    stats = analysis.stats

    dir_counts: Counter[str] = Counter()
    for rel_path in repo_result.file_paths:
        parts = PurePosixPath(rel_path).parts
        dir_counts[parts[0] if len(parts) > 1 else "(root)"] += 1

    import_counts: Counter[str] = Counter()
    for parsed in analysis.files:
        for imp in parsed.imports:
            if imp.module:
                import_counts[imp.module] += 1

    entry_points = tuple(
        sorted(
            {
                item.file_path
                for item in analysis.files
                if PurePosixPath(item.file_path).name in _ENTRY_POINT_NAMES
            }
        )[:5]
    )
    detected = detect_entry_points(repo_result, settings=cfg)
    entry_point_lines = tuple(
        f"{e.file_path}:{e.line_number} [{e.kind}/{e.confidence}] "
        f"{e.name} — {e.detail}"
        for e in detected.entries[:_MAX_ENTRY_POINTS]
    )
    important = _find_important_files(analysis)
    important_paths = {item.file_path for item in important}

    return ProjectEvidence(
        repository_slug=repo_result.repository.slug,
        repo_url=repo_result.repository.normalized_url,
        total_files=stats.total_files,
        total_functions=stats.total_functions,
        total_classes=stats.total_classes,
        total_methods=stats.total_methods,
        total_imports=stats.total_imports,
        top_level_dirs=tuple(dir_counts.most_common()),
        top_imports=tuple(import_counts.most_common(_MAX_TOP_IMPORTS)),
        dependency_files=_read_snippets(reader, root, _DEP_FILE_CANDIDATES),
        readme_excerpt=_read_first_doc(reader, root, _DOC_CANDIDATES),
        entry_point_candidates=entry_points,
        entry_points=entry_point_lines,
        key_functions=_find_key_functions(analysis, important_paths),
        important_files=important,
        module_dependency_edges=(
            file_graph.number_of_edges() if file_graph is not None else 0
        ),
    )


def _read_snippets(
    reader: SafeFileReader, root: Path, candidates: tuple[str, ...]
) -> tuple[tuple[str, str], ...]:
    """Read small excerpts of dependency/config files that exist."""
    snippets: list[tuple[str, str]] = []
    for name in candidates:
        try:
            data = reader.read_file(root, name)
        except Exception:
            continue
        snippets.append((data.relative_path, data.content[:_SNIPPET_CHARS]))
    return tuple(snippets)


def _read_first_doc(
    reader: SafeFileReader, root: Path, candidates: tuple[str, ...]
) -> str:
    """Return the first readable README-style documentation excerpt."""
    for name in candidates:
        try:
            data = reader.read_file(root, name)
        except Exception:
            continue
        return data.content[:_SNIPPET_CHARS]
    return ""


def _find_important_files(
    analysis: RepositoryAnalysisResult,
) -> tuple[ImportantFile, ...]:
    """Rank files by extracted symbol/import density as importance heuristic."""
    scored: list[tuple[int, str, str]] = []
    for parsed in analysis.files:
        score = len(parsed.functions) + len(parsed.classes) + len(parsed.imports)
        if score <= 0:
            continue
        reason = (
            f"{len(parsed.functions)} functions, "
            f"{len(parsed.classes)} classes, {len(parsed.imports)} imports"
        )
        scored.append((score, parsed.file_path, reason))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return tuple(
        ImportantFile(file_path=path, reason=reason)
        for _, path, reason in scored[:_MAX_IMPORTANT_FILES]
    )


def _find_key_functions(
    analysis: RepositoryAnalysisResult, preferred_paths: set[str]
) -> tuple[KeyFunction, ...]:
    """Pick notable functions/methods, preferring important files, with locations."""
    candidates: list[tuple[int, str, KeyFunction]] = []
    for parsed in analysis.files:
        functions = list(parsed.functions) + [
            method for cls in parsed.classes for method in cls.methods
        ]
        for fn in functions:
            priority = 0 if parsed.file_path in preferred_paths else 1
            qname = f"{fn.class_name}.{fn.name}" if fn.class_name else fn.name
            candidates.append(
                (
                    priority,
                    f"{parsed.file_path}:{fn.start_line}",
                    KeyFunction(
                        name=qname,
                        file_path=parsed.file_path,
                        line_number=fn.start_line,
                        signature=fn.signature,
                    ),
                )
            )
    candidates.sort(key=lambda item: (item[0], item[1]))
    return tuple(item[2] for item in candidates[:_MAX_KEY_FUNCTIONS])
