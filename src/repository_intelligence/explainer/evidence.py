"""Deterministic repository evidence collection for the Project Explainer."""

from __future__ import annotations

import os
import re
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

import networkx as nx

from repository_intelligence.analysis.app_architecture import (
    build_import_roots,
    classify_unresolved_call,
    collect_internal_roots,
)
from repository_intelligence.analysis.entry_points import (
    EntryPointReport,
    detect_entry_points,
)
from repository_intelligence.analysis.user_features import (
    FeatureEvidence,
    discover_user_features,
)
from repository_intelligence.analysis.walkthrough import (
    build_entry_point_walkthroughs,
)
from repository_intelligence.insights.architecture import (
    build_module_dependency_graph,
    choose_module_key_fn,
)
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.models import (
    FunctionCallSite,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)
from repository_intelligence.explainer.models import (
    ImportantFile,
    KeyClass,
    KeyFunction,
    ModuleEvidence,
    ModuleFunction,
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
    "package.json",
)
_MAX_DEP_FILES = 6
_MAX_DEP_SEARCH_DEPTH = 3
_ENTRY_POINT_NAMES = {
    "main.py",
    "app.py",
    "__main__.py",
    "run.py",
    "manage.py",
    "wsgi.py",
    "asgi.py",
}
_MAX_TOP_IMPORTS = 12
_MAX_IMPORTANT_FILES = 5
_MAX_ENTRY_POINTS = 10
_MAX_KEY_FUNCTIONS = 8
_MAX_KEY_CLASSES = 8
_MAX_FLOW_STRINGS = 8
_MAX_MODULE_EDGES = 10
_MAX_TECH_MODULES = 10
_MAX_TECH_FILES = 4
_MAX_INTEGRATION_CALLS = 15
_MAX_SCAN_FILES = 80
_MAX_PLACEHOLDER_SIGNALS = 15
_MAX_HEAD_EXCERPTS = 3
_MAX_SIGNAL_EXCERPTS = 2
_EXCERPT_HEAD_LINES = 40
_EXCERPT_CHARS = 800
_SIGNAL_WINDOW = 12
_SNIPPET_CHARS = 900

# Lines that suggest unfinished, disabled, or placeholder behavior. These
# are *signals* for the LLM to weigh — not proof by themselves.
_PLACEHOLDER_RE = re.compile(
    r"NotImplementedError|placeholder|not implemented|TODO|FIXME|XXX|HACK|"
    r"#\s*disabled|DISABLED|disabled due to|is disabled|if False:|"
    r"pragma:\s*no cover",
    re.IGNORECASE,
)


def collect_project_evidence(
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
    *,
    settings: RepositorySettings | None = None,
    file_graph: nx.DiGraph | None = None,
    call_graph: nx.DiGraph | None = None,
    call_sites: tuple[FunctionCallSite, ...] | list[FunctionCallSite] = (),
    entry_report: EntryPointReport | None = None,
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
    detected = entry_report or detect_entry_points(repo_result, settings=cfg)
    entry_point_lines = tuple(
        f"{e.file_path}:{e.line_number} [{e.kind}/{e.confidence}] "
        f"{e.name} — {e.detail}"
        for e in detected.entries[:_MAX_ENTRY_POINTS]
    )
    important = _find_important_files(analysis, file_graph=file_graph)
    important_paths = {item.file_path for item in important}
    notable_imports = _find_notable_imports(analysis)

    user_features: tuple[FeatureEvidence, ...] = ()
    integration_calls: tuple[str, ...] = ()
    if call_sites and call_graph is not None and call_graph.number_of_nodes():
        user_features = discover_user_features(
            repo_result,
            analysis,
            call_graph=call_graph,
            call_sites=call_sites,
            entry_report=detected,
        )
        integration_calls = _find_integration_calls(call_sites, analysis)

    scan_files = _prioritize_scan_files(
        repo_result, entry_points, important
    )
    placeholder_raw = _scan_placeholder_signals(reader, root, scan_files)
    code_excerpts = _collect_code_excerpts(
        reader, root, entry_points, important, placeholder_raw
    )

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
        dependency_files=_read_snippets(
            reader, root, _DEP_FILE_CANDIDATES, ignored_dirs=cfg.ignored_dirs
        ),
        readme_excerpt=_read_first_doc(
            reader, root, _DOC_CANDIDATES, ignored_dirs=cfg.ignored_dirs
        ),
        entry_point_candidates=entry_points,
        entry_points=entry_point_lines,
        key_functions=_find_key_functions(analysis, important_paths),
        important_files=important,
        module_dependency_edges=(
            file_graph.number_of_edges() if file_graph is not None else 0
        ),
        key_classes=_find_key_classes(analysis),
        execution_flows=_find_execution_flows(detected, call_graph),
        module_connections=_find_module_connections(file_graph),
        notable_imports=notable_imports,
        user_features=user_features,
        technology_usage=_find_technology_usage(analysis, notable_imports),
        integration_calls=integration_calls,
        code_excerpts=code_excerpts,
        placeholder_signals=tuple(
            f"{path}:{line} — {text}" for path, line, text in placeholder_raw
        ),
    )


def _read_snippets(
    reader: SafeFileReader,
    root: Path,
    candidates: tuple[str, ...],
    *,
    ignored_dirs: frozenset[str] = frozenset(),
) -> tuple[tuple[str, str], ...]:
    """Read small excerpts of dependency/config files, including nested ones."""
    snippets: list[tuple[str, str]] = []
    for rel_path in _find_dep_files(
        root, candidates, ignored_dirs=ignored_dirs
    )[:_MAX_DEP_FILES]:
        try:
            data = reader.read_file(root, rel_path)
        except Exception:
            continue
        snippets.append((data.relative_path, data.content[:_SNIPPET_CHARS]))
    return tuple(snippets)


def _find_dep_files(
    root: Path,
    candidates: tuple[str, ...],
    *,
    ignored_dirs: frozenset[str],
    max_depth: int = _MAX_DEP_SEARCH_DEPTH,
) -> list[str]:
    """Locate dependency manifests anywhere in the repo, root files first."""
    wanted = set(candidates)
    found: list[tuple[int, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        depth = 0 if str(rel_dir) == "." else len(rel_dir.parts)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in ignored_dirs and not d.startswith(".")
        )
        if depth >= max_depth:
            dirnames[:] = []
        for name in filenames:
            if name in wanted:
                rel = Path(dirpath, name).relative_to(root).as_posix()
                found.append((depth, rel))
    found.sort(key=lambda item: (item[0], item[1]))
    return [rel for _, rel in found]


def _read_first_doc(
    reader: SafeFileReader,
    root: Path,
    candidates: tuple[str, ...],
    *,
    ignored_dirs: frozenset[str] = frozenset(),
) -> str:
    """Return the first readable README-style documentation excerpt."""
    for rel_path in _find_dep_files(
        root, candidates, ignored_dirs=ignored_dirs, max_depth=2
    ):
        try:
            data = reader.read_file(root, rel_path)
        except Exception:
            continue
        return data.content[:_SNIPPET_CHARS]
    return ""


def _find_important_files(
    analysis: RepositoryAnalysisResult,
    *,
    file_graph: nx.DiGraph | None = None,
) -> tuple[ImportantFile, ...]:
    """Rank files by dependency centrality + symbol density as importance heuristic."""
    scored: list[tuple[int, str, str]] = []
    for parsed in analysis.files:
        in_deg = (
            file_graph.in_degree(parsed.file_path)
            if file_graph is not None and parsed.file_path in file_graph
            else 0
        )
        out_deg = (
            file_graph.out_degree(parsed.file_path)
            if file_graph is not None and parsed.file_path in file_graph
            else 0
        )
        score = (
            in_deg * 4
            + out_deg * 2
            + len(parsed.functions)
            + len(parsed.classes)
            + len(parsed.imports)
        )
        if score <= 0:
            continue
        reason_parts = [
            f"{len(parsed.functions)} functions",
            f"{len(parsed.classes)} classes",
            f"{len(parsed.imports)} imports",
        ]
        if in_deg:
            reason_parts.insert(0, f"imported by {in_deg} file(s)")
        scored.append((score, parsed.file_path, ", ".join(reason_parts)))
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


def _find_key_classes(
    analysis: RepositoryAnalysisResult,
) -> tuple[KeyClass, ...]:
    """Pick the most substantial classes, preferring ones with more methods."""
    scored: list[tuple[int, str, KeyClass]] = []
    for parsed in analysis.files:
        for cls in parsed.classes:
            scored.append(
                (
                    -len(cls.methods),
                    f"{parsed.file_path}:{cls.start_line}",
                    KeyClass(
                        name=cls.name,
                        file_path=parsed.file_path,
                        line_number=cls.start_line,
                        method_count=len(cls.methods),
                    ),
                )
            )
    scored.sort(key=lambda item: (item[0], item[1]))
    return tuple(item[2] for item in scored[:_MAX_KEY_CLASSES])


def _find_execution_flows(
    detected: EntryPointReport,
    call_graph: nx.DiGraph | None,
) -> tuple[str, ...]:
    """Trace callees from entry points into readable execution-order paths."""
    if call_graph is None or call_graph.number_of_nodes() == 0:
        return ()
    flows: list[str] = []
    seen: set[str] = set()
    for wt in build_entry_point_walkthroughs(
        detected.entries[:8], call_graph, max_depth=3, max_paths=3
    ):
        for path in wt.paths[:3]:
            if len(flows) >= _MAX_FLOW_STRINGS:
                return tuple(flows)
            steps = " -> ".join(
                f"{step.name} ({step.file_path}:{step.line_number})"
                for step in path
            )
            flow = (
                f"{wt.entry.file_path}:{wt.entry.line_number} "
                f"[{wt.entry.kind}] {wt.entry.name}: {steps}"
            )
            if flow not in seen:
                seen.add(flow)
                flows.append(flow)
    return tuple(flows)


def _find_module_connections(
    file_graph: nx.DiGraph | None,
) -> tuple[str, ...]:
    """Describe how major modules depend on each other, strongest first."""
    if file_graph is None or file_graph.number_of_edges() == 0:
        return ()
    key_fn = choose_module_key_fn(file_graph.nodes())
    module_graph = build_module_dependency_graph(file_graph, key_fn=key_fn)
    edges = sorted(
        module_graph.edges(data=True),
        key=lambda item: -item[2].get("weight", 1),
    )
    return tuple(
        f"{src} -> {dst} ({data.get('weight', 1)} file imports)"
        for src, dst, data in edges[:_MAX_MODULE_EDGES]
    )


def _internal_roots(analysis: RepositoryAnalysisResult) -> set[str]:
    """Every directory segment and module/file stem that counts as internal."""
    internal: set[str] = {"__init__"}
    for parsed in analysis.files:
        parts = PurePosixPath(parsed.file_path).parts
        internal.update(parts[:-1])
        internal.add(PurePosixPath(parsed.file_path).stem)
    return internal


def _third_party_modules(
    analysis: RepositoryAnalysisResult,
) -> dict[str, Counter[str]]:
    """Map each third-party import module to the repo files importing it."""
    internal = _internal_roots(analysis)
    usage: dict[str, Counter[str]] = {}
    for parsed in analysis.files:
        seen: set[str] = set()
        for imp in parsed.imports:
            if not imp.module:
                continue
            root = imp.module.split(".", 1)[0]
            if root in sys.stdlib_module_names or root in internal:
                continue
            if imp.module in seen:
                continue
            seen.add(imp.module)
            usage.setdefault(imp.module, Counter())[parsed.file_path] += 1
    return usage


def _find_notable_imports(
    analysis: RepositoryAnalysisResult,
) -> tuple[tuple[str, int], ...]:
    """Return third-party imports (frameworks, SDKs, databases) by frequency."""
    file_counts: Counter[str] = Counter()
    for module, files in _third_party_modules(analysis).items():
        file_counts[module] = sum(files.values())
    return tuple(file_counts.most_common(_MAX_TOP_IMPORTS))


def _find_technology_usage(
    analysis: RepositoryAnalysisResult,
    notable_imports: tuple[tuple[str, int], ...],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Show which repo files actually import each notable third-party module."""
    usage = _third_party_modules(analysis)
    wanted = {module for module, _count in notable_imports[:_MAX_TECH_MODULES]}
    rows: list[tuple[str, tuple[str, ...]]] = []
    for module in sorted(wanted, key=lambda m: -sum(usage[m].values())):
        files = tuple(sorted(usage[module])[:_MAX_TECH_FILES])
        rows.append((module, files))
    return tuple(rows)


def _find_integration_calls(
    call_sites: tuple[FunctionCallSite, ...] | list[FunctionCallSite],
    analysis: RepositoryAnalysisResult,
) -> tuple[str, ...]:
    """Classify unresolved external/storage call sites across the repository."""
    import_roots = build_import_roots(analysis)
    internal_roots = collect_internal_roots(analysis)
    calls: list[str] = []
    seen: set[str] = set()
    for site in call_sites:
        if site.callee_id is not None:
            continue
        category, module_name = classify_unresolved_call(
            site, import_roots=import_roots, internal_roots=internal_roots
        )
        if category is None:
            continue
        label = (
            f"{category}: {module_name or site.callee_name} "
            f"({site.caller_file}:{site.line_number})"
        )
        if label in seen:
            continue
        seen.add(label)
        calls.append(label)
        if len(calls) >= _MAX_INTEGRATION_CALLS:
            break
    return tuple(calls)


_MAX_MODULES = 8
_MAX_MODULE_FILES = 10
_MAX_MODULE_FUNCTIONS = 8
_MAX_MODULE_IMPORTS = 6
_MAX_MODULE_ENTRY_POINTS = 6
_MAX_MODULE_EXTERNAL_CALLS = 6


def collect_module_evidence(
    analysis: RepositoryAnalysisResult,
    *,
    key_fn,
    call_graph: nx.DiGraph | None = None,
    call_sites: tuple[FunctionCallSite, ...] | list[FunctionCallSite] = (),
    entry_report: EntryPointReport | None = None,
    max_modules: int = _MAX_MODULES,
) -> tuple[ModuleEvidence, ...]:
    """Collect per-module facts for AI-generated responsibility explanations.

    Modules are grouped with the same ``key_fn`` used by the architecture
    views. Function importance is ranked by call-graph in-degree when a
    call graph is available, so central functions surface first.
    """
    in_degree: dict[str, int] = {}
    if call_graph is not None:
        in_degree = {nid: call_graph.in_degree(nid) for nid in call_graph.nodes}

    groups: dict[str, list] = {}
    for parsed in analysis.files:
        groups.setdefault(key_fn(parsed.file_path), []).append(parsed)

    def is_test_module(name: str) -> bool:
        return "test" in name.lower()

    ranked = sorted(
        groups.items(),
        key=lambda item: (
            is_test_module(item[0]),
            -len(item[1]),
            item[0],
        ),
    )

    import_roots = build_import_roots(analysis)
    internal_roots = collect_internal_roots(analysis)
    report = entry_report

    modules: list[ModuleEvidence] = []
    for name, parsed_files in ranked[:max_modules]:
        file_paths = sorted(p.file_path for p in parsed_files)
        module_files = set(file_paths)

        functions: list[tuple[int, ModuleFunction]] = []
        classes: list[str] = []
        import_counts: Counter[str] = Counter()
        for parsed in parsed_files:
            for cls in parsed.classes:
                classes.append(cls.name)
                for method in cls.methods:
                    functions.append(
                        (
                            -in_degree.get(
                                f"{method.file_path}::{cls.name}.{method.name}", 0
                            ),
                            ModuleFunction(
                                name=f"{cls.name}.{method.name}",
                                file_path=method.file_path,
                                line_number=method.start_line,
                                signature=method.signature,
                            ),
                        )
                    )
            for fn in parsed.functions:
                if fn.class_name:
                    continue  # methods already added via their class
                functions.append(
                    (
                        -in_degree.get(f"{fn.file_path}::{fn.name}", 0),
                        ModuleFunction(
                            name=fn.name,
                            file_path=fn.file_path,
                            line_number=fn.start_line,
                            signature=fn.signature,
                        ),
                    )
                )
            for imp in parsed.imports:
                if not imp.module:
                    continue
                root = imp.module.split(".", 1)[0]
                if root in sys.stdlib_module_names or root in internal_roots:
                    continue
                import_counts[imp.module] += 1

        functions.sort(key=lambda item: (item[0], item[1].file_path, item[1].line_number))
        module_functions = tuple(fn for _, fn in functions[:_MAX_MODULE_FUNCTIONS])

        entry_points: list[str] = []
        if report is not None:
            for ep in report.entries:
                if ep.file_path in module_files:
                    entry_points.append(
                        f"{ep.file_path}:{ep.line_number} [{ep.kind}] {ep.name}"
                    )

        external_calls: list[str] = []
        seen_calls: set[str] = set()
        for site in call_sites:
            if site.caller_file not in module_files or site.callee_id is not None:
                continue
            category, module_name = classify_unresolved_call(
                site, import_roots=import_roots, internal_roots=internal_roots
            )
            if category is None:
                continue
            label = f"{category}: {module_name or site.callee_name} ({site.caller_file}:{site.line_number})"
            if label not in seen_calls:
                seen_calls.add(label)
                external_calls.append(label)
            if len(external_calls) >= _MAX_MODULE_EXTERNAL_CALLS:
                break

        modules.append(
            ModuleEvidence(
                name=name,
                files=tuple(file_paths[:_MAX_MODULE_FILES]),
                functions=module_functions,
                classes=tuple(sorted(set(classes))[:12]),
                imports=tuple(
                    mod for mod, _ in import_counts.most_common(_MAX_MODULE_IMPORTS)
                ),
                entry_points=tuple(entry_points[:_MAX_MODULE_ENTRY_POINTS]),
                external_calls=tuple(external_calls),
            )
        )
    return tuple(modules)


def _prioritize_scan_files(
    repo_result: RepositoryIngestionResult,
    entry_candidates: tuple[str, ...],
    important: tuple[ImportantFile, ...],
) -> list[str]:
    """Order repo files so entry points and important files are scanned first."""
    ordered: list[str] = []
    seen: set[str] = set()
    for path in (
        *entry_candidates,
        *(item.file_path for item in important),
        *sorted(repo_result.file_paths),
    ):
        if path not in seen:
            seen.add(path)
            ordered.append(path)
    return ordered[:_MAX_SCAN_FILES]


def _scan_placeholder_signals(
    reader: SafeFileReader,
    root: Path,
    file_paths: list[str],
) -> list[tuple[str, int, str]]:
    """Find lines suggesting disabled, placeholder, or unfinished code."""
    signals: list[tuple[str, int, str]] = []
    for rel_path in file_paths:
        try:
            data = reader.read_file(root, rel_path)
        except Exception:  # noqa: BLE001 - unreadable files are skipped
            continue
        for line_no, line in enumerate(data.content.splitlines(), 1):
            if _PLACEHOLDER_RE.search(line):
                signals.append((rel_path, line_no, line.strip()[:60]))
                if len(signals) >= _MAX_PLACEHOLDER_SIGNALS:
                    return signals
    return signals


def _collect_code_excerpts(
    reader: SafeFileReader,
    root: Path,
    entry_candidates: tuple[str, ...],
    important: tuple[ImportantFile, ...],
    signals: list[tuple[str, int, str]],
) -> tuple[tuple[str, str], ...]:
    """Collect bounded code excerpts: entry/important file heads plus
    windows around placeholder signals so the LLM sees real code."""
    excerpts: list[tuple[str, str]] = []
    used: set[str] = set()

    head_candidates = list(entry_candidates[:3]) + [
        item.file_path for item in important
    ]
    for rel_path in dict.fromkeys(head_candidates):
        if len(excerpts) >= _MAX_HEAD_EXCERPTS or rel_path in used:
            continue
        text = _read_excerpt(reader, root, rel_path, head_lines=_EXCERPT_HEAD_LINES)
        if text:
            excerpts.append((rel_path, text))
            used.add(rel_path)

    signal_files: dict[str, int] = {}
    for path, line_no, _text in signals:
        signal_files.setdefault(path, line_no)
    for rel_path, line_no in list(signal_files.items())[:_MAX_SIGNAL_EXCERPTS]:
        if rel_path in used:
            continue
        text = _read_excerpt(
            reader,
            root,
            rel_path,
            around_line=line_no,
            window=_SIGNAL_WINDOW,
        )
        if text:
            excerpts.append((f"{rel_path} (near line {line_no})", text))
            used.add(rel_path)
    return tuple(excerpts)


def _read_excerpt(
    reader: SafeFileReader,
    root: Path,
    rel_path: str,
    *,
    head_lines: int | None = None,
    around_line: int | None = None,
    window: int = _SIGNAL_WINDOW,
) -> str:
    """Read a bounded excerpt of a file: head lines or a line window."""
    try:
        data = reader.read_file(root, rel_path)
    except Exception:  # noqa: BLE001 - skip unreadable files
        return ""
    lines = data.content.splitlines()
    if around_line is not None:
        start = max(0, around_line - window - 1)
        end = min(len(lines), around_line + window)
        excerpt = "\n".join(lines[start:end])
    else:
        excerpt = "\n".join(lines[: head_lines or _EXCERPT_HEAD_LINES])
    return excerpt[:_EXCERPT_CHARS]
