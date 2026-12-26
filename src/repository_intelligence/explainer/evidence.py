"""Deterministic repository evidence collection for the Project Explainer."""

from __future__ import annotations

import ast
import os
import re
import sys
from collections import Counter
from collections.abc import Collection
from pathlib import Path, PurePosixPath

import networkx as nx

from repository_intelligence.analysis.app_architecture import (
    build_import_roots,
    is_test_path,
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
from repository_intelligence.explainer.reachability import (
    compute_reachable_files,
    compute_unreachable_entry_points,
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
_MAX_SCAN_FILES = 100
_MAX_PLACEHOLDER_SIGNALS = 20
_MAX_HEAD_EXCERPTS = 2
_MAX_SIGNAL_EXCERPTS = 4
_MAX_DOCSTRINGS = 8
_DOCSTRING_CHARS = 180
_EXCERPT_HEAD_LINES = 25
_EXCERPT_CHARS = 550
_SIGNAL_WINDOW = 6
_SNIPPET_CHARS = 650

# Strong signals indicate genuinely disabled, stubbed, or placeholder behavior.
# Weak signals are maintenance comments collected only after strong signals.
_STRONG_PLACEHOLDER_RE = re.compile(
    r"NotImplementedError|placeholder|not implemented|"
    r"#\s*disabled|\bdisabled due to\b|\bis disabled\b|if False:",
    re.IGNORECASE,
)
_WEAK_PLACEHOLDER_RE = re.compile(
    r"\b(?:TODO|FIXME|XXX|HACK)\b|pragma:\s*no cover",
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

    reachable_files = compute_reachable_files(
        call_graph, detected, file_graph=file_graph, call_sites=call_sites
    )
    unreachable_entry_keys = compute_unreachable_entry_points(
        detected, reachable_files
    )
    reachable_tech, unreachable_tech = _split_technology_reachability(
        analysis, notable_imports, reachable_files
    )
    unreachable_workflow_signals = _find_unreachable_workflow_signals(
        detected, unreachable_entry_keys
    )

    scan_files = _prioritize_scan_files(
        repo_result, entry_points, important, reachable_files=reachable_files
    )
    placeholder_raw = _scan_placeholder_signals(reader, root, scan_files)
    disabled_feature_terms = _disabled_feature_terms(
        analysis, placeholder_raw, detected
    )
    code_excerpts = _collect_code_excerpts(
        reader, root, entry_points, important, placeholder_raw
    )
    docstrings = _collect_docstrings(
        reader, root, entry_points, important, reachable_files=reachable_files
    )
    all_placeholder_signals = tuple(
        [
            *unreachable_workflow_signals,
            *(f"{path}:{line} — {text}" for path, line, text in placeholder_raw),
        ][:_MAX_PLACEHOLDER_SIGNALS]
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
        placeholder_signals=all_placeholder_signals,
        docstrings=docstrings,
        reachable_technology_usage=reachable_tech,
        unreachable_technologies=unreachable_tech,
        unreachable_entry_points=unreachable_entry_keys or (),
        disabled_feature_terms=disabled_feature_terms,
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
            if not imp.module or imp.module.startswith("."):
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




def scan_placeholder_files(
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
    *,
    settings: RepositorySettings | None = None,
    reachable_files: set[str] | None = None,
) -> frozenset[str]:
    """Return repo-relative paths containing strong stub/placeholder code.

    Uses the same strong-signal patterns and file prioritization as the
    Project Guide evidence scan, so module explanations and guide
    limitations agree on what counts as disabled or unfinished.
    """
    cfg = settings or RepositorySettings()
    reader = SafeFileReader(cfg)
    root = repo_result.local_path
    entry_candidates = tuple(
        sorted(
            {
                item.file_path
                for item in analysis.files
                if PurePosixPath(item.file_path).name
                in {
                    "main.py",
                    "app.py",
                    "manage.py",
                    "wsgi.py",
                    "asgi.py",
                }
            }
        )
    )
    scan_files = _prioritize_scan_files(
        repo_result, entry_candidates, (), reachable_files=reachable_files
    )
    hits: set[str] = set()
    for rel_path in scan_files:
        try:
            data = reader.read_file(root, rel_path)
        except Exception:  # noqa: BLE001 - unreadable files are skipped
            continue
        for line in data.content.splitlines():
            stripped = line.strip()[:120]
            if _looks_like_string_check(stripped):
                continue
            if _STRONG_PLACEHOLDER_RE.search(line):
                hits.add(rel_path)
                break
    return frozenset(hits)


def _split_technology_reachability(
    analysis: RepositoryAnalysisResult,
    notable_imports: tuple[tuple[str, int], ...],
    reachable_files: set[str] | None,
) -> tuple[
    tuple[tuple[str, tuple[str, ...]], ...],
    tuple[tuple[str, tuple[str, ...]], ...],
]:
    """Partition third-party imports into reachable vs unreachable-only.

    When reachability cannot be determined (``reachable_files is None``),
    both tuples are returned empty so callers do not mislabel imports as
    dead code.
    """
    if reachable_files is None:
        return (), ()

    usage = _third_party_modules(analysis)
    reachable_rows: list[tuple[str, tuple[str, ...]]] = []
    unreachable_rows: list[tuple[str, tuple[str, ...]]] = []
    for module in sorted(usage, key=lambda m: -sum(usage[m].values())):
        files = sorted(usage[module])
        hit_files = [f for f in files if f in reachable_files]
        if hit_files:
            reachable_rows.append((module, tuple(hit_files[:_MAX_TECH_FILES])))
        else:
            non_test = [f for f in files if not is_test_path(f)]
            if non_test:
                unreachable_rows.append(
                    (module, tuple(non_test[:_MAX_TECH_FILES]))
                )
    return (
        tuple(reachable_rows[:_MAX_TECH_MODULES]),
        tuple(unreachable_rows[:_MAX_TECH_MODULES]),
    )


def _prioritize_scan_files(
    repo_result: RepositoryIngestionResult,
    entry_candidates: tuple[str, ...],
    important: tuple[ImportantFile, ...],
    *,
    reachable_files: set[str] | None = None,
) -> list[str]:
    """Order repo files so reachable app code is scanned before tests."""
    ordered: list[str] = []
    seen: set[str] = set()
    reachable_non_test = sorted(
        p for p in (reachable_files or ()) if not is_test_path(p)
    )
    all_non_test = sorted(
        p for p in repo_result.file_paths if not is_test_path(p)
    )
    all_test = sorted(
        p for p in repo_result.file_paths if is_test_path(p)
    )
    for path in (
        *entry_candidates,
        *(item.file_path for item in important if not is_test_path(item.file_path)),
        *reachable_non_test,
        *all_non_test,
        *all_test,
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
    """Find lines suggesting disabled, placeholder, or unfinished code.

    Strong signals (disabled/placeholder/NotImplementedError) are always
    kept ahead of weaker comments (TODO/FIXME/pragma) so real runtime
    limitations are never crowded out within the bounded budget.
    """
    strong: list[tuple[str, int, str]] = []
    weak: list[tuple[str, int, str]] = []
    for rel_path in file_paths:
        if is_test_path(rel_path) and len(strong) >= _MAX_PLACEHOLDER_SIGNALS:
            continue
        try:
            data = reader.read_file(root, rel_path)
        except Exception:  # noqa: BLE001 - unreadable files are skipped
            continue
        for line_no, line in enumerate(data.content.splitlines(), 1):
            stripped = line.strip()[:120]
            if _looks_like_string_check(stripped):
                continue
            if _STRONG_PLACEHOLDER_RE.search(line):
                strong.append((rel_path, line_no, stripped))
                if len(strong) >= _MAX_PLACEHOLDER_SIGNALS:
                    return strong
            elif (
                len(weak) < _MAX_PLACEHOLDER_SIGNALS
                and not is_test_path(rel_path)
                and _WEAK_PLACEHOLDER_RE.search(line)
            ):
                weak.append((rel_path, line_no, stripped))
    return (strong + weak)[:_MAX_PLACEHOLDER_SIGNALS]


def _looks_like_string_check(line: str) -> bool:
    """Ignore validator code that searches text for placeholder keywords."""
    low = line.lower()
    if low.startswith(("if ", "elif ")) and ("in response" in low or "in text" in low):
        return True
    return "response contains placeholder" in low


def _find_unreachable_workflow_signals(
    detected: EntryPointReport,
    unreachable_entry_keys: tuple[str, ...] | None,
) -> list[str]:
    """Report workflow definitions (e.g. LangGraph) never called by the app."""
    if unreachable_entry_keys is None:
        return []
    keys = set(unreachable_entry_keys)
    signals: list[str] = []
    for entry in detected.entries:
        if entry.kind != "langgraph_workflow":
            continue
        if f"{entry.file_path}:{entry.line_number}" in keys:
            signals.append(
                f"{entry.file_path}:{entry.line_number} — "
                f"Unused {entry.name} workflow (never called from any app entry point)"
            )
    return signals


# Words too generic to identify a disabled feature when derived from
# enclosing function names.
_FEATURE_TERM_STOPWORDS = frozenset(
    {
        "main", "app", "run", "runner", "self", "init", "setup", "start",
        "test", "tests", "testing", "demo", "example", "examples",
        "util", "utils", "helper", "helpers", "handler", "handlers",
        "endpoint", "endpoints", "script", "scripts", "cli", "command",
        "commands", "service", "services", "module", "modules",
        "function", "functions", "method", "methods", "class", "classes",
        "object", "objects", "value", "values", "result", "results",
        "data", "file", "files", "path", "paths", "name", "names",
        "type", "types", "text", "content", "contents", "response",
        "responses", "request", "requests", "default", "param", "params",
        "args", "kwargs", "return", "returns", "import", "imports",
        "from", "with", "this", "that", "none", "true", "false",
        "get", "set", "post", "put", "delete", "index", "home",
        "web", "http", "https", "api", "json", "str", "int", "list",
        "dict", "tuple", "bool", "float", "len", "print", "input",
        "open", "read", "write", "load", "save", "stop", "teardown",
        "fixture", "conftest", "async", "await", "lambda", "global",
        "local", "pass", "raise", "try", "except", "finally", "else",
        "elif", "for", "while", "new", "old", "first", "last", "next",
        "previous", "all", "any", "each", "every", "some", "more",
        "most", "other", "another", "such", "only", "same",
        "different", "many", "much", "very", "just", "also", "than",
        "then", "when", "where", "which", "who", "what", "how", "why",
        "can", "could", "will", "would", "shall", "should", "may",
        "might", "must", "about", "after", "again", "between", "before",
        "under", "over", "through", "during", "without", "within",
        "plus", "minus", "per", "via", "etc",
        # Generic verbs/nouns that appear in almost any feature name and
        # therefore cannot identify WHICH feature is disabled.
        "handle", "handles", "process", "processes", "processing",
        "check", "checks", "build", "builds", "building",
        "generate", "generates", "generating", "report", "reports",
        "create", "creates", "creating", "query", "queries",
        "fetch", "fetches", "send", "sends", "update", "updates",
        "execute", "executes", "executing", "compute", "computes",
        "search", "searches", "validate", "validates", "score",
        "scores", "step", "steps", "status", "task", "tasks",
        "user", "users", "items", "item", "docs", "doc", "record",
        "records", "pipeline", "work", "works", "working", "make",
        "makes", "call", "calls", "calling", "handle_request",
    }
)


def _feature_term_words(name: str) -> list[str]:
    """Split an identifier (snake/camel/dotted) into significant words."""
    words: list[str] = []
    for part in re.split(r"[^A-Za-z0-9]+", name):
        for sub in re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", part):
            low = sub.lower()
            if len(low) >= 4 and low not in _FEATURE_TERM_STOPWORDS:
                words.append(low)
    return words


# Hard stub markers mean the enclosing code path itself does not work.
# Soft "disabled" markers may instead be an optional stage toggled off
# inside an otherwise-working function, so they only implicate feature
# names when the enclosing function is short enough to be a real stub.
_HARD_STUB_RE = re.compile(
    r"NotImplementedError|placeholder|not implemented", re.IGNORECASE
)
_STUB_FUNCTION_MAX_LINES = 25


def _enclosing_function(funcs: list, line_no: int):
    """Smallest function/method whose line range contains ``line_no``."""
    best = None
    best_span = None
    for fn in funcs:
        if fn.start_line <= line_no <= fn.end_line:
            span = fn.end_line - fn.start_line
            if best is None or span < best_span:
                best, best_span = fn, span
    return best


def _entry_targets_function(entry, fn) -> bool:
    """True when ``entry`` denotes the same implementation as ``fn``."""
    targets = {str(t) for t in getattr(entry, "target_functions", ())}
    if fn.name in targets:
        return True
    # Tolerate decorators: an entry's reported line may sit a few lines
    # above the ``def`` line recorded for the function.
    return fn.start_line - 3 <= entry.line_number <= fn.end_line


def _disabled_feature_terms(
    analysis: RepositoryAnalysisResult,
    placeholder_raw: list[tuple[str, int, str]],
    detected: EntryPointReport,
) -> tuple[str, ...]:
    """Feature terms implied by strong placeholder signals.

    A hard stub marker (``NotImplementedError``, ``placeholder``,
    ``not implemented``) inside a function implicates THAT function's name
    as a feature that does not actually work — e.g. a dummy body inside
    ``run_evaluation`` yields the term ``evaluation``. Only entry points
    that denote the same stubbed function contribute their names, so one
    stubbed route does not implicate sibling working routes in the same
    file. Soft "disabled" markers only count inside short functions, so a
    commented-out optional stage in a large working function does not
    implicate the whole feature. A hard stub at module level (outside any
    function) falls back to the file's module name as the feature anchor.
    Weak TODO-style signals never count.
    """
    strong_by_file: dict[str, list[tuple[int, bool]]] = {}
    for rel_path, line_no, text in placeholder_raw:
        if _STRONG_PLACEHOLDER_RE.search(text):
            is_hard = bool(_HARD_STUB_RE.search(text))
            strong_by_file.setdefault(rel_path, []).append((line_no, is_hard))
    if not strong_by_file:
        return ()

    funcs_by_file: dict[str, list] = {}
    for parsed in analysis.files:
        if parsed.file_path not in strong_by_file:
            continue
        funcs = list(parsed.functions)
        for cls in parsed.classes:
            funcs.extend(cls.methods)
        funcs_by_file[parsed.file_path] = funcs

    entries_by_file: dict[str, list] = {}
    for entry in detected.entries:
        entries_by_file.setdefault(entry.file_path, []).append(entry)

    terms: set[str] = set()
    for rel_path, signals in strong_by_file.items():
        funcs = funcs_by_file.get(rel_path, [])
        file_terms: set[str] = set()
        for line_no, is_hard in signals:
            fn = _enclosing_function(funcs, line_no)
            if fn is not None:
                fn_lines = fn.end_line - fn.start_line + 1
                if is_hard or fn_lines <= _STUB_FUNCTION_MAX_LINES:
                    file_terms.update(_feature_term_words(fn.name))
                    for entry in entries_by_file.get(rel_path, []):
                        if _entry_targets_function(entry, fn):
                            file_terms.update(_feature_term_words(entry.name))
            elif is_hard:
                # Module-level hard stub with no enclosing function: the
                # module/file name is the only honest feature anchor.
                file_terms.update(
                    _feature_term_words(PurePosixPath(rel_path).stem)
                )
        terms.update(file_terms)
    return tuple(sorted(terms))


def _collect_docstrings(
    reader: SafeFileReader,
    root: Path,
    entry_candidates: tuple[str, ...],
    important: tuple[ImportantFile, ...],
    *,
    reachable_files: set[str] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Extract concise module and class/function docstrings from key files."""
    candidates: list[str] = []
    seen: set[str] = set()
    for path in (
        *entry_candidates,
        *(item.file_path for item in important if not is_test_path(item.file_path)),
        *sorted(p for p in (reachable_files or ()) if not is_test_path(p)),
    ):
        if path not in seen:
            seen.add(path)
            candidates.append(path)

    docs: list[tuple[str, str]] = []
    for rel_path in candidates:
        if len(docs) >= _MAX_DOCSTRINGS:
            break
        try:
            data = reader.read_file(root, rel_path)
            tree = ast.parse(data.content, filename=rel_path)
        except Exception:  # noqa: BLE001 - skip unreadable or unparseable files
            continue
        mod_doc = ast.get_docstring(tree, clean=True)
        if mod_doc:
            summary = " ".join(mod_doc.split())[:_DOCSTRING_CHARS]
            docs.append((rel_path, summary))
            if len(docs) >= _MAX_DOCSTRINGS:
                break
            continue
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node, clean=True)
                if doc:
                    summary = " ".join(doc.split())[:_DOCSTRING_CHARS]
                    docs.append((f"{rel_path}:{node.lineno}", summary))
                    break
    return tuple(docs)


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
        item.file_path for item in important if not is_test_path(item.file_path)
    ]
    for rel_path in dict.fromkeys(head_candidates):
        if len(excerpts) >= _MAX_HEAD_EXCERPTS or rel_path in used:
            continue
        text = _read_excerpt(reader, root, rel_path, head_lines=_EXCERPT_HEAD_LINES)
        if text:
            excerpts.append((rel_path, text))
            used.add(rel_path)

    signal_files: dict[str, int] = {}
    for path, line_no, text in signals:
        if is_test_path(path):
            continue
        if _STRONG_PLACEHOLDER_RE.search(text):
            signal_files.setdefault(path, line_no)
    if not signal_files:
        for path, line_no, _text in signals:
            if not is_test_path(path):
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
    """Read a bounded excerpt of a file, keeping ``around_line`` centered."""
    try:
        data = reader.read_file(root, rel_path)
    except Exception:  # noqa: BLE001 - skip unreadable files
        return ""
    lines = data.content.splitlines()
    if around_line is not None and 1 <= around_line <= len(lines):
        # Always include the target signal line even when preceded by long docstrings.
        target = lines[around_line - 1]
        before = lines[max(0, around_line - window - 1) : around_line - 1]
        after = lines[around_line : min(len(lines), around_line + window)]
        kept_before: list[str] = []
        kept_after: list[str] = []
        used = len(target)
        # Expand symmetrically around the target line until budget is reached.
        for idx in range(max(len(before), len(after))):
            if idx < len(before):
                cand = before[len(before) - 1 - idx]
                if used + len(cand) + 1 <= _EXCERPT_CHARS:
                    kept_before.append(cand)
                    used += len(cand) + 1
            if idx < len(after):
                cand = after[idx]
                if used + len(cand) + 1 <= _EXCERPT_CHARS:
                    kept_after.append(cand)
                    used += len(cand) + 1
        kept_before.reverse()
        excerpt = "\n".join([*kept_before, target, *kept_after])
        return excerpt[:_EXCERPT_CHARS]
    excerpt = "\n".join(lines[: head_lines or _EXCERPT_HEAD_LINES])
    return excerpt[:_EXCERPT_CHARS]
