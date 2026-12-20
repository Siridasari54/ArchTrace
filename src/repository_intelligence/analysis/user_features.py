"""User-facing feature discovery for the Feature Understanding page.

Groups detected entry points into *capabilities* — things a user can
actually do — rather than exposing raw routes/scripts/workflows. Every
feature is backed by verified static evidence: entry-point locations,
call-graph traced steps, touched files, and classified external/storage
call sites. Nothing is invented; untraceable parts stay empty.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import networkx as nx

from repository_intelligence.analysis.app_architecture import (
    build_import_roots,
    classify_unresolved_call,
    collect_internal_roots,
    is_dev_script_path,
    is_test_path,
)
from repository_intelligence.analysis.call_graph import CallGraphBuilder
from repository_intelligence.analysis.entry_points import (
    EntryPoint,
    EntryPointReport,
)
from repository_intelligence.analysis.features import detect_features
from repository_intelligence.core.models import (
    FunctionCallSite,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)

_MAX_FEATURES = 8
_MAX_STEPS = 15
_MAX_FILES = 12
_MAX_CALLS = 8
_MAX_ROUTE_GROUPS = 6
_CYCLE_SUFFIX = " (cycle)"

_ROUTE_PATH_RE = re.compile(r"'([^']+)'")

# Entry kinds that never represent a user-facing capability on their own.
_SKIP_KINDS = {
    "script_candidate",
    "django_settings",
    "django_urls",
}

# Feature ordering: user-facing surfaces first, internals last.
_KIND_PRIORITY = {
    "route_group": 0,
    "streamlit_app": 1,
    "wsgi_app": 2,
    "asgi_app": 2,
    "langgraph_workflow": 3,
    "cli_command": 4,
    "django_management": 4,
    "script_main": 5,
    "framework_app": 6,
}


@dataclass(frozen=True, slots=True)
class FeatureEvidence:
    """Verified evidence bundle for one user-facing feature."""

    feature_id: str
    title_hint: str
    entry_points: tuple[str, ...] = field(default_factory=tuple)
    entry_kinds: tuple[str, ...] = field(default_factory=tuple)
    steps: tuple[str, ...] = field(default_factory=tuple)
    files: tuple[str, ...] = field(default_factory=tuple)
    external_calls: tuple[str, ...] = field(default_factory=tuple)
    storage_calls: tuple[str, ...] = field(default_factory=tuple)
    confidence: str = "confirmed"


def discover_user_features(
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
    *,
    call_graph: nx.DiGraph | None,
    call_sites: tuple[FunctionCallSite, ...] | list[FunctionCallSite],
    entry_report: EntryPointReport,
    max_features: int = _MAX_FEATURES,
) -> tuple[FeatureEvidence, ...]:
    """Group entry points into user-facing capability features.

    Routes sharing a first path segment (``/github/*``) merge into one
    feature; workflows, UIs, CLI commands, and meaningful scripts each
    become their own feature. Test files and dev scripts are excluded.
    """
    if call_graph is None or call_graph.number_of_nodes() == 0:
        return ()

    import_roots = build_import_roots(analysis)
    internal_roots = collect_internal_roots(analysis)

    groups = _group_entries(entry_report.entries)
    features: list[FeatureEvidence] = []
    for group_key, entries in groups.items():
        if len(features) >= max_features:
            break
        feature = _build_feature_evidence(
            group_key,
            entries,
            call_graph=call_graph,
            call_sites=call_sites,
            import_roots=import_roots,
            internal_roots=internal_roots,
        )
        if feature is not None:
            features.append(feature)

    features.sort(
        key=lambda f: (
            _KIND_PRIORITY.get(f.entry_kinds[0] if f.entry_kinds else "", 9),
            f.title_hint.lower(),
        )
    )
    return tuple(features[:max_features])


def _is_dev_script(entry: EntryPoint) -> bool:
    """Return True for maintenance/dev scripts that are not user features."""
    return is_dev_script_path(entry.file_path)


def _route_group_key(entry: EntryPoint) -> str:
    """Group routes by their first meaningful path segment."""
    match = _ROUTE_PATH_RE.search(entry.detail)
    path = match.group(1) if match else ""
    segments = [s for s in path.split("/") if s]
    return segments[0] if segments else "(root)"


def _group_entries(
    entries: tuple[EntryPoint, ...] | list[EntryPoint],
) -> dict[str, list[EntryPoint]]:
    """Bucket entry points into capability groups, preserving order."""
    groups: dict[str, list[EntryPoint]] = {}
    route_files: set[str] = set()
    for entry in entries:
        if entry.kind == "route_handler":
            route_files.add(entry.file_path)

    for entry in entries:
        if entry.kind in _SKIP_KINDS or is_test_path(entry.file_path):
            continue
        if entry.kind in {"script_main", "cli_command"} and _is_dev_script(entry):
            continue
        # A bare framework app object adds no capability beyond its routes.
        if entry.kind == "framework_app" and entry.file_path in route_files:
            continue

        if entry.kind == "route_handler":
            key = f"route:{_route_group_key(entry)}"
        else:
            key = f"{entry.kind}:{entry.file_path}:{entry.line_number}"
        groups.setdefault(key, []).append(entry)
    return groups


def _build_feature_evidence(
    group_key: str,
    entries: list[EntryPoint],
    *,
    call_graph: nx.DiGraph,
    call_sites,
    import_roots: dict[str, str],
    internal_roots: set[str],
) -> FeatureEvidence | None:
    """Merge a group's entries into one evidence-backed feature."""
    entry_points = tuple(
        f"{e.file_path}:{e.line_number} [{e.kind}] {e.name}" for e in entries[:8]
    )
    kinds = tuple(dict.fromkeys(e.kind for e in entries))
    confidence = (
        "confirmed"
        if any(e.confidence == "confirmed" for e in entries)
        else "best_effort"
    )

    # Reuse the per-entry feature tracer, then merge its ordered steps.
    detected = detect_features(entries, call_graph, max_functions=_MAX_STEPS)
    steps: list[str] = []
    files: set[str] = set()
    for feature in detected:
        for step in feature.functions:
            if step not in steps:
                steps.append(step)
        files.update(feature.files)
        if feature.file_path:
            files.add(feature.file_path)
    steps = steps[:_MAX_STEPS]
    files = {f for f in files if f} | {e.file_path for e in entries}

    # Verified external/storage interactions inside the touched files.
    file_set = set(files)
    external: list[str] = []
    storage: list[str] = []
    seen_calls: set[str] = set()
    for site in call_sites:
        if site.caller_file not in file_set or site.callee_id is not None:
            continue
        category, module_name = classify_unresolved_call(
            site, import_roots=import_roots, internal_roots=internal_roots
        )
        if category is None:
            continue
        label = f"{module_name or site.callee_name} ({site.caller_file}:{site.line_number})"
        if label in seen_calls:
            continue
        seen_calls.add(label)
        (external if category == "external" else storage).append(label)
        if len(external) + len(storage) >= _MAX_CALLS:
            break

    title_hint = _title_hint(group_key, entries)
    return FeatureEvidence(
        feature_id=_slugify(group_key),
        title_hint=title_hint,
        entry_points=entry_points,
        entry_kinds=kinds,
        steps=tuple(steps),
        files=tuple(sorted(files))[:_MAX_FILES],
        external_calls=tuple(external[:_MAX_CALLS]),
        storage_calls=tuple(storage[:_MAX_CALLS]),
        confidence=confidence,
    )


def _title_hint(group_key: str, entries: list[EntryPoint]) -> str:
    """Deterministic display-name guess; the LLM may refine it."""
    if group_key.startswith("route:"):
        seg = group_key.split(":", 1)[1]
        return f"Route group /{seg}" if seg != "(root)" else "Root endpoint"
    entry = entries[0]
    name = PurePosixPath(entry.file_path).name
    if entry.kind == "langgraph_workflow":
        return "Orchestrated workflow"
    if entry.kind == "streamlit_app":
        return f"Interactive UI ({name})"
    if entry.kind == "framework_app":
        return "Web application"
    if entry.kind in {"cli_command", "django_management"}:
        return f"CLI: {entry.name}"
    if entry.kind == "script_main":
        return f"Script: {name}"
    return entry.name or name


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "feature"
