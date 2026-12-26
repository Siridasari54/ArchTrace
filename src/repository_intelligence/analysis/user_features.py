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
    is_dev_entry_point,
    is_test_path,
)
from repository_intelligence.analysis.app_architecture import ArchFlow
from repository_intelligence.analysis.entry_points import (
    EntryPoint,
    EntryPointReport,
)
from repository_intelligence.analysis.features import detect_features
from repository_intelligence.analysis.project_architecture import (
    ProjectArchitecture,
    UntracedRegion,
)
from repository_intelligence.core.models import (
    FunctionCallSite,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)

_MAX_FEATURES = 8
_MAX_STEPS = 15
_MAX_FILES = 12
_MAX_CALLS = 8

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
    """Evidence bundle for one capability or detected implementation."""

    feature_id: str
    title_hint: str
    entry_points: tuple[str, ...] = field(default_factory=tuple)
    entry_kinds: tuple[str, ...] = field(default_factory=tuple)
    steps: tuple[str, ...] = field(default_factory=tuple)
    files: tuple[str, ...] = field(default_factory=tuple)
    external_calls: tuple[str, ...] = field(default_factory=tuple)
    storage_calls: tuple[str, ...] = field(default_factory=tuple)
    confidence: str = "confirmed"
    category: str = "user-facing"
    status: str = "unverified"
    branches: tuple[str, ...] = field(default_factory=tuple)
    output_evidence: tuple[str, ...] = field(default_factory=tuple)
    description_evidence: tuple[str, ...] = field(default_factory=tuple)
    limitations: tuple[str, ...] = field(default_factory=tuple)
    related_group: str = ""
    trace_complete: bool = False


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
    """Return True for development, test, and operational entry points."""
    return is_dev_entry_point(entry)


def _route_group_key(entry: EntryPoint) -> str:
    """Keep distinct routes separate unless a verified workflow groups them."""
    return f"{entry.file_path}:{entry.line_number}:{entry.name}"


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
        if (
            entry.kind in _SKIP_KINDS
            or is_test_path(entry.file_path)
            or _is_dev_script(entry)
        ):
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

    # Include integrations only when their caller is on the traced call path.
    external: list[str] = []
    storage: list[str] = []
    seen_calls: set[str] = set()
    traced_callers = {
        node_id for feature in detected for node_id in feature.function_ids
    }
    for site in call_sites:
        if site.caller_id not in traced_callers or site.callee_id is not None:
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
        match = _ROUTE_PATH_RE.search(entries[0].detail)
        path = match.group(1) if match else ""
        return f"API route {path}" if path else f"API route: {entries[0].name}"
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


def feature_evidence_from_parts(parts: ProjectArchitecture) -> tuple[FeatureEvidence, ...]:
    """Project the shared Project Parts flows and classifications into features."""
    group_by_flow = {
        flow_id: group.title
        for group in parts.application_workflows
        for flow_id in group.flow_ids
    }
    coverage_by_entry = {
        _entry_identity(item.entry): item.status for item in parts.coverage
    }
    features = [
        _flow_evidence(flow, coverage_by_entry, group_by_flow)
        for flow in parts.flows
    ]
    features.extend(
        _untraced_interaction_evidence(region)
        for region in parts.untraced_regions
    )
    features.extend(
        _entry_evidence(
            entry,
            category=_entry_category(entry.kind),
            status="unreachable",
            limitation="The entry point is not reachable from a confirmed application entry point.",
        )
        for entry in parts.unreachable_entries
    )
    features.extend(
        _entry_evidence(
            entry,
            category=_entry_category(entry.kind),
            status="unverified",
            limitation="Static analysis could not verify this entry point or its runtime reachability.",
        )
        for entry in parts.unclear_entries
    )
    features.extend(
        _entry_evidence(
            coverage.entry,
            category=_entry_category(coverage.entry.kind),
            status=(
                "partially_active"
                if coverage.entry.confidence == "confirmed"
                else "unverified"
            ),
            limitation=coverage.reason or "No complete processing trace was established.",
        )
        for coverage in parts.coverage
        if coverage.status == "uncovered"
    )
    features.extend(
        _entry_evidence(
            entry,
            category="utility",
            status="unverified",
            limitation="Standalone developer or operational entry point; no user-facing application path is inferred.",
        )
        for entry in parts.dev_entries
    )
    return tuple(features)


def _flow_evidence(
    flow: ArchFlow,
    coverage_by_entry: dict[tuple[str, int, str, str], str],
    group_by_flow: dict[str, str],
) -> FeatureEvidence:
    entry = flow.entry
    entry_points = (
        (
            f"{entry.file_path}:{entry.line_number} "
            f"[{entry.kind}] {entry.name}"
        ),
    ) if entry is not None else ()
    stages = tuple(node for node in flow.nodes if node.kind == "stage")
    cautioned = tuple(node for node in stages if node.caution)
    trace_complete = bool(stages) and not flow.trace_truncated and not any(
        node.confidence == "inferred" for node in stages
    )
    if entry is None or entry.confidence != "confirmed":
        status = "unverified"
    elif stages and len(cautioned) == len(stages):
        status = "disabled"
    elif (
        coverage_by_entry.get(_entry_identity(entry)) != "traced"
        or not trace_complete
        or cautioned
    ):
        status = "partially_active"
    else:
        status = "active"

    node_labels = {node.node_id: node.label for node in flow.nodes}
    branch_edges = []
    for edge in flow.edges:
        source = next(
            (node for node in flow.nodes if node.node_id == edge.src), None
        )
        if source is None or not (
            source.branch or edge.label.lower().startswith("branch")
        ):
            continue
        branch_edges.append(
            f"{node_labels.get(edge.src, edge.src)} → "
            f"{node_labels.get(edge.dst, edge.dst)}"
            + (f" ({edge.label})" if edge.label else "")
        )
    branches = tuple(branch_edges)
    limitations: list[str] = [
        "Reachability is based on static analysis; runtime execution was not observed."
    ]
    if flow.trace_truncated:
        limitations.append("The static call trace reached its analysis limit.")
    if not trace_complete:
        limitations.append("Some execution steps could not be fully resolved.")
    if cautioned:
        paths = sorted({node.file_path for node in cautioned if node.file_path})
        if status == "disabled":
            limitations.append("Every traced processing step has placeholder or stub evidence.")
        else:
            limitations.append(
                "Placeholder or stub evidence affects: " + ", ".join(paths)
            )

    category = _entry_category(flow.entry_kind)
    description_evidence = ()
    if flow.entry_kind == "streamlit_app":
        description_evidence = (f"Source labels this interaction: {flow.title}.",)
    elif entry is not None:
        description_evidence = tuple(
            dict.fromkeys(
                node.docstring
                for node in stages
                if node.docstring
                and node.label.split(" (", 1)[0].rsplit(".", 1)[-1]
                == entry.name
            )
        )
    return FeatureEvidence(
        feature_id=flow.flow_id,
        title_hint=flow.title,
        entry_points=entry_points,
        entry_kinds=(flow.entry_kind,),
        steps=tuple(node.label for node in stages),
        files=tuple(
            sorted({node.file_path for node in flow.nodes if node.file_path})
        ),
        external_calls=tuple(
            node.label for node in flow.nodes if node.kind == "external"
        ),
        storage_calls=tuple(
            node.label for node in flow.nodes if node.kind == "storage"
        ),
        confidence=entry.confidence if entry is not None else "best_effort",
        category=category,
        status=status,
        branches=branches,
        output_evidence=tuple(
            f"{node.label}: {node.detail}"
            + (
                " (inferred from entry-point type)"
                if node.confidence == "inferred"
                else ""
            )
            for node in flow.nodes
            if node.kind == "output"
        ),
        description_evidence=description_evidence,
        limitations=tuple(limitations),
        related_group=group_by_flow.get(flow.flow_id, ""),
        trace_complete=trace_complete,
    )


def _entry_evidence(
    entry: EntryPoint,
    *,
    category: str,
    status: str,
    limitation: str,
) -> FeatureEvidence:
    """Represent a classified entry point that has no active traced flow."""
    title = _title_hint(
        (
            f"route:{entry.file_path}:{entry.line_number}:{entry.name}"
            if entry.kind == "route_handler"
            else ""
        ),
        [entry],
    )
    return FeatureEvidence(
        feature_id=_slugify(
            f"{entry.kind}-{entry.file_path}-{entry.line_number}-{entry.name}"
        ),
        title_hint=title,
        entry_points=(
            f"{entry.file_path}:{entry.line_number} [{entry.kind}] {entry.name}",
        ),
        entry_kinds=(entry.kind,),
        files=(entry.file_path,),
        confidence=entry.confidence,
        category=category,
        status=status,
        limitations=(limitation,),
    )


def _untraced_interaction_evidence(region: UntracedRegion) -> FeatureEvidence:
    entry = region.entry
    return FeatureEvidence(
        feature_id=_slugify(
            f"streamlit-region-{entry.file_path}-{region.line_number}-{region.title}"
        ),
        title_hint=region.title,
        entry_points=(
            f"{entry.file_path}:{region.line_number} "
            f"[streamlit interaction] {region.title}",
        ),
        entry_kinds=(entry.kind,),
        files=(entry.file_path,),
        confidence=entry.confidence,
        category="user-facing",
        status="unverified",
        description_evidence=(
            f"Source labels this UI interaction: {region.title}.",
        ),
        limitations=(
            "No internal processing function was resolved from this UI "
            "interaction; behavior remains unverified.",
        ),
    )


def _entry_category(kind: str) -> str:
    if kind == "streamlit_app":
        return "user-facing"
    if kind in {"route_handler", "framework_app", "wsgi_app", "asgi_app"}:
        return "api"
    if kind == "langgraph_workflow":
        return "implementation"
    return "utility"


def _entry_identity(entry: EntryPoint) -> tuple[str, int, str, str]:
    return entry.file_path, entry.line_number, entry.kind, entry.name
