"""System-level architecture extraction for the Project Parts page.

Builds a component diagram of the repository's *structure* — modules
grouped by role (UI, API, AI workflow, core logic, entry points) plus
aggregated external-service and storage nodes — from verified static
evidence: the file dependency graph, detected entry points, and
classified unresolved call sites.

This is deliberately separate from ``app_architecture``: that module
traces *runtime execution order* from entry points, while this module
describes *structural relationships* (who imports whom, who calls
external services). Import edges are not execution order.
"""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass, field

import networkx as nx

from repository_intelligence.analysis.app_architecture import (
    build_import_roots,
    classify_unresolved_call,
    collect_internal_roots,
    is_test_path,
)
from repository_intelligence.analysis.entry_points import (
    EntryPointReport,
    detect_entry_points,
)
from repository_intelligence.core.models import (
    FunctionCallSite,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)
from repository_intelligence.insights.architecture import (
    build_module_dependency_graph,
    choose_module_key_fn,
)

_MAX_MODULE_COMPONENTS = 10
_MAX_FILES_PER_COMPONENT = 8
_MAX_FUNCTIONS_PER_COMPONENT = 6
_MAX_IMPORTS_PER_COMPONENT = 6
_MAX_CALLS_PER_COMPONENT = 6
_MAX_EDGES = 40

# Third-party import roots that indicate AI/ML functionality inside a
# module even when no langgraph entry point was detected.
_AI_IMPORT_ROOTS = frozenset(
    {
        "langgraph",
        "langchain",
        "langchain_core",
        "langchain_openai",
        "langchain_anthropic",
        "langchain_groq",
        "openai",
        "anthropic",
        "groq",
        "cohere",
        "mistralai",
        "together",
        "replicate",
        "ollama",
        "transformers",
        "torch",
        "tensorflow",
        "sklearn",
        "scikit-learn",
        "numpy",
        "pandas",
        "mlflow",
        "wandb",
    }
)

_ROLE_LABEL = {
    "entry_point": "Entry point",
    "user_interface": "User interface",
    "api_layer": "API / web layer",
    "ai_workflow": "AI / ML component",
    "core_logic": "Core logic",
    "storage": "Databases & storage",
    "external": "External APIs & services",
}


@dataclass(frozen=True, slots=True)
class ArchComponent:
    """One structural component in the system architecture diagram."""

    component_id: str
    label: str
    role: str  # entry_point | user_interface | api_layer | ai_workflow | core_logic | storage | external
    detail: str
    files: tuple[str, ...] = field(default_factory=tuple)
    functions: tuple[str, ...] = field(default_factory=tuple)
    classes: tuple[str, ...] = field(default_factory=tuple)
    imports: tuple[str, ...] = field(default_factory=tuple)
    entry_kinds: tuple[str, ...] = field(default_factory=tuple)
    external_calls: tuple[str, ...] = field(default_factory=tuple)
    storage_calls: tuple[str, ...] = field(default_factory=tuple)
    confidence: str = "inferred"  # confirmed | inferred


@dataclass(frozen=True, slots=True)
class ArchComponentEdge:
    """A structural edge: ``import`` (module dependency) or ``calls``."""

    src: str
    dst: str
    weight: int = 1
    kind: str = "import"


@dataclass(frozen=True, slots=True)
class SystemArchitecture:
    """Components plus structural edges, with honest coverage notes."""

    components: tuple[ArchComponent, ...] = ()
    edges: tuple[ArchComponentEdge, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)


def build_system_architecture(
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
    *,
    file_graph: nx.DiGraph | None = None,
    call_graph: nx.DiGraph | None = None,
    call_sites: tuple[FunctionCallSite, ...] | list[FunctionCallSite] = (),
    entry_report: EntryPointReport | None = None,
) -> SystemArchitecture:
    """Extract the repository's structural component diagram."""
    report = entry_report or detect_entry_points(repo_result)

    file_paths = (
        [str(n) for n in file_graph.nodes()]
        if file_graph is not None and file_graph.number_of_nodes()
        else [p.file_path for p in analysis.files]
    )
    key_fn = choose_module_key_fn(file_paths)

    # Group parsed files by module.
    modules: dict[str, list] = {}
    for parsed in analysis.files:
        modules.setdefault(key_fn(parsed.file_path), []).append(parsed)
    modules = {
        name: files
        for name, files in modules.items()
        if not all(is_test_path(f.file_path) for f in files)
    }
    if not modules:
        return SystemArchitecture(
            notes=("No non-test modules could be identified.",)
        )

    # Per-module evidence: entry kinds, third-party imports, external and
    # storage call sites.
    module_entries: dict[str, list] = {}
    for entry in report.entries:
        module_entries.setdefault(key_fn(entry.file_path), []).append(entry)

    import_roots = build_import_roots(analysis)
    internal_roots = collect_internal_roots(analysis)
    module_calls: dict[str, Counter[str]] = {}
    module_storage: dict[str, Counter[str]] = {}
    for site in call_sites:
        module = key_fn(site.caller_file)
        if module not in modules:
            continue
        if site.callee_id is not None:
            continue
        category, module_name = classify_unresolved_call(
            site, import_roots=import_roots, internal_roots=internal_roots
        )
        if category == "external":
            module_calls.setdefault(module, Counter())[
                module_name or site.callee_name
            ] += 1
        elif category == "storage":
            module_storage.setdefault(module, Counter())[
                module_name or site.callee_name
            ] += 1

    in_degree = _call_graph_in_degree(call_graph)

    # Rank modules by structural importance, keep the top slice readable.
    module_graph = (
        build_module_dependency_graph(file_graph, key_fn=key_fn)
        if file_graph is not None and file_graph.number_of_edges()
        else nx.DiGraph()
    )
    degree = dict(module_graph.degree()) if module_graph.number_of_nodes() else {}
    ranked = sorted(
        modules,
        key=lambda m: (
            -(len(modules[m]) + degree.get(m, 0)),
            m,
        ),
    )
    kept = ranked[:_MAX_MODULE_COMPONENTS]
    dropped = ranked[_MAX_MODULE_COMPONENTS:]

    components: list[ArchComponent] = []
    comp_id_of: dict[str, str] = {}
    for module in kept:
        comp_id = _component_id(module)
        comp_id_of[module] = comp_id
        components.append(
            _build_component(
                module,
                comp_id,
                modules[module],
                module_entries.get(module, []),
                module_calls.get(module, Counter()),
                module_storage.get(module, Counter()),
                in_degree=in_degree,
                internal_roots=internal_roots,
            )
        )

    edges: list[ArchComponentEdge] = []
    for src, dst, data in (
        module_graph.edges(data=True) if module_graph.number_of_edges() else []
    ):
        if src in comp_id_of and dst in comp_id_of:
            edges.append(
                ArchComponentEdge(
                    src=comp_id_of[src],
                    dst=comp_id_of[dst],
                    weight=int(data.get("weight", 1)),
                    kind="import",
                )
            )

    # Aggregated synthetic components for external services and storage.
    external_total = Counter()
    storage_total = Counter()
    for module in kept:
        external_total.update(module_calls.get(module, Counter()))
        storage_total.update(module_storage.get(module, Counter()))

    if external_total:
        ext_id = "external_services"
        components.append(
            ArchComponent(
                component_id=ext_id,
                label="External APIs & AI services",
                role="external",
                detail=(
                    "Third-party services and APIs called by the "
                    "application code (HTTP clients, LLM providers, cloud "
                    "SDKs). Detected from unresolved call sites — static "
                    "evidence, not runtime confirmation."
                ),
                imports=tuple(sorted(external_total)[:_MAX_IMPORTS_PER_COMPONENT]),
                external_calls=tuple(
                    f"{name} ({count} call site{'s' if count != 1 else ''})"
                    for name, count in external_total.most_common(
                        _MAX_CALLS_PER_COMPONENT
                    )
                ),
                confidence="traced",
            )
        )
        for module in kept:
            total = sum(module_calls.get(module, Counter()).values())
            if total:
                edges.append(
                    ArchComponentEdge(
                        src=comp_id_of[module],
                        dst=ext_id,
                        weight=total,
                        kind="calls",
                    )
                )

    if storage_total:
        store_id = "data_storage"
        components.append(
            ArchComponent(
                component_id=store_id,
                label="Databases & storage",
                role="storage",
                detail=(
                    "Databases, caches, and file storage used by the "
                    "application. Detected from unresolved call sites — "
                    "static evidence, not runtime confirmation."
                ),
                imports=tuple(sorted(storage_total)[:_MAX_IMPORTS_PER_COMPONENT]),
                storage_calls=tuple(
                    f"{name} ({count} call site{'s' if count != 1 else ''})"
                    for name, count in storage_total.most_common(
                        _MAX_CALLS_PER_COMPONENT
                    )
                ),
                confidence="traced",
            )
        )
        for module in kept:
            total = sum(module_storage.get(module, Counter()).values())
            if total:
                edges.append(
                    ArchComponentEdge(
                        src=comp_id_of[module],
                        dst=store_id,
                        weight=total,
                        kind="calls",
                    )
                )

    notes: list[str] = []
    if dropped:
        notes.append(
            f"Showing the {len(kept)} most connected of {len(modules)} "
            f"modules; {len(dropped)} smaller modules are grouped into "
            "the diagram only via their dependency edges."
        )
    if not edges:
        notes.append(
            "No inter-module imports or external calls were detected; "
            "the diagram shows isolated components."
        )

    edges = _dedupe_edges(edges)[:_MAX_EDGES]
    return SystemArchitecture(
        components=tuple(components), edges=tuple(edges), notes=tuple(notes)
    )


def _build_component(
    module: str,
    comp_id: str,
    parsed_files: list,
    entries: list,
    external_calls: Counter[str],
    storage_calls: Counter[str],
    *,
    in_degree: dict[str, int],
    internal_roots: set[str],
) -> ArchComponent:
    """Assemble one module component with role classification."""
    files = tuple(sorted(f.file_path for f in parsed_files))[
        :_MAX_FILES_PER_COMPONENT
    ]
    classes = tuple(
        sorted({c.name for f in parsed_files for c in f.classes})
    )[:_MAX_IMPORTS_PER_COMPONENT]
    functions = _top_functions(parsed_files, in_degree=in_degree)
    imports = _module_imports(parsed_files, internal_roots)
    entry_kinds = tuple(dict.fromkeys(e.kind for e in entries))

    role = _classify_role(module, parsed_files, entry_kinds)
    confidence = (
        "confirmed"
        if role != "core_logic" or any(e.confidence == "confirmed" for e in entries)
        else "inferred"
    )
    detail = _role_detail(role, module, len(parsed_files))
    return ArchComponent(
        component_id=comp_id,
        label=module,
        role=role,
        detail=detail,
        files=files,
        functions=functions,
        classes=classes,
        imports=imports,
        entry_kinds=entry_kinds,
        external_calls=tuple(
            f"{name} ({count})"
            for name, count in external_calls.most_common(
                _MAX_CALLS_PER_COMPONENT
            )
        ),
        storage_calls=tuple(
            f"{name} ({count})"
            for name, count in storage_calls.most_common(
                _MAX_CALLS_PER_COMPONENT
            )
        ),
        confidence=confidence,
    )


def _classify_role(
    module: str,
    parsed_files: list,
    entry_kinds: tuple[str, ...],
) -> str:
    """Assign a structural role from entry kinds and imports."""
    kinds = set(entry_kinds)
    if "streamlit_app" in kinds:
        return "user_interface"
    if kinds & {"route_handler", "framework_app", "wsgi_app", "asgi_app"}:
        return "api_layer"
    if "langgraph_workflow" in kinds:
        return "ai_workflow"
    if kinds & {"script_main", "cli_command", "django_management"}:
        return "entry_point"

    roots = {
        imp.module.split(".", 1)[0]
        for f in parsed_files
        for imp in f.imports
        if imp.module
    }
    if roots & _AI_IMPORT_ROOTS:
        return "ai_workflow"
    return "core_logic"


def _role_detail(role: str, module: str, file_count: int) -> str:
    """One-line responsibility hint per role (generic, evidence-labeled)."""
    label = _ROLE_LABEL.get(role, role)
    base = (
        f"{label} — {file_count} file(s) grouped under `{module}`. "
        "Role inferred from detected entry points and imports."
    )
    specifics = {
        "entry_point": "Contains detected startup or command entry points.",
        "user_interface": "Hosts the interactive UI entry point.",
        "api_layer": "Contains HTTP route handlers or a web app object.",
        "ai_workflow": "Contains AI/ML orchestration or model calls.",
        "core_logic": "Implements internal application logic.",
        "storage": "Persistence layer used by other components.",
        "external": "Third-party services called by the application.",
    }
    return f"{base} {specifics.get(role, '')}".strip()


def _top_functions(parsed_files: list, *, in_degree: dict[str, int]) -> tuple[str, ...]:
    """Most-connected functions in the module, as ``name (file:line)``."""
    scored: list[tuple[int, int, str]] = []
    order = 0
    for parsed in parsed_files:
        for fn in parsed.functions:
            qname = (
                f"{fn.class_name}.{fn.name}" if fn.class_name else fn.name
            )
            node_id = f"{parsed.file_path}::{qname}"
            order += 1
            scored.append(
                (
                    in_degree.get(node_id, 0),
                    -order,
                    f"{fn.name} ({parsed.file_path}:{fn.start_line})",
                )
            )
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return tuple(item[2] for item in scored[:_MAX_FUNCTIONS_PER_COMPONENT])


def _module_imports(
    parsed_files: list, internal_roots: set[str]
) -> tuple[str, ...]:
    """Third-party imports used inside the module."""
    counts: Counter[str] = Counter()
    for parsed in parsed_files:
        for imp in parsed.imports:
            if not imp.module:
                continue
            root = imp.module.split(".", 1)[0]
            if root in sys.stdlib_module_names or root in internal_roots:
                continue
            counts[imp.module] += 1
    return tuple(module for module, _ in counts.most_common(_MAX_IMPORTS_PER_COMPONENT))


def _call_graph_in_degree(call_graph: nx.DiGraph | None) -> dict[str, int]:
    if call_graph is None or call_graph.number_of_nodes() == 0:
        return {}
    return {nid: call_graph.in_degree(nid) for nid in call_graph.nodes}


def _component_id(module: str) -> str:
    cleaned = "".join(c if c.isalnum() else "_" for c in module).strip("_")
    return f"comp_{cleaned or 'module'}"


def _dedupe_edges(edges: list[ArchComponentEdge]) -> list[ArchComponentEdge]:
    """Merge duplicate edges, keeping the strongest weight per pair+kind."""
    merged: dict[tuple[str, str, str], ArchComponentEdge] = {}
    for edge in edges:
        key = (edge.src, edge.dst, edge.kind)
        existing = merged.get(key)
        if existing is None or edge.weight > existing.weight:
            merged[key] = ArchComponentEdge(
                src=edge.src, dst=edge.dst, weight=edge.weight, kind=edge.kind
            )
    return list(merged.values())
