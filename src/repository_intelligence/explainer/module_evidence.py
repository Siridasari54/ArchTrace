"""Per-module evidence for AI-generated Module Responsibilities.

Groups parsed files into modules and attaches honest status flags
(active / partially used / dev-only / unreachable / placeholder) so the
explainer never describes dormant or stubbed code as live functionality.
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Collection
from pathlib import PurePosixPath

import networkx as nx

from repository_intelligence.analysis.app_architecture import (
    build_import_roots,
    classify_unresolved_call,
    collect_internal_roots,
    is_test_path,
)
from repository_intelligence.analysis.entry_points import EntryPointReport
from repository_intelligence.core.models import (
    FunctionCallSite,
    RepositoryAnalysisResult,
)
from repository_intelligence.explainer.models import (
    ModuleEvidence,
    ModuleFunction,
)

_MAX_MODULES = 12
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
    reachable_files: set[str] | None = None,
    placeholder_files: Collection[str] = (),
    reachable_functions: Collection[tuple[str, str]] | None = None,
) -> tuple[ModuleEvidence, ...]:
    """Collect per-module facts for AI-generated responsibility explanations.

    Modules are grouped with the same ``key_fn`` used by the architecture
    views. Function importance is ranked by call-graph in-degree when a
    call graph is available, so central functions surface first.

    ``reachable_files`` (from call-graph reachability),
    ``reachable_functions`` (per-function call-graph reachability), and
    ``placeholder_files`` (files containing strong stub signals) let each
    module carry an honest ``status``/``flags`` verdict so explanations
    never present dormant, dev-only, or stubbed code as active features.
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
    reachable_fn_keys = (
        set(reachable_functions) if reachable_functions is not None else None
    )

    def _fn_reach(file_path: str, qname: str) -> bool | None:
        if reachable_fn_keys is None:
            return None
        return (file_path, qname) in reachable_fn_keys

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
                    qname = f"{cls.name}.{method.name}"
                    functions.append(
                        (
                            -in_degree.get(
                                f"{method.file_path}::{qname}", 0
                            ),
                            ModuleFunction(
                                name=qname,
                                file_path=method.file_path,
                                line_number=method.start_line,
                                signature=method.signature,
                                reachable=_fn_reach(method.file_path, qname),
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
                            reachable=_fn_reach(fn.file_path, fn.name),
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
        entry_kinds: list[str] = []
        if report is not None:
            for ep in report.entries:
                if ep.file_path in module_files:
                    entry_points.append(
                        f"{ep.file_path}:{ep.line_number} [{ep.kind}] {ep.name}"
                    )
                    if ep.kind not in entry_kinds:
                        entry_kinds.append(ep.kind)
        role = _module_role(entry_kinds, import_counts)
        status, flags, unreachable_files, placeholder_paths = (
            _module_status_flags(
                name,
                file_paths,
                reachable_files=reachable_files,
                placeholder_files=placeholder_files,
            )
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
                entry_kinds=tuple(entry_kinds),
                role=role,
                status=status,
                flags=flags,
                unreachable_files=unreachable_files,
                placeholder_paths=placeholder_paths,
            )
        )
    return tuple(modules)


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

_UI_ENTRY_KINDS = frozenset(
    {"route_handler", "streamlit_app", "framework_app", "wsgi_app", "asgi_app"}
)


def _module_role(entry_kinds: list[str], import_counts: Counter[str]) -> str:
    """Best-effort structural role for a module, from verified evidence."""
    if any(kind in _UI_ENTRY_KINDS for kind in entry_kinds):
        return "user_interface"
    if "langgraph_workflow" in entry_kinds or "cli_command" in entry_kinds:
        return "entry_point"
    if "script_main" in entry_kinds or "django_management" in entry_kinds:
        return "entry_point"
    import_roots = {mod.split(".", 1)[0] for mod in import_counts}
    if import_roots & _AI_IMPORT_ROOTS:
        return "ai_workflow"
    return "core_logic"


_DEV_MODULE_DIRS = frozenset(
    {"scripts", "tools", "tests", "test", "benchmarks", "benchmark"}
)

# Module-name prefixes marking dev tooling when the module itself is named
# after a script. Bare "eval" is deliberately excluded: "evaluation" and
# "evaluator" are legitimate application module names.
_DEV_MODULE_NAME_PREFIXES = (
    "test_",
    "seed_",
    "verify_",
    "benchmark",
    "bench_",
    "migrate_",
    "fixture",
    "debug_",
    "demo_",
    "eval_",
)

_MAX_MODULE_UNREACHABLE_FILES = 8
_MAX_MODULE_PLACEHOLDER_PATHS = 4


def _module_is_dev(name: str, file_paths: list[str]) -> bool:
    """True when the module is development/test tooling, not app code."""
    lowered = name.lower()
    if lowered in _DEV_MODULE_DIRS or lowered.startswith("test"):
        return True
    if lowered in {"eval", "evals", "evaluate"} or lowered.startswith(
        _DEV_MODULE_NAME_PREFIXES
    ):
        return True
    first_parts = {
        PurePosixPath(p).parts[0].lower() for p in file_paths if p
    }
    return bool(first_parts & _DEV_MODULE_DIRS)


def _module_status_flags(
    name: str,
    file_paths: list[str],
    *,
    reachable_files: set[str] | None,
    placeholder_files: Collection[str],
) -> tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Honest reachability status, caution flags, and file detail.

    ``status`` is ``active`` when at least one file is reachable from a
    real application entry point, ``unreachable`` when reachability is
    known and no file is reachable, and ``unverified`` when reachability
    cannot be determined. ``flags`` mark dev tooling, test-only code,
    partially-dead modules, and files containing strong placeholder/stub
    signals — none of which may be described as active application
    functionality. ``unreachable_files`` lists member files that are not
    call-reachable so partially-dead modules can be described precisely,
    and ``placeholder_paths`` lists member files with stub signals.
    """
    flags: list[str] = []
    if _module_is_dev(name, file_paths):
        flags.append("dev_tooling")
    if file_paths and all(is_test_path(p) for p in file_paths):
        flags.append("test_only")
    placeholder_set = set(placeholder_files)
    placeholder_paths = tuple(
        sorted(p for p in file_paths if p in placeholder_set)
    )[:_MAX_MODULE_PLACEHOLDER_PATHS]
    if placeholder_paths:
        flags.append("placeholder_or_disabled")

    if reachable_files is None:
        status = "unverified"
        unreachable_files: tuple[str, ...] = ()
    else:
        reachable = set(file_paths) & reachable_files
        unreachable = sorted(set(file_paths) - reachable_files)
        unreachable_files = tuple(unreachable[:_MAX_MODULE_UNREACHABLE_FILES])
        if reachable:
            status = "active"
            if unreachable:
                flags.append("partially_unreachable")
        else:
            status = "unreachable"
    return status, tuple(flags), unreachable_files, placeholder_paths
