"""Reusable repository investigation tools wrapping Phase 1-3 services."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import networkx as nx
from langchain_core.tools import BaseTool, tool

from repository_intelligence.agent.doc_tool import build_documentation_tools
from repository_intelligence.analysis.entry_points import detect_entry_points
from repository_intelligence.core.exceptions import RepositoryIntelligenceError
from repository_intelligence.core.models import (
    CollectedFile,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
    RepositoryRef,
    RepositoryTree,
)
from repository_intelligence.ingestion.file_reader import SafeFileReader
from repository_intelligence.services.code_intelligence_service import (
    CodeIntelligenceService,
)
from repository_intelligence.services.dependency_service import DependencyService


@dataclass(frozen=True, slots=True)
class RepositoryToolContext:
    """Active repository state shared across agent investigation tools."""

    repo_path: Path
    repository_slug: str
    analysis: RepositoryAnalysisResult
    file_graph: nx.DiGraph
    call_graph: nx.DiGraph
    code_service: CodeIntelligenceService
    dependency_service: DependencyService
    file_reader: SafeFileReader
    call_sites: tuple = ()


def build_repository_tools(context: RepositoryToolContext) -> list[BaseTool]:
    """Create LangChain tools bound to the currently connected repository."""

    @tool
    def search_symbol(query: str, symbol_type: str = "") -> str:
        """Search functions, classes, or methods by name in the connected repository.

        Args:
            query: Substring of the symbol name to search for.
            symbol_type: Optional filter: 'function', 'class', 'method', or '' for all.
        """
        try:
            normalized_type = symbol_type.strip().lower() or None
            if normalized_type not in (None, "function", "class", "method"):
                normalized_type = None
            matches = context.code_service.search_symbols(
                context.repository_slug,
                query,
                symbol_type=normalized_type,
            )
            payload = [
                {
                    "type": m.symbol_type,
                    "name": m.name,
                    "class_name": m.class_name,
                    "signature": m.signature,
                    "file_path": m.file_path,
                    "start_line": m.start_line,
                    "end_line": m.end_line,
                }
                for m in matches[:25]
            ]
            return json.dumps({"count": len(matches), "matches": payload}, indent=2)
        except Exception as exc:
            return json.dumps({"error": f"search_symbol failed: {exc}"})

    @tool
    def find_references(symbol_name: str) -> str:
        """Find best-effort static AST references to a function or class name.

        Args:
            symbol_name: Exact symbol name to locate references for.
        """
        try:
            refs = context.code_service.find_references(
                context.repo_path,
                symbol_name,
                file_paths=[f.file_path for f in context.analysis.files],
            )
            payload = [
                {
                    "file_path": r.file_path,
                    "line_number": r.line_number,
                    "kind": r.reference_kind,
                    "context": r.context,
                }
                for r in refs[:30]
            ]
            return json.dumps(
                {
                    "note": "Best-effort static AST analysis",
                    "count": len(refs),
                    "references": payload,
                },
                indent=2,
            )
        except Exception as exc:
            return json.dumps({"error": f"find_references failed: {exc}"})

    @tool
    def get_file_content(
        relative_path: str,
        start_line: int = 1,
        end_line: int = 120,
    ) -> str:
        """Read lines from a Python file inside the repository safely.

        Args:
            relative_path: Repository-relative file path (e.g. 'services/auth.py').
            start_line: 1-based start line number.
            end_line: 1-based inclusive end line number.
        """
        try:
            file_data = context.file_reader.read_file(
                context.repo_path, relative_path
            )
            lines = file_data.content.splitlines()
            start_idx = max(0, start_line - 1)
            end_idx = min(len(lines), max(start_line, end_line))
            numbered = [
                f"{idx}: {lines[idx - 1]}"
                for idx in range(start_idx + 1, end_idx + 1)
            ]
            return json.dumps(
                {
                    "file_path": file_data.relative_path,
                    "total_lines": file_data.line_count,
                    "start_line": start_idx + 1,
                    "end_line": end_idx,
                    "content": "\n".join(numbered),
                },
                indent=2,
            )
        except RepositoryIntelligenceError as exc:
            return json.dumps({"error": str(exc)})
        except Exception as exc:
            return json.dumps({"error": f"get_file_content failed: {exc}"})

    @tool
    def get_function_details(function_name: str) -> str:
        """Inspect parameters, return annotations, return expressions, and lines for a function.

        Args:
            function_name: Function or 'ClassName.method' name to inspect.
        """
        target = function_name.strip().lower()
        if not target:
            return json.dumps({"matches": []})

        results: list[dict[str, object]] = []
        for parsed in context.analysis.files:
            all_funcs = list(parsed.functions) + [
                method for cls in parsed.classes for method in cls.methods
            ]
            for fn in all_funcs:
                qname = f"{fn.class_name}.{fn.name}" if fn.class_name else fn.name
                if target in (fn.name.lower(), qname.lower()):
                    results.append(
                        {
                            "name": fn.name,
                            "qualified_name": qname,
                            "file_path": fn.file_path,
                            "start_line": fn.start_line,
                            "end_line": fn.end_line,
                            "parameters": list(fn.parameters),
                            "return_annotation": fn.return_annotation,
                            "return_expressions": list(fn.return_expressions),
                            "is_async": fn.is_async,
                            "signature": fn.signature,
                        }
                    )
        return json.dumps({"count": len(results), "functions": results[:20]}, indent=2)

    @tool
    def get_callers(function_name: str) -> str:
        """Identify functions that call the specified function (best-effort static analysis).

        Args:
            function_name: Function name or node ID (e.g. 'login' or 'services/auth.py::login').
        """
        callers = context.dependency_service.get_callers(
            context.call_graph, function_name
        )
        return json.dumps(
            {
                "count": len(callers),
                "callers": [
                    {
                        "function_id": c.function_id,
                        "name": c.name,
                        "file_path": c.file_path,
                        "start_line": c.start_line,
                        "call_line": c.call_line,
                    }
                    for c in callers[:25]
                ],
            },
            indent=2,
        )

    @tool
    def get_callees(function_name: str) -> str:
        """Identify internal functions called by the specified function.

        Args:
            function_name: Function name or node ID.
        """
        callees = context.dependency_service.get_callees(
            context.call_graph, function_name
        )
        return json.dumps(
            {
                "count": len(callees),
                "callees": [
                    {
                        "function_id": c.function_id,
                        "name": c.name,
                        "file_path": c.file_path,
                        "start_line": c.start_line,
                        "call_line": c.call_line,
                    }
                    for c in callees[:25]
                ],
            },
            indent=2,
        )

    @tool
    def get_dependencies(file_path: str) -> str:
        """Get internal files imported by a file and internal files that import it.

        Args:
            file_path: Repository-relative Python file path.
        """
        deps = context.dependency_service.get_file_dependencies(
            context.file_graph, file_path.strip()
        )
        return json.dumps(
            {
                "file_path": deps.file_path,
                "imports": list(deps.imports),
                "imported_by": list(deps.imported_by),
            },
            indent=2,
        )

    @tool
    def trace_execution_flow(
        function_name: str,
        direction: str = "both",
        max_depth: int = 3,
    ) -> str:
        """Trace multi-level caller and callee execution paths around a function.

        Args:
            function_name: Function name or node ID to trace from.
            direction: 'both', 'callers', or 'callees'.
            max_depth: Maximum traversal depth (1 to 5).
        """
        bounded_depth = max(1, min(5, int(max_depth)))
        clean_dir = direction if direction in ("both", "callers", "callees") else "both"
        flow = context.dependency_service.trace_execution_flow(
            context.call_graph,
            function_name,
            direction=clean_dir,
            max_depth=bounded_depth,
        )
        return json.dumps(
            {
                "start_function_id": flow.start_function_id,
                "has_cycles": flow.has_cycles,
                "caller_paths": [" -> ".join(path) for path in flow.caller_paths],
                "callee_paths": [" -> ".join(path) for path in flow.callee_paths],
            },
            indent=2,
        )

    @tool
    def get_repo_overview() -> str:
        """Summarize repository layout, top-level modules, key files, entry points, and coverage."""
        try:
            dir_counts: Counter[str] = Counter()
            for parsed in context.analysis.files:
                parts = PurePosixPath(parsed.file_path).parts
                dir_counts[parts[0] if len(parts) > 1 else "(root)"] += 1
            central = sorted(
                (
                    (context.file_graph.in_degree(n), str(n))
                    for n in context.file_graph.nodes()
                ),
                key=lambda item: (-item[0], item[1]),
            )[:8]
            mini_ing = _minimal_ingestion(context)
            entries = detect_entry_points(mini_ing, settings=context.code_service.settings)
            return json.dumps(
                {
                    "repository": context.repository_slug,
                    "stats": {
                        "python_files": context.analysis.stats.total_files,
                        "functions": context.analysis.stats.total_functions,
                        "classes": context.analysis.stats.total_classes,
                        "imports": context.analysis.stats.total_imports,
                    },
                    "top_level_directories": dict(dir_counts.most_common(12)),
                    "most_imported_files": [
                        {"file_path": p, "imported_by_count": deg}
                        for deg, p in central
                    ],
                    "entry_points": [
                        {
                            "kind": e.kind,
                            "name": e.name,
                            "file_path": e.file_path,
                            "line_number": e.line_number,
                            "confidence": e.confidence,
                            "detail": e.detail,
                        }
                        for e in entries.entries[:15]
                    ],
                },
                indent=2,
            )
        except Exception as exc:
            return json.dumps({"error": f"get_repo_overview failed: {exc}"})

    @tool
    def list_entry_points() -> str:
        """List detected routes, LangGraph workflows, CLI commands, and startup entry points."""
        try:
            mini_ing = _minimal_ingestion(context)
            report = detect_entry_points(mini_ing, settings=context.code_service.settings)
            return json.dumps(
                {
                    "count": len(report.entries),
                    "entry_points": [
                        {
                            "kind": e.kind,
                            "name": e.name,
                            "file_path": e.file_path,
                            "line_number": e.line_number,
                            "confidence": e.confidence,
                            "detail": e.detail,
                            "target_functions": list(e.target_functions),
                            "flow_edges": list(e.flow_edges),
                        }
                        for e in report.entries[:25]
                    ],
                },
                indent=2,
            )
        except Exception as exc:
            return json.dumps({"error": f"list_entry_points failed: {exc}"})

    @tool
    def search_code(query: str, max_results: int = 20) -> str:
        """Case-insensitive substring search across Python files in the connected repository.

        Args:
            query: Literal text or identifier to locate (routes, error strings, configs, etc.).
            max_results: Maximum matching lines to return (1 to 40).
        """
        needle = query.strip()
        if not needle:
            return json.dumps({"count": 0, "matches": []})
        cap = max(1, min(40, int(max_results)))
        needle_lower = needle.lower()
        hits: list[dict[str, object]] = []
        total = 0
        for parsed in context.analysis.files:
            try:
                data = context.file_reader.read_file(context.repo_path, parsed.file_path)
            except RepositoryIntelligenceError:
                continue
            for line_no, line in enumerate(data.content.splitlines(), start=1):
                if needle_lower in line.lower():
                    total += 1
                    if len(hits) < cap:
                        hits.append(
                            {
                                "file_path": data.relative_path,
                                "line_number": line_no,
                                "text": line.strip()[:180],
                            }
                        )
        return json.dumps(
            {"count": total, "truncated": total > len(hits), "matches": hits},
            indent=2,
        )

    tools = [
        get_repo_overview,
        list_entry_points,
        search_code,
        search_symbol,
        find_references,
        get_file_content,
        get_function_details,
        get_callers,
        get_callees,
        get_dependencies,
        trace_execution_flow,
    ]
    tools.extend(build_documentation_tools(context))
    return tools


def _minimal_ingestion(context: RepositoryToolContext) -> RepositoryIngestionResult:
    """Construct a lightweight RepositoryIngestionResult from an active tool context."""
    from repository_intelligence.ingestion.repository_tree import RepositoryTreeGenerator

    paths = [f.file_path for f in context.analysis.files]
    files = tuple(CollectedFile(relative_path=p, size_bytes=0) for p in paths)
    owner, _, name = context.repository_slug.partition("__")
    tree: RepositoryTree = RepositoryTreeGenerator().build_from_paths(
        name or context.repository_slug, paths
    )
    return RepositoryIngestionResult(
        repository=RepositoryRef(
            raw_url=f"local://{context.repository_slug}",
            normalized_url=f"local://{context.repository_slug}",
            owner=owner or "repo",
            name=name or context.repository_slug,
        ),
        local_path=context.repo_path,
        files=files,
        tree=tree,
    )
