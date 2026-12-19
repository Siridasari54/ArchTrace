"""AST-based function call extraction and NetworkX call graph construction."""

from __future__ import annotations

import ast
from collections import defaultdict

import networkx as nx

from repository_intelligence.analysis.dependency_graph import resolve_internal_import
from repository_intelligence.core.models import (
    ExecutionFlowResult,
    FunctionCallRelation,
    FunctionCallSite,
    FunctionInfo,
    RepositoryAnalysisResult,
)


class _CallSiteVisitor(ast.NodeVisitor):
    """AST visitor extracting function and method calls with enclosing scope."""

    def __init__(self, *, file_path: str) -> None:
        self._file_path = file_path
        self._class_stack: list[str] = []
        self._scope_stack: list[tuple[str, str]] = []
        self.calls: list[tuple[str, str, str | None, str, str, int]] = []
        # tuple: (caller_id, caller_name, current_class, callee_expr, base_name, line)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        self.generic_visit(node)
        self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if self._class_stack:
            qname = f"{self._class_stack[-1]}.{node.name}"
        else:
            qname = node.name
        caller_id = f"{self._file_path}::{qname}"
        self._scope_stack.append((caller_id, qname))
        for stmt in node.body:
            self.visit(stmt)
        self._scope_stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        caller_id = (
            self._scope_stack[-1][0]
            if self._scope_stack
            else f"{self._file_path}::<module>"
        )
        caller_name = (
            self._scope_stack[-1][1] if self._scope_stack else "<module>"
        )
        current_class = self._class_stack[-1] if self._class_stack else None

        callee_expr, base_name = self._extract_callee(node.func)
        if callee_expr:
            self.calls.append(
                (
                    caller_id,
                    caller_name,
                    current_class,
                    callee_expr,
                    base_name,
                    int(getattr(node, "lineno", 1)),
                )
            )
        self.generic_visit(node)

    @staticmethod
    def _extract_callee(func_node: ast.AST) -> tuple[str, str]:
        if isinstance(func_node, ast.Name):
            return func_node.id, func_node.id
        if isinstance(func_node, ast.Attribute):
            try:
                expr = ast.unparse(func_node)
            except Exception:  # pragma: no cover - defensive fallback
                expr = func_node.attr
            return expr, func_node.attr
        return "", ""


class CallGraphBuilder:
    """Build and query a directed NetworkX function call graph."""

    def build_graph(
        self,
        analysis: RepositoryAnalysisResult,
        sources_by_file: dict[str, str],
    ) -> tuple[nx.DiGraph, list[FunctionCallSite]]:
        """Extract calls from Python sources and construct a NetworkX DiGraph."""
        graph = nx.DiGraph()
        known_files = {item.file_path for item in analysis.files}

        by_file_and_qname: dict[tuple[str, str], str] = {}
        by_short_name: dict[str, list[str]] = defaultdict(list)

        for parsed_file in analysis.files:
            for fn in parsed_file.functions:
                self._register_function_node(
                    graph, fn, by_file_and_qname, by_short_name
                )
            for cls in parsed_file.classes:
                for method in cls.methods:
                    self._register_function_node(
                        graph, method, by_file_and_qname, by_short_name
                    )

        # Build per-file import symbol mapping for best-effort cross-file resolution
        import_aliases: dict[str, dict[str, tuple[str, str | None]]] = {}
        for parsed_file in analysis.files:
            file_map: dict[str, tuple[str, str | None]] = {}
            for imp in parsed_file.imports:
                target_file = resolve_internal_import(
                    imp,
                    importing_file=parsed_file.file_path,
                    known_files=known_files,
                )
                if target_file is None:
                    continue
                if imp.is_from_import and imp.name and imp.name != "*":
                    local_name = imp.alias or imp.name
                    file_map[local_name] = (target_file, imp.name)
                else:
                    local_name = imp.alias or imp.module.split(".")[-1]
                    file_map[local_name] = (target_file, None)
            import_aliases[parsed_file.file_path] = file_map

        call_sites: list[FunctionCallSite] = []
        for parsed_file in analysis.files:
            file_path = parsed_file.file_path
            source = sources_by_file.get(file_path, "")
            if not source.strip():
                continue

            try:
                tree = ast.parse(source, filename=file_path)
            except (SyntaxError, ValueError):
                continue

            visitor = _CallSiteVisitor(file_path=file_path)
            visitor.visit(tree)

            for (
                caller_id,
                caller_name,
                current_class,
                callee_expr,
                base_name,
                line_number,
            ) in visitor.calls:
                callee_id = self._resolve_callee_id(
                    caller_file=file_path,
                    current_class=current_class,
                    callee_expr=callee_expr,
                    base_name=base_name,
                    import_map=import_aliases.get(file_path, {}),
                    by_file_and_qname=by_file_and_qname,
                    by_short_name=by_short_name,
                )
                callee_file = (
                    str(graph.nodes[callee_id]["file_path"])
                    if callee_id and callee_id in graph
                    else None
                )
                call_sites.append(
                    FunctionCallSite(
                        caller_id=caller_id,
                        caller_name=caller_name,
                        caller_file=file_path,
                        callee_expression=callee_expr,
                        callee_name=base_name,
                        line_number=line_number,
                        callee_id=callee_id,
                        callee_file=callee_file,
                    )
                )

                if callee_id is None:
                    continue

                if caller_id not in graph:
                    graph.add_node(
                        caller_id,
                        name="<module>",
                        qualified_name="<module>",
                        file_path=file_path,
                        start_line=1,
                        end_line=1,
                        class_name=None,
                        kind="module",
                        parameters=(),
                    )

                if graph.has_edge(caller_id, callee_id):
                    lines: list[int] = graph[caller_id][callee_id]["call_lines"]
                    if line_number not in lines:
                        lines.append(line_number)
                else:
                    graph.add_edge(
                        caller_id,
                        callee_id,
                        call_lines=[line_number],
                        callee_expression=callee_expr,
                    )

        call_sites.sort(key=lambda item: (item.caller_file, item.line_number, item.callee_expression))
        return graph, call_sites

    @staticmethod
    def _register_function_node(
        graph: nx.DiGraph,
        fn: FunctionInfo,
        by_file_and_qname: dict[tuple[str, str], str],
        by_short_name: dict[str, list[str]],
    ) -> None:
        qname = f"{fn.class_name}.{fn.name}" if fn.class_name else fn.name
        node_id = f"{fn.file_path}::{qname}"
        graph.add_node(
            node_id,
            name=fn.name,
            qualified_name=qname,
            file_path=fn.file_path,
            start_line=fn.start_line,
            end_line=fn.end_line,
            class_name=fn.class_name,
            kind="method" if fn.class_name else "function",
            parameters=fn.parameters,
        )
        by_file_and_qname[(fn.file_path, qname)] = node_id
        by_short_name[fn.name].append(node_id)

    @staticmethod
    def _resolve_callee_id(
        *,
        caller_file: str,
        current_class: str | None,
        callee_expr: str,
        base_name: str,
        import_map: dict[str, tuple[str, str | None]],
        by_file_and_qname: dict[tuple[str, str], str],
        by_short_name: dict[str, list[str]],
    ) -> str | None:
        """Best-effort resolution of a call expression to an internal function node ID."""
        if "." not in callee_expr:
            # 1. Imported symbol in current file
            if base_name in import_map:
                target_file, imported_sym = import_map[base_name]
                if imported_sym and (target_file, imported_sym) in by_file_and_qname:
                    return by_file_and_qname[(target_file, imported_sym)]
                init_qname = f"{imported_sym}.__init__" if imported_sym else None
                if init_qname and (target_file, init_qname) in by_file_and_qname:
                    return by_file_and_qname[(target_file, init_qname)]

            # 2. Function or class constructor defined in the same file
            if (caller_file, base_name) in by_file_and_qname:
                return by_file_and_qname[(caller_file, base_name)]
            if (caller_file, f"{base_name}.__init__") in by_file_and_qname:
                return by_file_and_qname[(caller_file, f"{base_name}.__init__")]

            # 3. Unambiguous repository-wide function name
            matches = by_short_name.get(base_name, [])
            if len(matches) == 1:
                return matches[0]
            return None

        # Attribute call such as self.helper() or auth.authenticate()
        parts = callee_expr.split(".")
        receiver = parts[0]
        attr_name = parts[-1]

        if receiver in ("self", "cls") and current_class:
            same_cls = (caller_file, f"{current_class}.{attr_name}")
            if same_cls in by_file_and_qname:
                return by_file_and_qname[same_cls]

        if receiver in import_map:
            target_file, imported_sym = import_map[receiver]
            if imported_sym is None and (target_file, attr_name) in by_file_and_qname:
                return by_file_and_qname[(target_file, attr_name)]
            if imported_sym:
                cls_method = (target_file, f"{imported_sym}.{attr_name}")
                if cls_method in by_file_and_qname:
                    return by_file_and_qname[cls_method]

        # Best-effort unique method/function match across repo
        matches = by_short_name.get(attr_name, [])
        if len(matches) == 1:
            return matches[0]
        return None

    @staticmethod
    def resolve_function_ids(graph: nx.DiGraph, identifier: str) -> list[str]:
        """Resolve a node ID, qualified name, or function name to graph node IDs."""
        target = identifier.strip()
        if not target:
            return []
        if target in graph:
            return [target]

        exact: list[str] = []
        partial: list[str] = []
        target_lower = target.lower()
        for node_id, data in graph.nodes(data=True):
            qname = str(data.get("qualified_name", ""))
            name = str(data.get("name", ""))
            if target in (qname, name):
                exact.append(node_id)
            elif target_lower in (qname.lower(), name.lower()):
                partial.append(node_id)

        return sorted(exact) if exact else sorted(partial)

    def get_callers(
        self, graph: nx.DiGraph, function_identifier: str
    ) -> list[FunctionCallRelation]:
        """Return functions that directly call the selected function."""
        target_ids = self.resolve_function_ids(graph, function_identifier)
        relations: list[FunctionCallRelation] = []
        seen: set[tuple[str, int]] = set()

        for target_id in target_ids:
            for caller_id in graph.predecessors(target_id):
                node_data = graph.nodes[caller_id]
                call_lines = graph[caller_id][target_id].get("call_lines", [1])
                for line in call_lines:
                    key = (caller_id, int(line))
                    if key in seen:
                        continue
                    seen.add(key)
                    relations.append(
                        FunctionCallRelation(
                            function_id=caller_id,
                            name=str(node_data.get("qualified_name", caller_id)),
                            file_path=str(node_data.get("file_path", "")),
                            start_line=int(node_data.get("start_line", 1)),
                            call_line=int(line),
                            class_name=node_data.get("class_name"),
                        )
                    )

        relations.sort(key=lambda item: (item.file_path, item.call_line, item.name))
        return relations

    def get_callees(
        self, graph: nx.DiGraph, function_identifier: str
    ) -> list[FunctionCallRelation]:
        """Return internal functions directly called by the selected function."""
        target_ids = self.resolve_function_ids(graph, function_identifier)
        relations: list[FunctionCallRelation] = []
        seen: set[tuple[str, int]] = set()

        for source_id in target_ids:
            for callee_id in graph.successors(source_id):
                node_data = graph.nodes[callee_id]
                call_lines = graph[source_id][callee_id].get("call_lines", [1])
                for line in call_lines:
                    key = (callee_id, int(line))
                    if key in seen:
                        continue
                    seen.add(key)
                    relations.append(
                        FunctionCallRelation(
                            function_id=callee_id,
                            name=str(node_data.get("qualified_name", callee_id)),
                            file_path=str(node_data.get("file_path", "")),
                            start_line=int(node_data.get("start_line", 1)),
                            call_line=int(line),
                            class_name=node_data.get("class_name"),
                        )
                    )

        relations.sort(key=lambda item: (item.file_path, item.call_line, item.name))
        return relations

    def trace_execution_flow(
        self,
        graph: nx.DiGraph,
        function_identifier: str,
        *,
        direction: str = "both",
        max_depth: int = 3,
        max_paths: int = 50,
    ) -> ExecutionFlowResult:
        """Trace multi-level callers and callees safely without infinite loops on cycles."""
        resolved = self.resolve_function_ids(graph, function_identifier)
        if not resolved:
            return ExecutionFlowResult(
                start_function_id=function_identifier,
                direction=direction,
                max_depth=max_depth,
            )

        start_id = resolved[0]
        related_nodes: set[str] = {start_id}
        has_cycles = False

        caller_paths: list[tuple[str, ...]] = []
        callee_paths: list[tuple[str, ...]] = []

        if direction in ("both", "callers"):
            caller_paths, caller_nodes, caller_cycles = self._traverse_paths(
                graph,
                start_id=start_id,
                neighbor_fn=lambda n: sorted(graph.predecessors(n)),
                max_depth=max_depth,
                reverse_order=True,
                max_paths=max_paths,
            )
            related_nodes.update(caller_nodes)
            has_cycles = has_cycles or caller_cycles

        if direction in ("both", "callees"):
            callee_paths, callee_nodes, callee_cycles = self._traverse_paths(
                graph,
                start_id=start_id,
                neighbor_fn=lambda n: sorted(graph.successors(n)),
                max_depth=max_depth,
                reverse_order=False,
                max_paths=max_paths,
            )
            related_nodes.update(callee_nodes)
            has_cycles = has_cycles or callee_cycles

        return ExecutionFlowResult(
            start_function_id=start_id,
            direction=direction,
            max_depth=max_depth,
            caller_paths=tuple(caller_paths),
            callee_paths=tuple(callee_paths),
            related_node_ids=tuple(sorted(related_nodes)),
            has_cycles=has_cycles,
        )

    @staticmethod
    def _traverse_paths(
        graph: nx.DiGraph,
        *,
        start_id: str,
        neighbor_fn,
        max_depth: int,
        reverse_order: bool,
        max_paths: int = 50,
    ) -> tuple[list[tuple[str, ...]], set[str], bool]:
        """DFS path collector with cycle detection, depth cap, and path limit."""
        paths: list[tuple[str, ...]] = []
        visited_nodes: set[str] = {start_id}
        has_cycles = False

        def _dfs(current: str, path: list[str], depth: int) -> None:
            nonlocal has_cycles
            if len(paths) >= max_paths:
                return
            neighbors = neighbor_fn(current)
            if depth >= max_depth or not neighbors:
                if len(path) > 1:
                    ordered = tuple(reversed(path)) if reverse_order else tuple(path)
                    paths.append(ordered)
                return

            for nxt in neighbors:
                if len(paths) >= max_paths:
                    break
                visited_nodes.add(nxt)
                if nxt in path:
                    has_cycles = True
                    cycle_path = [*path, f"{nxt} (cycle)"]
                    ordered = (
                        tuple(reversed(cycle_path))
                        if reverse_order
                        else tuple(cycle_path)
                    )
                    paths.append(ordered)
                    continue
                _dfs(nxt, [*path, nxt], depth + 1)

        _dfs(start_id, [start_id], 0)
        return paths, visited_nodes, has_cycles
