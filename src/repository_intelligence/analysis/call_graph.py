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
        self.calls: list[
            tuple[
                str,
                str,
                str | None,
                str,
                str,
                int,
                tuple[str, ...],
                tuple[tuple[str, str], ...],
            ]
        ] = []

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
                    tuple(ast.unparse(arg) for arg in node.args),
                    tuple(
                        (keyword.arg, ast.unparse(keyword.value))
                        for keyword in node.keywords
                        if keyword.arg is not None
                    ),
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


def _scope_id_for_line(tree: ast.Module, line: int, file_path: str) -> str:
    """Return the call-graph scope containing a source line."""
    result = f"{file_path}::<module>"

    def _search(
        statements: list[ast.stmt], class_name: str | None = None
    ) -> str | None:
        for stmt in statements:
            if isinstance(stmt, ast.ClassDef):
                if stmt.lineno <= line <= stmt.end_lineno:
                    nested = _search(stmt.body, stmt.name)
                    if nested:
                        return nested
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if stmt.lineno <= line <= stmt.end_lineno:
                    name = f"{class_name}.{stmt.name}" if class_name else stmt.name
                    return f"{file_path}::{name}"
            else:
                for attr in ("body", "orelse", "finalbody"):
                    child = getattr(stmt, attr, None)
                    if isinstance(child, list):
                        nested = _search(child, class_name)
                        if nested:
                            return nested
                for handler in getattr(stmt, "handlers", ()):
                    if isinstance(handler, ast.ExceptHandler):
                        nested = _search(handler.body, class_name)
                        if nested:
                            return nested
        return None

    return _search(list(tree.body)) or result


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

        trees_by_file: dict[str, ast.Module] = {}
        for file_path, source in sources_by_file.items():
            try:
                trees_by_file[file_path] = ast.parse(source, filename=file_path)
            except (SyntaxError, ValueError):
                continue

        instances_by_scope: dict[str, dict[str, tuple[str, str]]] = {}
        for file_path, tree in trees_by_file.items():
            instances_by_scope.update(
                self._instance_bindings(
                    tree, file_path, import_aliases.get(file_path, {})
                )
            )
        service_types = self._registered_service_types(
            trees_by_file, import_aliases, instances_by_scope
        )
        if service_types:
            instances_by_scope = {}
            for file_path, tree in trees_by_file.items():
                instances_by_scope.update(
                    self._instance_bindings(
                        tree,
                        file_path,
                        import_aliases.get(file_path, {}),
                        service_types,
                    )
                )
        class_fields = self._class_field_types(
            trees_by_file, import_aliases, service_types
        )

        call_records: list[
            tuple[
                str,
                str,
                str,
                str,
                str,
                str | None,
                int,
                tuple[str, ...],
                tuple[tuple[str, str], ...],
            ]
        ] = []
        parameter_names: dict[str, tuple[str, ...]] = {}
        for file_path, tree in trees_by_file.items():
            for node in ast.walk(tree):
                if not isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    continue
                scope_id = _scope_id_for_line(tree, node.lineno, file_path)
                names = tuple(
                    arg.arg
                    for arg in (
                        *node.args.posonlyargs,
                        *node.args.args,
                        *node.args.kwonlyargs,
                    )
                    if arg.arg not in {"self", "cls"}
                )
                parameter_names[scope_id] = names

        for parsed_file in analysis.files:
            file_path = parsed_file.file_path
            tree = trees_by_file.get(file_path)
            if tree is None:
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
                positional_args,
                keyword_args,
            ) in visitor.calls:
                call_records.append(
                    (
                        caller_id,
                        caller_name,
                        file_path,
                        current_class or "",
                        callee_expr,
                        base_name,
                        line_number,
                        positional_args,
                        keyword_args,
                    )
                )

        def _expression_type(
            expression: str,
            caller_file: str,
            caller_id: str,
            current_class: str | None,
        ) -> tuple[str, str] | None:
            try:
                expr = ast.parse(expression, mode="eval").body
            except (SyntaxError, ValueError):
                return None
            scope_types = instances_by_scope.get(caller_id, {})
            if isinstance(expr, ast.Name):
                return scope_types.get(expr.id)
            if isinstance(expr, ast.Attribute):
                attributes: list[str] = []
                current: ast.expr = expr
                while isinstance(current, ast.Attribute):
                    attributes.append(current.attr)
                    current = current.value
                if not isinstance(current, ast.Name):
                    return None
                ref = scope_types.get(current.id)
                if (
                    ref is None
                    and current.id in {"self", "cls"}
                    and current_class
                ):
                    ref = (caller_file, current_class)
                for attribute in reversed(attributes):
                    if ref is None:
                        return None
                    ref = class_fields.get((*ref, attribute))
                return ref
            if isinstance(expr, ast.Call):
                ref = self._class_ref(
                    expr.func,
                    caller_file=caller_file,
                    import_map=import_aliases.get(caller_file, {}),
                )
                if (
                    isinstance(expr.func, ast.Attribute)
                    and expr.func.attr == "get_service"
                    and expr.args
                ):
                    service_ref = self._annotation_class_ref(
                        expr.args[0],
                        caller_file=caller_file,
                        import_map=import_aliases.get(caller_file, {}),
                    )
                    if service_ref is not None:
                        ref = service_types.get(service_ref, service_ref)
                return service_types.get(ref, ref) if ref is not None else None
            return None

        # Carry concrete types across arguments for unannotated parameters.
        # This resolves calls such as verifier.verify(..., generator), where
        # the generator is injected into the caller and passed positionally.
        for _ in range(len(call_records) + 1):
            changed = False
            for (
                caller_id,
                _caller_name,
                caller_file,
                current_class,
                callee_expr,
                base_name,
                _line_number,
                positional_args,
                keyword_args,
            ) in call_records:
                callee_id = self._resolve_callee_id(
                    caller_file=caller_file,
                    current_class=current_class or None,
                    callee_expr=callee_expr,
                    base_name=base_name,
                    import_map=import_aliases.get(caller_file, {}),
                    by_file_and_qname=by_file_and_qname,
                    by_short_name=by_short_name,
                    instances=instances_by_scope.get(caller_id, {}),
                    class_fields=class_fields,
                )
                if callee_id is None:
                    continue
                parameters = parameter_names.get(callee_id, ())
                actuals = {
                    parameters[index]: expression
                    for index, expression in enumerate(positional_args)
                    if index < len(parameters)
                }
                actuals.update(dict(keyword_args))
                callee_scope = instances_by_scope.setdefault(callee_id, {})
                for parameter, expression in actuals.items():
                    if parameter in callee_scope:
                        continue
                    ref = _expression_type(
                        expression,
                        caller_file,
                        caller_id,
                        current_class or None,
                    )
                    if ref is not None:
                        callee_scope[parameter] = ref
                        changed = True
            if not changed:
                break

        call_sites: list[FunctionCallSite] = []
        for (
            caller_id,
            caller_name,
            file_path,
            current_class,
            callee_expr,
            base_name,
            line_number,
            _positional_args,
            _keyword_args,
        ) in call_records:
            callee_id = self._resolve_callee_id(
                caller_file=file_path,
                current_class=current_class or None,
                callee_expr=callee_expr,
                base_name=base_name,
                import_map=import_aliases.get(file_path, {}),
                by_file_and_qname=by_file_and_qname,
                by_short_name=by_short_name,
                instances=instances_by_scope.get(caller_id, {}),
                class_fields=class_fields,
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

        call_sites.sort(
            key=lambda item: (
                item.caller_file,
                item.line_number,
                item.callee_expression,
            )
        )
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
    def _class_ref(
        func: ast.expr,
        *,
        caller_file: str,
        import_map: dict[str, tuple[str, str | None]],
    ) -> tuple[str, str] | None:
        """Best-effort ``(file, class_qname)`` a call constructs.

        ``OpinionGuard()`` -> ``("core/tools/opinion_guard.py",
        "OpinionGuard")``; ``module.MyClass()`` resolves through the
        import map.  Returns ``None`` for non-name callees.
        """
        if isinstance(func, ast.Name):
            name = func.id
            if name in import_map:
                target_file, imported_sym = import_map[name]
                return target_file, imported_sym or name
            # Same-file class candidate — validated later against the
            # registered function nodes, so false guesses are harmless.
            return caller_file, name
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            root = func.value.id
            if root in import_map:
                target_file, imported_sym = import_map[root]
                if imported_sym is None:
                    return target_file, func.attr
                return target_file, f"{imported_sym}.{func.attr}"
        return None

    @classmethod
    def _instance_bindings(
        cls,
        tree: ast.Module,
        file_path: str,
        import_map: dict[str, tuple[str, str | None]],
        service_types: dict[
            tuple[str, str], tuple[str, str]
        ] | None = None,
    ) -> dict[str, dict[str, tuple[str, str]]]:
        """Map ``var = ClassName(...)`` locals to their class per scope.

        Returns ``{caller_id: {var_name: (file, class_qname)}}`` so calls
        like ``guard._generate_comparison()`` resolve to the real method
        instead of relying on a repository-wide name guess.  Only plain
        ``Name = Call(...)`` assignments are tracked; attribute targets
        (``self.x = ...``) are ambiguous and skipped.
        """
        bindings: dict[str, dict[str, tuple[str, str]]] = {}

        def _scan(
            stmts: list[ast.stmt], caller_id: str, class_name: str | None
        ) -> None:
            for stmt in stmts:
                if isinstance(stmt, ast.ClassDef):
                    for sub in stmt.body:
                        if isinstance(
                            sub, (ast.FunctionDef, ast.AsyncFunctionDef)
                        ):
                            _scan(
                                sub.body,
                                f"{file_path}::{stmt.name}.{sub.name}",
                                stmt.name,
                            )
                    continue
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = (
                        f"{class_name}.{stmt.name}"
                        if class_name
                        else stmt.name
                    )
                    function_id = f"{file_path}::{qname}"
                    scope = bindings.setdefault(function_id, {})
                    for arg in (
                        *stmt.args.posonlyargs,
                        *stmt.args.args,
                        *stmt.args.kwonlyargs,
                    ):
                        ref = cls._annotation_class_ref(
                            arg.annotation,
                            caller_file=file_path,
                            import_map=import_map,
                        )
                        if ref is not None:
                            scope[arg.arg] = (service_types or {}).get(ref, ref)
                    if class_name:
                        scope["self"] = (file_path, class_name)
                    _scan(stmt.body, function_id, class_name)
                    continue
                value: ast.expr | None = None
                targets: list[ast.expr] = []
                if isinstance(stmt, ast.Assign):
                    targets = list(stmt.targets)
                    value = stmt.value
                elif isinstance(stmt, ast.AnnAssign):
                    targets = [stmt.target]
                    value = stmt.value
                if value is not None and isinstance(value, ast.Call):
                    ref = cls._class_ref(
                        value.func,
                        caller_file=file_path,
                        import_map=import_map,
                    )
                    if (
                        value.func
                        and isinstance(value.func, ast.Attribute)
                        and value.func.attr == "get_service"
                        and value.args
                    ):
                        service_ref = cls._annotation_class_ref(
                            value.args[0],
                            caller_file=file_path,
                            import_map=import_map,
                        )
                        if service_ref is not None:
                            ref = (service_types or {}).get(
                                service_ref, service_ref
                            )
                    if ref is not None:
                        scope = bindings.setdefault(caller_id, {})
                        for target in targets:
                            if isinstance(target, ast.Name):
                                scope.setdefault(target.id, ref)
                for attr in ("body", "orelse", "finalbody"):
                    child = getattr(stmt, attr, None)
                    if isinstance(child, list):
                        _scan(child, caller_id, class_name)
                for handler in getattr(stmt, "handlers", ()):
                    if isinstance(handler, ast.ExceptHandler):
                        _scan(handler.body, caller_id, class_name)

        _scan(list(tree.body), f"{file_path}::<module>", None)
        return bindings

    @classmethod
    def _annotation_class_ref(
        cls,
        annotation: ast.expr | None,
        *,
        caller_file: str,
        import_map: dict[str, tuple[str, str | None]],
    ) -> tuple[str, str] | None:
        """Resolve a class type from a name or a simple generic annotation."""
        if annotation is None:
            return None
        if isinstance(annotation, ast.Constant) and isinstance(
            annotation.value, str
        ):
            try:
                annotation = ast.parse(
                    annotation.value, mode="eval"
                ).body
            except (SyntaxError, ValueError):
                return None
        if isinstance(annotation, ast.Subscript):
            parts = [annotation.slice]
            while parts:
                item = parts.pop()
                if isinstance(item, ast.Tuple):
                    parts.extend(item.elts)
                elif isinstance(item, ast.Constant) and isinstance(
                    item.value, str
                ):
                    parts.append(
                        ast.parse(item.value, mode="eval").body
                    )
                else:
                    ref = cls._class_ref(
                        item,
                        caller_file=caller_file,
                        import_map=import_map,
                    )
                    if ref is not None:
                        return ref
            return None
        return cls._class_ref(
            annotation,
            caller_file=caller_file,
            import_map=import_map,
        )

    @classmethod
    def _registered_service_types(
        cls,
        trees_by_file: dict[str, ast.Module],
        import_aliases: dict[str, dict[str, tuple[str, str | None]]],
        instances_by_scope: dict[str, dict[str, tuple[str, str]]],
    ) -> dict[tuple[str, str], tuple[str, str]]:
        """Map registered service interfaces to concrete factory return types."""
        factory_methods: set[tuple[str, str]] = set()
        registrations: list[
            tuple[tuple[str, str], tuple[str, str]]
        ] = []
        for file_path, tree in trees_by_file.items():
            imports = import_aliases.get(file_path, {})
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not isinstance(
                    node.func, ast.Attribute
                ):
                    continue
                if node.func.attr not in {
                    "register_factory",
                    "register_singleton",
                    "register_transient",
                } or len(node.args) < 2:
                    continue
                service_ref = cls._annotation_class_ref(
                    node.args[0], caller_file=file_path, import_map=imports
                )
                value = node.args[1]
                factory_expr = value.func if isinstance(value, ast.Call) else value
                if service_ref is None or not isinstance(
                    factory_expr, ast.Attribute
                ):
                    continue
                caller_id = _scope_id_for_line(tree, node.lineno, file_path)
                receiver = factory_expr.value
                if not isinstance(receiver, ast.Name):
                    continue
                instance = instances_by_scope.get(caller_id, {}).get(
                    receiver.id
                )
                if instance is None:
                    continue
                factory_id = (instance[0], f"{instance[1]}.{factory_expr.attr}")
                factory_methods.add(factory_id)
                registrations.append((service_ref, factory_id))

        method_returns: dict[tuple[str, str], set[tuple[str, str]]] = {}
        for file_path, tree in trees_by_file.items():
            imports = import_aliases.get(file_path, {})
            for class_node in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
                for method in (
                    n for n in class_node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ):
                    method_id = (file_path, f"{class_node.name}.{method.name}")
                    if method_id not in factory_methods:
                        continue
                    returned: set[tuple[str, str]] = set()
                    for statement in ast.walk(method):
                        if not isinstance(statement, ast.Return) or not isinstance(
                            statement.value, ast.Call
                        ):
                            continue
                        ref = cls._class_ref(
                            statement.value.func,
                            caller_file=file_path,
                            import_map=imports,
                        )
                        if ref is not None:
                            returned.add(ref)
                    if len(returned) == 1:
                        method_returns[method_id] = returned

        resolved = {
            service: next(iter(method_returns[factory]))
            for service, factory in registrations
            if factory in method_returns
        }
        implementations: dict[
            tuple[str, str], set[tuple[str, str]]
        ] = defaultdict(set)
        for file_path, tree in trees_by_file.items():
            imports = import_aliases.get(file_path, {})
            for class_node in (
                node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
            ):
                implementation = (file_path, class_node.name)
                for base in class_node.bases:
                    service = cls._annotation_class_ref(
                        base, caller_file=file_path, import_map=imports
                    )
                    if service is not None:
                        implementations[service].add(implementation)
        for service, candidates in implementations.items():
            if len(candidates) == 1:
                resolved.setdefault(service, next(iter(candidates)))
        return resolved

    @classmethod
    def _class_field_types(
        cls,
        trees_by_file: dict[str, ast.Module],
        import_aliases: dict[str, dict[str, tuple[str, str | None]]],
        service_types: dict[tuple[str, str], tuple[str, str]],
    ) -> dict[tuple[str, str, str], tuple[str, str]]:
        """Infer instance field types from constructor parameters and calls."""
        fields: dict[tuple[str, str, str], tuple[str, str]] = {}
        for file_path, tree in trees_by_file.items():
            imports = import_aliases.get(file_path, {})
            for class_node in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
                init = next(
                    (
                        n for n in class_node.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and n.name == "__init__"
                    ),
                    None,
                )
                if init is None:
                    continue
                params: dict[str, tuple[str, str]] = {}
                for arg in (
                    *init.args.posonlyargs,
                    *init.args.args,
                    *init.args.kwonlyargs,
                ):
                    ref = cls._annotation_class_ref(
                        arg.annotation,
                        caller_file=file_path,
                        import_map=imports,
                    )
                    if ref is not None:
                        params[arg.arg] = service_types.get(ref, ref)
                for statement in ast.walk(init):
                    if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                        continue
                    value = statement.value
                    if value is None:
                        continue
                    targets = (
                        statement.targets
                        if isinstance(statement, ast.Assign)
                        else [statement.target]
                    )
                    for target in targets:
                        if not (
                            isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == "self"
                        ):
                            continue
                        ref = None
                        if isinstance(value, ast.Name):
                            ref = params.get(value.id)
                        if ref is None:
                            calls = [
                                n for n in ast.walk(value)
                                if isinstance(n, ast.Call)
                            ]
                            for call in calls:
                                ref = cls._class_ref(
                                    call.func,
                                    caller_file=file_path,
                                    import_map=imports,
                                )
                                if ref is not None:
                                    ref = service_types.get(ref, ref)
                                    break
                        if ref is not None:
                            fields[
                                (file_path, class_node.name, target.attr)
                            ] = ref
        return fields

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
        instances: dict[str, tuple[str, str]] | None = None,
        class_fields: dict[
            tuple[str, str, str], tuple[str, str]
        ] | None = None,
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
            if class_fields and receiver == "self":
                field_type = (caller_file, current_class)
                for field_name in parts[1:-1]:
                    field_type = class_fields.get(
                        (*field_type, field_name), ("", "")
                    )
                    if not field_type[0]:
                        break
                if field_type[0]:
                    field_method = (
                        field_type[0], f"{field_type[1]}.{attr_name}"
                    )
                    if field_method in by_file_and_qname:
                        return by_file_and_qname[field_method]

        if receiver in import_map:
            target_file, imported_sym = import_map[receiver]
            if imported_sym is None and (target_file, attr_name) in by_file_and_qname:
                return by_file_and_qname[(target_file, attr_name)]
            if imported_sym:
                cls_method = (target_file, f"{imported_sym}.{attr_name}")
                if cls_method in by_file_and_qname:
                    return by_file_and_qname[cls_method]

        # Instance method on a local ``var = ClassName(...)`` binding.
        # Restricted to two-part expressions so ``client.a.b.c()`` chains
        # are not misattributed to the outermost class.
        if instances and len(parts) == 2 and receiver in instances:
            inst_file, inst_cls = instances[receiver]
            inst_method = (inst_file, f"{inst_cls}.{attr_name}")
            if inst_method in by_file_and_qname:
                return by_file_and_qname[inst_method]

        # Unique-name fallback is only defensible where the receiver scope
        # is known: bare ``self``/``cls`` attribute chains.  For other
        # receivers (locals, dicts, third-party objects) a repo-wide name
        # match produces false edges (e.g. ``data.get()`` -> ``Cache.get``).
        if parts[0] in ("self", "cls", "super()"):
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
        ordered_callers = lambda node: sorted(
            graph.predecessors(node),
            key=lambda caller: (
                min(graph[caller][node].get("call_lines") or [1 << 30]),
                caller,
            ),
        )
        ordered_callees = lambda node: sorted(
            graph.successors(node),
            key=lambda callee: (
                min(graph[node][callee].get("call_lines") or [1 << 30]),
                callee,
            ),
        )

        if direction in ("both", "callers"):
            caller_paths, caller_nodes, caller_cycles = self._traverse_paths(
                graph,
                start_id=start_id,
                neighbor_fn=ordered_callers,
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
                neighbor_fn=ordered_callees,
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
