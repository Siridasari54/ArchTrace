"""AST-based Python source parser for extracting functions, classes, and imports."""

from __future__ import annotations

import ast
from collections.abc import Iterable

from repository_intelligence.core.models import (
    ClassInfo,
    FileParseResult,
    FunctionInfo,
    ImportInfo,
)

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


class PythonASTParser:
    """Extract structural code metadata from Python source using the built-in ast module."""

    def parse_source(self, source: str, *, file_path: str) -> FileParseResult:
        """Parse Python source text and extract functions, classes, methods, and imports."""
        if not source.strip():
            return FileParseResult(file_path=file_path, is_empty=True)

        try:
            tree = ast.parse(source, filename=file_path)
        except (SyntaxError, ValueError) as exc:
            error_msg = self._format_syntax_error(exc)
            return FileParseResult(file_path=file_path, syntax_error=error_msg)

        functions: list[FunctionInfo] = []
        classes: list[ClassInfo] = []
        imports: list[ImportInfo] = []

        self._walk_module_body(
            tree.body,
            file_path=file_path,
            functions=functions,
            classes=classes,
        )
        self._extract_imports(tree, file_path=file_path, imports=imports)

        functions.sort(key=lambda item: (item.start_line, item.name))
        classes.sort(key=lambda item: (item.start_line, item.name))
        imports.sort(key=lambda item: (item.start_line, item.module, item.name or ""))

        return FileParseResult(
            file_path=file_path,
            functions=tuple(functions),
            classes=tuple(classes),
            imports=tuple(imports),
        )

    def _walk_module_body(
        self,
        statements: Iterable[ast.stmt],
        *,
        file_path: str,
        functions: list[FunctionInfo],
        classes: list[ClassInfo],
    ) -> None:
        """Collect module-level, nested, and conditional functions and classes."""
        for stmt in statements:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(self._extract_function(stmt, file_path=file_path))
                self._walk_nested_in_function(
                    stmt.body,
                    file_path=file_path,
                    functions=functions,
                )
            elif isinstance(stmt, ast.ClassDef):
                classes.append(self._extract_class(stmt, file_path=file_path))
            else:
                for child_body in self._iter_child_statement_lists(stmt):
                    self._walk_module_body(
                        child_body,
                        file_path=file_path,
                        functions=functions,
                        classes=classes,
                    )

    def _walk_nested_in_function(
        self,
        statements: Iterable[ast.stmt],
        *,
        file_path: str,
        functions: list[FunctionInfo],
    ) -> None:
        """Collect nested function definitions inside a function body."""
        for stmt in statements:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(self._extract_function(stmt, file_path=file_path))
                self._walk_nested_in_function(
                    stmt.body,
                    file_path=file_path,
                    functions=functions,
                )
            elif isinstance(stmt, ast.ClassDef):
                continue
            else:
                for child_body in self._iter_child_statement_lists(stmt):
                    self._walk_nested_in_function(
                        child_body,
                        file_path=file_path,
                        functions=functions,
                    )

    def _extract_class(self, node: ast.ClassDef, *, file_path: str) -> ClassInfo:
        """Extract a class definition and all methods defined directly in its body."""
        start_line, end_line = self._get_line_range(node)
        bases = tuple(self._safe_unparse(base) for base in node.bases)
        methods = tuple(
            self._extract_function(stmt, file_path=file_path, class_name=node.name)
            for stmt in node.body
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
        return ClassInfo(
            name=node.name,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            bases=bases,
            methods=methods,
        )

    def _extract_function(
        self,
        node: FunctionNode,
        *,
        file_path: str,
        class_name: str | None = None,
    ) -> FunctionInfo:
        """Extract a function or method with parameters, return info, and line numbers."""
        start_line, end_line = self._get_line_range(node)
        parameters = self._extract_parameters(node.args)
        return_annotation = (
            self._safe_unparse(node.returns) if node.returns is not None else None
        )
        return_expressions = self._extract_return_expressions(node.body)
        return FunctionInfo(
            name=node.name,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            parameters=parameters,
            return_annotation=return_annotation,
            return_expressions=return_expressions,
            is_async=isinstance(node, ast.AsyncFunctionDef),
            class_name=class_name,
        )

    def _extract_parameters(self, args_node: ast.arguments) -> tuple[str, ...]:
        """Format positional, vararg, keyword-only, and kwarg parameters cleanly."""
        formatted: list[str] = []

        posonly = list(args_node.posonlyargs)
        positional = posonly + list(args_node.args)
        defaults = list(args_node.defaults)
        num_without_default = len(positional) - len(defaults)

        for idx, arg in enumerate(positional):
            default_node = (
                defaults[idx - num_without_default]
                if idx >= num_without_default
                else None
            )
            formatted.append(self._format_arg(arg, default_node=default_node))
            if posonly and idx == len(posonly) - 1:
                formatted.append("/")

        if args_node.vararg is not None:
            formatted.append(self._format_arg(args_node.vararg, prefix="*"))
        elif args_node.kwonlyargs:
            formatted.append("*")

        for kw_arg, kw_default in zip(args_node.kwonlyargs, args_node.kw_defaults):
            formatted.append(self._format_arg(kw_arg, default_node=kw_default))

        if args_node.kwarg is not None:
            formatted.append(self._format_arg(args_node.kwarg, prefix="**"))

        return tuple(formatted)

    def _format_arg(
        self,
        arg: ast.arg,
        *,
        default_node: ast.expr | None = None,
        prefix: str = "",
    ) -> str:
        """Render a single AST argument with optional prefix, annotation, and default."""
        parts = [f"{prefix}{arg.arg}"]
        if arg.annotation is not None:
            parts.append(f": {self._safe_unparse(arg.annotation)}")
        if default_node is not None:
            parts.append(f" = {self._safe_unparse(default_node)}")
        return "".join(parts)

    def _extract_return_expressions(
        self, body: Iterable[ast.stmt]
    ) -> tuple[str, ...]:
        """Collect unique return expressions in this function without entering nested scopes."""
        expressions: list[str] = []

        def _visit_statements(stmts: Iterable[ast.stmt]) -> None:
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(stmt, ast.Return):
                    expr = (
                        self._safe_unparse(stmt.value)
                        if stmt.value is not None
                        else "None"
                    )
                    expressions.append(expr)
                for child_body in self._iter_child_statement_lists(stmt):
                    _visit_statements(child_body)

        _visit_statements(body)
        return tuple(dict.fromkeys(expressions))

    def _extract_imports(
        self,
        tree: ast.AST,
        *,
        file_path: str,
        imports: list[ImportInfo],
    ) -> None:
        """Extract all import and from-import statements in the module AST."""
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                start_line, end_line = self._get_line_range(node)
                for alias in node.names:
                    imports.append(
                        ImportInfo(
                            module=alias.name,
                            name=None,
                            alias=alias.asname,
                            is_from_import=False,
                            file_path=file_path,
                            start_line=start_line,
                            end_line=end_line,
                        )
                    )
            elif isinstance(node, ast.ImportFrom):
                start_line, end_line = self._get_line_range(node)
                module_prefix = "." * node.level
                module_name = f"{module_prefix}{node.module or ''}"
                for alias in node.names:
                    imports.append(
                        ImportInfo(
                            module=module_name,
                            name=alias.name,
                            alias=alias.asname,
                            is_from_import=True,
                            file_path=file_path,
                            start_line=start_line,
                            end_line=end_line,
                        )
                    )

    @staticmethod
    def _iter_child_statement_lists(stmt: ast.stmt) -> Iterable[list[ast.stmt]]:
        """Yield nested statement lists inside compound control-flow statements."""
        for attr in ("body", "orelse", "finalbody"):
            child = getattr(stmt, attr, None)
            if isinstance(child, list):
                yield child
        handlers = getattr(stmt, "handlers", None)
        if isinstance(handlers, list):
            for handler in handlers:
                if isinstance(handler, ast.ExceptHandler):
                    yield handler.body
        cases = getattr(stmt, "cases", None)
        if isinstance(cases, list):
            for case in cases:
                if isinstance(getattr(case, "body", None), list):
                    yield case.body

    @staticmethod
    def _get_line_range(node: ast.AST) -> tuple[int, int]:
        """Return (start_line, end_line) using AST location attributes."""
        start_line = getattr(node, "lineno", 1)
        end_line = getattr(node, "end_lineno", None)
        if end_line is None:
            end_line = start_line
        return int(start_line), int(end_line)

    @staticmethod
    def _safe_unparse(node: ast.AST) -> str:
        """Convert an AST expression back to readable source text."""
        try:
            return ast.unparse(node)
        except Exception:  # pragma: no cover - defensive fallback
            return "<expr>"

    @staticmethod
    def _format_syntax_error(exc: Exception) -> str:
        """Format syntax or value errors into a clear single-line diagnostic."""
        if isinstance(exc, SyntaxError):
            line_info = f"line {exc.lineno}" if exc.lineno is not None else "unknown line"
            detail = exc.msg or "invalid syntax"
            return f"SyntaxError at {line_info}: {detail}"
        return f"ParseError: {exc}"
