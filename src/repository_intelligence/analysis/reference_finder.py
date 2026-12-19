"""Best-effort static AST reference finder for Python symbols."""

from __future__ import annotations

import ast

from repository_intelligence.core.models import SymbolReference


class _SymbolReferenceVisitor(ast.NodeVisitor):
    """AST visitor collecting best-effort static references to a symbol name."""

    def __init__(
        self,
        *,
        target_name: str,
        file_path: str,
        source_lines: list[str],
    ) -> None:
        self._target = target_name
        self._file_path = file_path
        self._source_lines = source_lines
        self.references: list[SymbolReference] = []
        self._seen: set[tuple[int, str]] = set()

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id == self._target:
            self._record(node.func, "call")
            for arg in node.args:
                self.visit(arg)
            for kw in node.keywords:
                self.visit(kw)
            return

        if isinstance(node.func, ast.Attribute) and node.func.attr == self._target:
            self._record(node.func, "call")
            self.visit(node.func.value)
            for arg in node.args:
                self.visit(arg)
            for kw in node.keywords:
                self.visit(kw)
            return

        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for base in node.bases:
            if isinstance(base, ast.Name) and base.id == self._target:
                self._record(base, "base_class")
            elif isinstance(base, ast.Attribute) and base.attr == self._target:
                self._record(base, "base_class")
                self.visit(base.value)
            else:
                self.visit(base)

        for keyword in node.keywords:
            self.visit(keyword)
        for decorator in node.decorator_list:
            self.visit(decorator)
        for stmt in node.body:
            self.visit(stmt)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self._target:
            self._record(node, "attribute")
        self.visit(node.value)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self._target and isinstance(node.ctx, ast.Load):
            self._record(node, "name")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == self._target:
                self._record(node, "import")
                break

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == self._target or alias.name.split(".")[-1] == self._target:
                self._record(node, "import")
                break

    def _record(self, node: ast.AST, reference_kind: str) -> None:
        line_number = int(getattr(node, "lineno", 1))
        end_line = int(getattr(node, "end_lineno", None) or line_number)
        key = (line_number, reference_kind)
        if key in self._seen:
            return
        self._seen.add(key)

        context = ""
        if 1 <= line_number <= len(self._source_lines):
            context = self._source_lines[line_number - 1].strip()

        self.references.append(
            SymbolReference(
                symbol_name=self._target,
                file_path=self._file_path,
                line_number=line_number,
                end_line=end_line,
                reference_kind=reference_kind,
                context=context,
            )
        )


class ReferenceFinder:
    """Find best-effort static references to a symbol name using Python AST analysis."""

    def find_references_in_source(
        self,
        source: str,
        *,
        symbol_name: str,
        file_path: str,
    ) -> list[SymbolReference]:
        """Return best-effort AST references to symbol_name inside a Python source string."""
        target = symbol_name.strip()
        if not target or not source.strip():
            return []

        try:
            tree = ast.parse(source, filename=file_path)
        except (SyntaxError, ValueError):
            return []

        visitor = _SymbolReferenceVisitor(
            target_name=target,
            file_path=file_path,
            source_lines=source.splitlines(),
        )
        visitor.visit(tree)
        visitor.references.sort(key=lambda item: (item.line_number, item.reference_kind))
        return visitor.references
