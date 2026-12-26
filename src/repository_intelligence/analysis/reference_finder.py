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
        owner_class: str | None = None,
    ) -> None:
        self._target = target_name
        self._file_path = file_path
        self._source_lines = source_lines
        self._owner_class = owner_class
        self._class_stack: list[str] = []
        self.references: list[SymbolReference] = []
        self._seen: set[tuple[int, str]] = set()

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id == self._target:
            if self._owner_class is None or (
                self._class_stack
                and self._class_stack[-1] == self._owner_class
            ):
                self._record(node.func, "call")
            for arg in node.args:
                self.visit(arg)
            for kw in node.keywords:
                self.visit(kw)
            return

        if isinstance(node.func, ast.Attribute) and node.func.attr == self._target:
            if self._attribute_matches_owner(node.func):
                self._record(node.func, "call")
            self.visit(node.func.value)
            for arg in node.args:
                self.visit(arg)
            for kw in node.keywords:
                self.visit(kw)
            return

        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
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
        self._class_stack.pop()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self._target:
            if self._owner_class is None or self._attribute_matches_owner(node):
                self._record(node, "attribute")
        self.visit(node.value)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self._target and isinstance(node.ctx, ast.Load):
            if self._owner_class is None or (
                self._class_stack
                and self._class_stack[-1] == self._owner_class
            ):
                self._record(node, "name")

    def _attribute_matches_owner(self, node: ast.Attribute) -> bool:
        """Best-effort owner check for methods of a selected class."""
        if self._owner_class is None:
            return True
        if self._class_stack and self._class_stack[-1] == self._owner_class:
            if isinstance(node.value, ast.Name) and node.value.id in {"self", "cls"}:
                return True
            return isinstance(node.value, ast.Name) and (
                node.value.id.lower() == self._owner_class.lower()
            )
        if isinstance(node.value, ast.Name):
            return node.value.id.lower() in {
                self._owner_class.lower(),
                self._owner_class.lower() + "_",
            }
        if isinstance(node.value, ast.Call):
            if isinstance(node.value.func, ast.Name):
                return node.value.func.id == self._owner_class
        return False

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
        class_name: str | None = None,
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
            owner_class=class_name,
        )
        visitor.visit(tree)
        visitor.references.sort(key=lambda item: (item.line_number, item.reference_kind))
        return visitor.references
