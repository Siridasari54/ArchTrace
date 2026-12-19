"""Practical, limited entry-point and framework-registration detection.

Detects confirmed startup points (``__main__`` guards, framework app objects,
route decorators, Django hooks, LangGraph workflows) plus best-effort
candidates (Streamlit scripts, WSGI/ASGI files, common script names).

This is intentionally not a complete framework analysis: it reports what it
can verify from AST patterns and labels guesses as ``best_effort``.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.models import RepositoryIngestionResult
from repository_intelligence.ingestion.file_reader import SafeFileReader

logger = logging.getLogger(__name__)

_CONFIRMED = "confirmed"
_BEST_EFFORT = "best_effort"

_FRAMEWORK_CONSTRUCTORS = {
    "Flask": "flask",
    "FastAPI": "fastapi",
}
_ROUTE_METHODS = {"route", "get", "post", "put", "delete", "patch", "api_route", "websocket"}
_SCRIPT_NAME_CANDIDATES = {"main.py", "run.py", "__main__.py", "app.py"}
_WSGI_NAMES = {"wsgi.py", "asgi.py"}
_MAX_FILE_BYTES = 512 * 1024


@dataclass(frozen=True, slots=True)
class EntryPoint:
    """A detected application entry point or framework-registered handler."""

    kind: str
    name: str
    file_path: str
    line_number: int
    detail: str = ""
    confidence: str = _CONFIRMED


@dataclass(frozen=True, slots=True)
class EntryPointReport:
    """All detected entry points for a repository, sorted deterministically."""

    entries: tuple[EntryPoint, ...] = ()

    @property
    def confirmed(self) -> tuple[EntryPoint, ...]:
        """Return only confirmed (non-guess) entry points."""
        return tuple(e for e in self.entries if e.confidence == _CONFIRMED)

    @property
    def best_effort(self) -> tuple[EntryPoint, ...]:
        """Return best-effort guesses that need human verification."""
        return tuple(e for e in self.entries if e.confidence == _BEST_EFFORT)


def detect_entry_points(
    repo_result: RepositoryIngestionResult,
    *,
    settings: RepositorySettings | None = None,
) -> EntryPointReport:
    """Scan collected Python files for startup points and route registrations."""
    cfg = settings or RepositorySettings()
    reader = SafeFileReader(cfg)
    root = Path(repo_result.local_path)
    entries: list[EntryPoint] = []

    for rel_path in repo_result.file_paths:
        entries.extend(_scan_file(reader, root, rel_path))

    entries.sort(key=lambda e: (e.confidence != _CONFIRMED, e.file_path, e.line_number))
    return EntryPointReport(entries=tuple(entries))


def _scan_file(
    reader: SafeFileReader, root: Path, rel_path: str
) -> list[EntryPoint]:
    """Parse one Python file and extract entry-point evidence."""
    try:
        data = reader.read_file(root, rel_path)
    except Exception:
        return []
    if len(data.content) > _MAX_FILE_BYTES:
        return []
    try:
        tree = ast.parse(data.content, filename=rel_path)
    except SyntaxError:
        return []

    visitor = _EntryPointVisitor(rel_path)
    visitor.visit(tree)
    _finish_file_entries(visitor)
    return visitor.entries


class _EntryPointVisitor(ast.NodeVisitor):
    """Collect entry-point patterns from a single module AST."""

    def __init__(self, file_path: str) -> None:
        self._file_path = file_path
        self.entries: list[EntryPoint] = []
        self._app_objects: dict[str, str] = {}  # variable name -> framework
        self._has_main_guard = False
        self._streamlit_used = False
        self._langgraph_nodes: list[str] = []

    # -- imports ---------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root_name = alias.name.split(".", 1)[0]
            if root_name == "streamlit":
                self._streamlit_used = True
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module == "streamlit":
            self._streamlit_used = True
        self.generic_visit(node)

    # -- assignments -----------------------------------------------------
    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                framework = _constructor_framework(node.value)
                if framework is not None:
                    self._app_objects[target.id] = framework
                    self._add(
                        "framework_app",
                        target.id,
                        node.lineno,
                        f"{framework} application object",
                    )
                if _is_wsgi_assignment(target.id, node.value):
                    self._add(
                        "wsgi_app",
                        target.id,
                        node.lineno,
                        "WSGI/ASGI application callable",
                        confidence=_BEST_EFFORT,
                    )
                if target.id == "urlpatterns":
                    self._add(
                        "django_urls",
                        "urlpatterns",
                        node.lineno,
                        "Django URL configuration",
                    )
                if target.id == "INSTALLED_APPS":
                    self._add(
                        "django_settings",
                        "INSTALLED_APPS",
                        node.lineno,
                        "Django settings module",
                    )
        self.generic_visit(node)

    # -- function defs (route decorators) --------------------------------
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_function(node)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_function(node)
        self.generic_visit(node)

    def _check_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            framework = self._route_framework(dec)
            if framework is None:
                continue
            path_arg = _first_string_arg(dec)
            framework_label = {
                "flask": "Flask",
                "fastapi": "FastAPI",
                "router": "Router",
            }.get(framework, framework)
            detail = f"{framework_label} registered route"
            if path_arg:
                detail += f" '{path_arg}'"
            detail += " (invoked by the framework, not by direct callers)"
            self._add("route_handler", node.name, node.lineno, detail)

    def _route_framework(self, dec: ast.expr) -> str | None:
        """Return 'flask'/'fastapi' if the decorator registers a route."""
        func = dec.func if isinstance(dec, ast.Call) else dec
        if not isinstance(func, ast.Attribute):
            return None
        if func.attr not in _ROUTE_METHODS:
            return None
        base = func.value
        if isinstance(base, ast.Name) and base.id in self._app_objects:
            return self._app_objects[base.id]
        # Router-style: @router.get(...) / @bp.route(...) registrations
        if isinstance(base, ast.Name) and base.id in {"router", "bp", "blueprint"}:
            return "router"
        return None

    # -- __main__ guard ---------------------------------------------------
    def visit_If(self, node: ast.If) -> None:
        if _is_main_guard(node.test):
            self._has_main_guard = True
            self._add(
                "script_main",
                "__main__",
                node.lineno,
                "if __name__ == '__main__' entry block",
            )
        self.generic_visit(node)

    # -- django / langgraph call patterns ---------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = ""
        if isinstance(func, ast.Attribute):
            name = func.attr
        elif isinstance(func, ast.Name):
            name = func.id

        if name == "execute_from_command_line":
            self._add(
                "django_management",
                "manage.py",
                node.lineno,
                "Django management command entry",
            )
        elif name == "StateGraph":
            self._add(
                "langgraph_workflow",
                _class_or_var_name(node),
                node.lineno,
                "LangGraph StateGraph workflow definition",
            )
        elif name == "add_node":
            label = _first_string_arg(node)
            if label:
                self._langgraph_nodes.append(label)
        self.generic_visit(node)

    # -- helpers -----------------------------------------------------------
    def _add(
        self,
        kind: str,
        name: str,
        line: int,
        detail: str,
        *,
        confidence: str = _CONFIRMED,
    ) -> None:
        self.entries.append(
            EntryPoint(
                kind=kind,
                name=name,
                file_path=self._file_path,
                line_number=line,
                detail=detail,
                confidence=confidence,
            )
        )


def _finish_file_entries(visitor: _EntryPointVisitor) -> None:
    """Add file-level best-effort entries after visiting a module."""
    if visitor._langgraph_nodes:
        node_list = ", ".join(visitor._langgraph_nodes[:10])
        for index, entry in enumerate(visitor.entries):
            if entry.kind == "langgraph_workflow":
                visitor.entries[index] = EntryPoint(
                    kind=entry.kind,
                    name=entry.name,
                    file_path=entry.file_path,
                    line_number=entry.line_number,
                    detail=f"{entry.detail}; nodes: {node_list}",
                    confidence=entry.confidence,
                )
                break
    name = PurePosixPath(visitor._file_path).name
    if visitor._streamlit_used:
        visitor.entries.append(
            EntryPoint(
                kind="streamlit_app",
                name=name,
                file_path=visitor._file_path,
                line_number=1,
                detail="Streamlit script (runs top-to-bottom via `streamlit run`)",
                confidence=_BEST_EFFORT,
            )
        )
    if name in _SCRIPT_NAME_CANDIDATES and not visitor._has_main_guard:
        visitor.entries.append(
            EntryPoint(
                kind="script_candidate",
                name=name,
                file_path=visitor._file_path,
                line_number=1,
                detail="Common script name; verify how it is launched",
                confidence=_BEST_EFFORT,
            )
        )
    if name in _WSGI_NAMES and not any(e.kind == "wsgi_app" for e in visitor.entries):
        visitor.entries.append(
            EntryPoint(
                kind="wsgi_app",
                name=name,
                file_path=visitor._file_path,
                line_number=1,
                detail="WSGI/ASGI entry file by convention",
                confidence=_BEST_EFFORT,
            )
        )


def _constructor_framework(node: ast.expr) -> str | None:
    """Return 'flask'/'fastapi' if the expression constructs a web app."""
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Name) and func.id in _FRAMEWORK_CONSTRUCTORS:
        return _FRAMEWORK_CONSTRUCTORS[func.id]
    if isinstance(func, ast.Attribute) and func.attr in _FRAMEWORK_CONSTRUCTORS:
        return _FRAMEWORK_CONSTRUCTORS[func.attr]
    return None


def _is_wsgi_assignment(name: str, value: ast.expr) -> bool:
    """Detect `application = ...` style WSGI callable assignments."""
    return name == "application" and isinstance(value, ast.Name)


def _is_main_guard(test: ast.expr) -> bool:
    """Return True for `__name__ == '__main__'` comparisons."""
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return False
    left, right = test.left, test.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    )


def _first_string_arg(node: ast.expr) -> str:
    """Extract the first string literal argument from a call/decorator."""
    call = node if isinstance(node, ast.Call) else None
    if call is None or not call.args:
        return ""
    first = call.args[0]
    return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else ""


def _class_or_var_name(node: ast.Call) -> str:
    """Best-effort name for a StateGraph(...) instantiation."""
    return "StateGraph"
