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
    "APIRouter": "router",
    "Blueprint": "router",
    "Typer": "typer",
}
_ROUTE_METHODS = {"route", "get", "post", "put", "delete", "patch", "api_route", "websocket"}
_CLI_METHODS = {"command", "callback"}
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
    target_functions: tuple[str, ...] = ()
    flow_edges: tuple[str, ...] = ()
    node_labels: tuple[str, ...] = ()
    graph_entry: str = ""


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
        self._cli_objects: set[str] = set()
        self._has_main_guard = False
        self._streamlit_used = False
        self._streamlit_module_calls = False
        self._st_names: set[str] = set()
        self._langgraph_nodes: list[str] = []
        self._langgraph_targets: list[str] = []
        self._langgraph_edges: list[str] = []
        self._langgraph_entry: str = ""
        self._router_prefixes: list[str] = []
        self._relative_imports: set[str] = set()
        self._nested = 0  # >0 inside function/class bodies

    # -- nesting ---------------------------------------------------------
    def _nested_visit(self, node: ast.AST) -> None:
        self._nested += 1
        self.generic_visit(node)
        self._nested -= 1

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._nested_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._nested_visit(node)

    # -- imports ---------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root_name = alias.name.split(".", 1)[0]
            # Only a top-level import marks a runnable Streamlit script —
            # function-level `import streamlit` is a lazy session-state
            # read inside a library module, not an app entry point.
            if root_name == "streamlit" and not self._nested:
                self._streamlit_used = True
                if alias.name == "streamlit":
                    self._st_names.add(alias.asname or "streamlit")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module == "streamlit" and not self._nested:
            self._streamlit_used = True
            for alias in node.names:
                if alias.name != "*":
                    self._st_names.add(alias.asname or alias.name)
        # `from . import main` / `from ..pkg import bp` — the imported name
        # may be a Blueprint/APIRouter defined in a sibling module; its
        # @name.route decorators are route registrations.
        if node.level and node.module is None:
            for alias in node.names:
                if alias.name != "*":
                    self._relative_imports.add(alias.name)
        elif node.level:
            for alias in node.names:
                if alias.name != "*":
                    self._relative_imports.add(alias.asname or alias.name)
        self.generic_visit(node)

    # -- assignments -----------------------------------------------------
    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                framework = _constructor_framework(node.value)
                if framework == "typer":
                    self._cli_objects.add(target.id)
                    self._add(
                        "cli_command",
                        target.id,
                        node.lineno,
                        "Typer CLI application object",
                    )
                elif framework is not None:
                    self._app_objects[target.id] = framework
                    if framework in {"flask", "fastapi"}:
                        self._add(
                            "framework_app",
                            target.id,
                            node.lineno,
                            f"{framework} application object",
                        )
                elif _is_click_group_call(node.value):
                    self._cli_objects.add(target.id)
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

    # -- function defs (route / CLI decorators) --------------------------
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._nested += 1
        self._check_function(node)
        self.generic_visit(node)
        self._nested -= 1

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._nested += 1
        self._check_function(node)
        self.generic_visit(node)
        self._nested -= 1

    def _check_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            framework = self._route_framework(dec)
            if framework is not None:
                path_arg = _first_string_arg(dec)
                framework_label = {
                    "flask": "Flask",
                    "fastapi": "FastAPI",
                    "router": "Router",
                }.get(framework, framework)
                method = _decorator_attr(dec)
                method_label = (
                    method.upper()
                    if method in {"get", "post", "put", "delete", "patch"}
                    else method
                )
                detail = f"{framework_label} registered route"
                if path_arg:
                    detail += f" '{path_arg}'"
                if method_label and method_label != "route" and framework != "fastapi":
                    detail += f" ({method_label})"
                detail += " (invoked by the framework, not by direct callers)"
                self._add(
                    "route_handler",
                    node.name,
                    node.lineno,
                    detail,
                    target_functions=(node.name,),
                )
                continue
            if self._is_cli_decorator(dec):
                cmd_name = _first_string_arg(dec) or node.name
                self._add(
                    "cli_command",
                    node.name,
                    node.lineno,
                    f"CLI command '{cmd_name}'",
                    target_functions=(node.name,),
                )

    def _is_cli_decorator(self, dec: ast.expr) -> bool:
        """Return True for @cli.command / @app.command / @click.command."""
        func = dec.func if isinstance(dec, ast.Call) else dec
        if not isinstance(func, ast.Attribute) or func.attr not in _CLI_METHODS:
            return False
        base = func.value
        if isinstance(base, ast.Name) and (
            base.id in self._cli_objects or base.id in {"click", "cli", "typer"}
        ):
            return True
        return False

    def _route_framework(self, dec: ast.expr) -> str | None:
        """Return 'flask'/'fastapi'/'router' if the decorator registers a route."""
        func = dec.func if isinstance(dec, ast.Call) else dec
        if not isinstance(func, ast.Attribute):
            return None
        if func.attr not in _ROUTE_METHODS:
            return None
        base = func.value
        if isinstance(base, ast.Name) and base.id in self._app_objects:
            return self._app_objects[base.id]
        # Router-style: @router.get(...) / @bp.route(...) registrations,
        # including blueprint objects imported from sibling modules
        # (`from . import main` then `@main.route(...)`).
        if isinstance(base, ast.Name) and (
            base.id in {"router", "bp", "blueprint"}
            or base.id in self._relative_imports
        ):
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

    # -- django / fastapi / langgraph call patterns -----------------------
    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        # A runnable Streamlit script renders via module-level ``st.*``
        # calls; modules that only use Streamlit inside functions are UI
        # component libraries, not entry points.
        if not self._nested and self._st_names:
            if isinstance(func, ast.Attribute):
                if (
                    isinstance(func.value, ast.Name)
                    and func.value.id in self._st_names
                ):
                    self._streamlit_module_calls = True
            elif isinstance(func, ast.Name) and func.id in self._st_names:
                self._streamlit_module_calls = True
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
        elif name == "include_router":
            router_arg = _callable_name(node.args[0]) if node.args else ""
            prefix = _keyword_string_arg(node, "prefix")
            if router_arg:
                desc = f"{router_arg} ({prefix})" if prefix else router_arg
                if desc not in self._router_prefixes:
                    self._router_prefixes.append(desc)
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
                if len(node.args) >= 2:
                    fn_name = _callable_name(node.args[1])
                    if fn_name and fn_name not in self._langgraph_targets:
                        self._langgraph_targets.append(fn_name)
        elif name == "set_entry_point":
            label = _first_string_arg(node)
            if label:
                self._langgraph_entry = label
        elif name == "add_edge" and len(node.args) >= 2:
            src = _edge_endpoint(node.args[0])
            dst = _edge_endpoint(node.args[1])
            if src and dst:
                edge = f"{src} -> {dst}"
                if edge not in self._langgraph_edges:
                    self._langgraph_edges.append(edge)
        elif name == "add_conditional_edges" and len(node.args) >= 2:
            src = _edge_endpoint(node.args[0])
            router_fn = _callable_name(node.args[1]) or "conditional_router"
            if router_fn and router_fn not in self._langgraph_targets:
                self._langgraph_targets.append(router_fn)
            destinations = _conditional_destinations(node.args[2]) if len(node.args) >= 3 else ()
            if src and router_fn:
                if destinations:
                    for dst in destinations:
                        edge = f"{src} => {dst} via {router_fn}"
                        if edge not in self._langgraph_edges:
                            self._langgraph_edges.append(edge)
                else:
                    edge = f"{src} => ? via {router_fn}"
                    if edge not in self._langgraph_edges:
                        self._langgraph_edges.append(edge)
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
        target_functions: tuple[str, ...] = (),
        flow_edges: tuple[str, ...] = (),
    ) -> None:
        self.entries.append(
            EntryPoint(
                kind=kind,
                name=name,
                file_path=self._file_path,
                line_number=line,
                detail=detail,
                confidence=confidence,
                target_functions=target_functions,
                flow_edges=flow_edges,
            )
        )


def _finish_file_entries(visitor: _EntryPointVisitor) -> None:
    """Add file-level best-effort entries after visiting a module."""
    if visitor._langgraph_nodes or visitor._langgraph_edges:
        detail_parts: list[str] = []
        if visitor._langgraph_entry:
            detail_parts.append(f"entry: {visitor._langgraph_entry}")
        if visitor._langgraph_nodes:
            detail_parts.append(f"nodes: {', '.join(visitor._langgraph_nodes[:10])}")
        suffix = f"; {'; '.join(detail_parts)}" if detail_parts else ""
        for index, entry in enumerate(visitor.entries):
            if entry.kind == "langgraph_workflow":
                visitor.entries[index] = EntryPoint(
                    kind=entry.kind,
                    name=entry.name,
                    file_path=entry.file_path,
                    line_number=entry.line_number,
                    detail=f"{entry.detail}{suffix}",
                    confidence=entry.confidence,
                    target_functions=tuple(visitor._langgraph_targets[:12]),
                    flow_edges=tuple(visitor._langgraph_edges[:15]),
                    node_labels=tuple(visitor._langgraph_nodes[:15]),
                    graph_entry=visitor._langgraph_entry,
                )
                break
    if visitor._router_prefixes:
        routers_summary = ", ".join(visitor._router_prefixes[:6])
        for index, entry in enumerate(visitor.entries):
            if entry.kind == "framework_app":
                visitor.entries[index] = EntryPoint(
                    kind=entry.kind,
                    name=entry.name,
                    file_path=entry.file_path,
                    line_number=entry.line_number,
                    detail=f"{entry.detail}; routers: {routers_summary}",
                    confidence=entry.confidence,
                    target_functions=entry.target_functions,
                    flow_edges=entry.flow_edges,
                )
                break
    name = PurePosixPath(visitor._file_path).name
    if visitor._streamlit_used and visitor._streamlit_module_calls:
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
    if (
        name in _SCRIPT_NAME_CANDIDATES
        and not visitor._has_main_guard
        # A file that already yielded a real entry (framework app, routes,
        # streamlit script) is covered — the name guess adds only noise.
        and not visitor.entries
    ):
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


def _decorator_attr(dec: ast.expr) -> str:
    func = dec.func if isinstance(dec, ast.Call) else dec
    return func.attr if isinstance(func, ast.Attribute) else ""


def _is_click_group_call(node: ast.expr) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "group":
        return True
    if isinstance(func, ast.Name) and func.id == "group":
        return True
    return False


def _callable_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _edge_endpoint(node: ast.expr) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _conditional_destinations(node: ast.expr) -> tuple[str, ...]:
    """Extract destination node names from a conditional-edge path map.

    ``add_conditional_edges(source, path, path_map)`` maps router return
    values to node names; the map is usually a dict literal of string
    constants. Anything else yields no destinations (honest unknown).
    """
    if not isinstance(node, ast.Dict):
        return ()
    destinations: list[str] = []
    for value in node.values:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            if value.value not in destinations:
                destinations.append(value.value)
    return tuple(destinations)


def _keyword_string_arg(node: ast.Call, name: str) -> str:
    for kw in node.keywords:
        if (
            kw.arg == name
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
        ):
            return kw.value.value
    return ""
