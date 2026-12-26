"""Source-level region and evidence analysis for application flows.

This module answers three questions that the call graph alone cannot:

1. **Which module-level calls belong to which execution region.**  A
   Streamlit script's top level is not one sequential journey: calls inside
   ``if page == "..."`` blocks or ``if st.button(...)`` guards only run when
   the user triggers them.  ``analyze_module_regions`` partitions module-level
   call-site lines into an unguarded *startup* region and per-guard *feature*
   regions, using only AST evidence from the source file.

2. **What a function is for.**  ``SourceIndex`` lazily parses each needed
   file once and exposes docstrings (``ast.get_docstring``) keyed by the same
   qualified names the call graph uses.

3. **Whether outgoing calls are genuine branches.**  ``conditional_labels``
   reports which call sites sit inside ``if``/``elif``/``else``/``except``
   branches of the caller's own body, so only source-evidenced decisions are
   ever labeled as branches.

Everything here is best-effort static analysis: when the AST cannot establish
a fact, callers get empty results and must fall back honestly.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from repository_intelligence.analysis.entry_points import (
    _is_main_guard,
    _keyword_string_arg,
)

# Streamlit widgets whose return value gates execution.  ``button`` and
# ``form_submit_button`` are direct triggers; the rest produce values that
# are commonly tested in ``if`` statements (uploads, selections, toggles).
_WIDGET_CALLS = frozenset(
    {
        "button",
        "form_submit_button",
        "checkbox",
        "radio",
        "selectbox",
        "multiselect",
        "slider",
        "file_uploader",
        "audio_input",
        "camera_input",
        "text_input",
        "text_area",
        "number_input",
        "date_input",
        "time_input",
        "color_picker",
        "toggle",
        "download_button",
        "chat_input",
    }
)

_MODULE_QNAME = "<module>"
_MAX_FEATURE_REGIONS = 18

_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF☀-➿\U0001F1E6-\U0001F1FF\uFE00-\uFE0F\u200D]"
)


@dataclass(frozen=True, slots=True)
class CodeRegion:
    """One execution region of a module's top level.

    ``kind`` is ``"feature"`` for a user-triggered guard or ``"main"`` for an
    ``if __name__ == '__main__'`` block.  ``call_lines`` are the line numbers
    of module-level ``ast.Call`` nodes inside the region.
    """

    kind: str
    title: str
    detail: str
    call_lines: frozenset[int]
    line_number: int
    is_page: bool = False  # guard is a page/option selector, not a button
    widget: str = ""  # streamlit widget attr that gates this region
    parent: str = ""  # enclosing page/feature title for nested actions
    item_hint: str = ""  # singular noun for the loop item a control acts on


@dataclass(frozen=True, slots=True)
class ModuleRegions:
    """Partition of a module's top-level call lines.

    ``features`` are user-triggered regions in source order;
    ``startup_lines`` are module-level calls not guarded by any widget or
    page condition (imports side effects, session init, layout).
    """

    features: tuple[CodeRegion, ...] = ()
    startup_lines: frozenset[int] = frozenset()
    has_main_guard: bool = False

    @property
    def is_empty(self) -> bool:
        return not self.features and not self.startup_lines


# ---------------------------------------------------------------------------
# Module region analysis
# ---------------------------------------------------------------------------


def _iter_module_calls(tree: ast.Module) -> Iterable[ast.Call]:
    """Yield Call nodes at module scope (not inside def/class/lambda)."""

    def _visit(node: ast.AST) -> Iterable[ast.Call]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Call):
                yield child
            yield from _visit(child)

    for stmt in tree.body:
        yield from _visit(stmt)


def _call_func_name(node: ast.Call) -> tuple[str, str]:
    """Return (receiver, attr) for ``recv.attr(...)`` or ('', name) for ``f(...)``."""
    func = node.func
    if isinstance(func, ast.Attribute):
        receiver = func.value.id if isinstance(func.value, ast.Name) else ""
        return receiver, func.attr
    if isinstance(func, ast.Name):
        return "", func.id
    return "", ""


def _is_widget_call(node: ast.Call, st_aliases: set[str], widget_names: set[str]) -> bool:
    """True when the call is a Streamlit widget invocation."""
    receiver, attr = _call_func_name(node)
    if attr not in _WIDGET_CALLS:
        return False
    if receiver in st_aliases:
        return True
    if not receiver and attr in widget_names:
        return True
    return False


def _first_string_arg(node: ast.Call) -> str:
    for arg in node.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value
    return ""


def _expr_names(node: ast.AST) -> set[str]:
    """All Name identifiers referenced anywhere inside an expression."""
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _string_constants(node: ast.AST) -> list[str]:
    return [
        n.value
        for n in ast.walk(node)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]


def _is_page_selector(test: ast.expr) -> bool:
    """True for `value == "option"` guards — page/option selectors.

    Distinguishes navigation-style conditions from direct widget calls
    like `if st.button("Go")` so trigger labels stay honest.
    """
    if not isinstance(test, ast.Compare):
        return False
    if not any(isinstance(op, ast.Eq) for op in test.ops):
        return False
    return bool(_string_constants(test))


def _clean_label(text: str) -> str:
    """Strip emoji/decorative characters and collapse whitespace."""
    text = _EMOJI_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip(" -–—:|")
    return text


def _guard_label(test: ast.expr, widget_labels: Mapping[str, str]) -> str:
    """Short human label for a guard's trigger, from string evidence."""
    # Direct widget call in the test: `if st.button("Analyze")`.
    for node in ast.walk(test):
        if isinstance(node, ast.Call):
            receiver, attr = _call_func_name(node)
            if attr in _WIDGET_CALLS:
                label = _first_string_arg(node) or _keyword_string_arg(node, "label")
                if label:
                    return _clean_label(label)
                # Unlabeled/dynamic-label widget — no honest short name.
                return ""
    # `value == "option"` — the constant is what the user picked (page or
    # mode selector); more specific than the widget's own label.
    if isinstance(test, ast.Compare) and any(
        isinstance(op, ast.Eq) for op in test.ops
    ):
        constants = _string_constants(test)
        if constants:
            return _clean_label(constants[0])
    # Variable holding a widget result: prefer its widget's label arg
    # (`check_btn` -> "Check Eligibility").
    names = _expr_names(test)
    for name in sorted(names):
        if name in widget_labels and widget_labels[name]:
            return _clean_label(widget_labels[name])
    # Last resort: any other string literal in the condition.
    constants = _string_constants(test)
    if constants:
        return _clean_label(constants[0])
    return ""


def _guard_widget(
    test: ast.expr,
    widget_kinds: Mapping[str, str],
) -> str:
    """Streamlit widget attr behind a guard, when identifiable."""
    for node in ast.walk(test):
        if isinstance(node, ast.Call):
            _receiver, attr = _call_func_name(node)
            if attr in _WIDGET_CALLS:
                return attr
    for name in sorted(_expr_names(test)):
        if name in widget_kinds:
            return widget_kinds[name]
    return ""


def _body_call_lines(stmts: Iterable[ast.stmt]) -> set[int]:
    """Module-scope Call line numbers inside a statement list."""
    lines: set[int] = set()
    for stmt in stmts:
        for node in _iter_module_calls_from(stmt):
            lines.add(int(getattr(node, "lineno", 0)))
    return {line for line in lines if line}


def _iter_module_calls_from(stmt: ast.stmt) -> Iterable[ast.Call]:
    """Call nodes inside ``stmt`` that stay at module scope."""

    def _visit(node: ast.AST) -> Iterable[ast.Call]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Call):
                yield child
            yield from _visit(child)

    yield from _visit(stmt)


def _collect_widget_assignments(
    tree: ast.Module,
) -> tuple[set[str], dict[str, str], set[str], set[str], dict[str, str]]:
    """Find Streamlit aliases, widget names, and widget-result variables.

    Returns ``(st_aliases, widget_func_names, widget_vars, widget_labels,
    widget_kinds)`` where ``widget_kinds`` maps a variable to the widget
    attribute that produced it (``button``, ``file_uploader``, ...).
    """
    st_aliases: set[str] = {"st", "streamlit"}
    widget_names: set[str] = set()
    widget_vars: set[str] = set()
    widget_labels: dict[str, str] = {}
    widget_kinds: dict[str, str] = {}

    for stmt in ast.walk(tree):
        # Track `import streamlit as X` / `import streamlit`.
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name == "streamlit" or alias.name.startswith("streamlit."):
                    st_aliases.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom) and stmt.module == "streamlit":
            for alias in stmt.names:
                if alias.name in _WIDGET_CALLS:
                    widget_names.add(alias.asname or alias.name)

    def _module_level_statements(
        stmts: Iterable[ast.stmt],
    ) -> Iterable[ast.stmt]:
        """Statements at module scope, descending through compound
        statements but never into function/class/lambda scopes."""
        for stmt in stmts:
            yield stmt
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            for attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, attr, None)
                if isinstance(child, list):
                    yield from _module_level_statements(child)
            for handler in getattr(stmt, "handlers", ()):
                if isinstance(handler, ast.ExceptHandler):
                    yield from _module_level_statements(handler.body)

    for stmt in _module_level_statements(tree.body):
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign):
            targets = list(stmt.targets)
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            targets = [stmt.target]
            value = stmt.value
        if value is None or not isinstance(value, ast.Call):
            continue
        receiver, attr = _call_func_name(value)
        is_widget = (
            attr in _WIDGET_CALLS
            and (receiver in st_aliases or (not receiver and attr in widget_names))
        )
        if not is_widget:
            continue
        label = _first_string_arg(value) or _keyword_string_arg(value, "label")
        for target in targets:
            if isinstance(target, ast.Name):
                widget_vars.add(target.id)
                widget_kinds.setdefault(target.id, attr)
                if label:
                    widget_labels[target.id] = label
                elif attr:
                    widget_labels[target.id] = attr.replace("_", " ")
    return st_aliases, widget_names, widget_vars, widget_labels, widget_kinds


def _guard_test_is_interactive(
    test: ast.expr,
    *,
    st_aliases: set[str],
    widget_names: set[str],
    widget_vars: set[str],
) -> bool:
    """True when an ``if`` test depends on a widget result or widget call."""
    for node in ast.walk(test):
        if isinstance(node, ast.Call) and _is_widget_call(
            node, st_aliases, widget_names
        ):
            return True
    # A widget *result variable* only marks a trigger when it gates on the
    # widget's own state — ``if uploaded is not None`` or ``mode == "Auto"``.
    # Ordering/equality comparisons against data (``cgpa < cutoff``) are
    # business logic on the value, not user triggers.
    value_only: set[str] = set()
    for node in ast.walk(test):
        if not isinstance(node, ast.Compare):
            continue
        ops = {type(op) for op in node.ops}
        allowed = ops <= {ast.Is, ast.IsNot} or (
            ops <= {ast.Eq, ast.NotEq} and bool(_string_constants(node))
        )
        if allowed:
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                value_only.add(sub.id)
    for node in ast.walk(test):
        if (
            isinstance(node, ast.Name)
            and node.id in widget_vars
            and node.id not in value_only
        ):
            return True
    return False


def _uses_session_state(test: ast.expr, st_aliases: set[str]) -> bool:
    """True when the test reads ``<st>.session_state``."""
    for node in ast.walk(test):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "session_state"
            and isinstance(node.value, ast.Name)
            and node.value.id in st_aliases
        ):
            return True
    return False


def _is_session_state_guard(
    test: ast.expr, st_aliases: set[str]
) -> bool:
    """True for nested ``if`` tests on stored UI state with a value check.

    Streamlit reruns the whole script after every interaction; conditions
    like ``messages[-1]["role"] == "user"`` gate follow-up processing that
    only runs because a previous widget action stored state.  Requiring a
    string constant keeps mere presence checks (``if st.session_state.x:``)
    — which are usually render logic — out of feature regions.
    """
    return _uses_session_state(test, st_aliases) and bool(
        _string_constants(test)
    )


_ITEM_PREFIXES = ("all_", "get_", "fetch_", "load_")
_UNWRAP_CALLS = {"enumerate", "reversed", "sorted", "list", "tuple", "set"}


def _iter_item_name(expr: ast.expr) -> str:
    """Best-effort noun for what a ``for`` loop iterates over.

    ``for s in chat_sessions`` -> ``"chat_sessions"``;
    ``enumerate(reversed(st.session_state.chat_sessions))`` unwraps to the
    same attribute.  Returns "" when nothing honest can be derived.
    """
    while isinstance(expr, ast.Call) and expr.args:
        func = expr.func
        if isinstance(func, ast.Name):
            attr = func.id
        elif isinstance(func, ast.Attribute):
            attr = func.attr
        else:
            return ""
        if attr not in _UNWRAP_CALLS:
            return ""
        expr = expr.args[0]
    if isinstance(expr, ast.Attribute):
        return expr.attr
    if isinstance(expr, ast.Subscript):
        return _iter_item_name(expr.value)
    if isinstance(expr, ast.Name):
        return expr.id
    return ""


def _humanize_item(name: str) -> str:
    """``chat_sessions`` -> ``chat session``; ``get_items`` -> ``item``."""
    words = re.sub(r"[_\-]+", " ", name).strip()
    for prefix in _ITEM_PREFIXES:
        if words.startswith(prefix):
            words = words[len(prefix):]
            break
    words = words.rstrip("s") if words.endswith("s") and not words.endswith("ss") else words
    return re.sub(r"\s+", " ", words).strip()


def _for_item_hint(stmt: ast.For | ast.AsyncFor) -> str:
    """Singular item noun for guards nested inside this loop, if evident."""
    name = _iter_item_name(stmt.iter)
    if not name or name in {"self", "cls"}:
        return ""
    hint = _humanize_item(name)
    return hint if len(hint) >= 3 else ""


def analyze_module_regions(source: str, *, file_path: str = "") -> ModuleRegions | None:
    """Partition a module's top-level calls into startup and feature regions.

    Returns ``None`` when the source cannot be parsed or contains no
    interactive guards — callers should fall back to a single flow.
    """
    try:
        tree = ast.parse(source, filename=file_path or "<module>")
    except (SyntaxError, ValueError):
        return None

    st_aliases, widget_names, widget_vars, widget_labels, widget_kinds = (
        _collect_widget_assignments(tree)
    )

    all_module_lines = {
        int(getattr(node, "lineno", 0))
        for node in _iter_module_calls(tree)
        if getattr(node, "lineno", 0)
    }

    # Collect candidate guard Ifs: interactive widget tests or __main__.
    # ``parent`` links a nested guard to the enclosing guard so page-level
    # regions can be split into per-action sub-regions.  elif/else branches
    # keep the OUTER parent — they are alternatives, not children.
    # (node, kind, label, line, parent_idx, widget_attr, loop_item_hint)
    guards: list[tuple[ast.If, str, str, int, int, str, str]] = []

    def _visit_top(
        stmts: Iterable[ast.stmt], parent: int = -1, loop_hint: str = ""
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                idx = -1
                is_guard = False
                if _is_main_guard(stmt.test):
                    guards.append(
                        (
                            stmt, "main", "script entry point",
                            stmt.lineno, parent, "", loop_hint,
                        )
                    )
                    idx = len(guards) - 1
                    is_guard = True
                elif _guard_test_is_interactive(
                    stmt.test,
                    st_aliases=st_aliases,
                    widget_names=widget_names,
                    widget_vars=widget_vars,
                ):
                    label = _guard_label(stmt.test, widget_labels)
                    widget = _guard_widget(stmt.test, widget_kinds)
                    guards.append(
                        (stmt, "feature", label, stmt.lineno, parent, widget, loop_hint)
                    )
                    idx = len(guards) - 1
                    is_guard = True
                elif parent >= 0 and _is_session_state_guard(
                    stmt.test, st_aliases
                ):
                    # Nested stored-state condition (e.g. an unanswered chat
                    # message waiting for a reply).  Top-level occurrences
                    # are session init, not user actions, so require nesting.
                    guards.append(
                        (
                            stmt,
                            "feature",
                            "State-triggered action",
                            stmt.lineno,
                            parent,
                            "session_state",
                            loop_hint,
                        )
                    )
                    idx = len(guards) - 1
                    is_guard = True
                if is_guard:
                    _visit_top(stmt.body, idx, loop_hint)
                    _visit_top(stmt.orelse, parent, loop_hint)
                else:
                    _visit_top(stmt.body, parent, loop_hint)
                    _visit_top(stmt.orelse, parent, loop_hint)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                hint = _for_item_hint(stmt) or loop_hint
                for attr in ("body", "orelse"):
                    child = getattr(stmt, attr, None)
                    if isinstance(child, list):
                        _visit_top(child, parent, hint)
            elif isinstance(stmt, (ast.With, ast.AsyncWith, ast.Try, ast.While)):
                for attr in ("body", "orelse", "finalbody"):
                    child = getattr(stmt, attr, None)
                    if isinstance(child, list):
                        _visit_top(child, parent, loop_hint)
                for handler in getattr(stmt, "handlers", ()):
                    if isinstance(handler, ast.ExceptHandler):
                        _visit_top(handler.body, parent, loop_hint)

    _visit_top(tree.body)

    if not guards:
        return None

    # Compute each guard's body call lines, then assign every module call
    # line to the OUTERMOST guard containing it (smallest start line wins,
    # which also keeps elif branches distinct since their bodies are not
    # inside the first If's body).
    guard_lines: list[set[int]] = []
    for node, kind, label, line, _parent, _widget, _hint in guards:
        guard_lines.append(_body_call_lines(node.body))

    region_lines: dict[int, set[int]] = {i: set() for i in range(len(guards))}
    for call_line in all_module_lines:
        candidates = [
            i for i, lines in enumerate(guard_lines) if call_line in lines
        ]
        if not candidates:
            continue
        # Outermost = earliest source line among containing guards.
        winner = min(candidates, key=lambda i: guards[i][3])
        region_lines[winner].add(call_line)

    # Children map: guard index -> nested guard indices (any depth).
    children: dict[int, list[int]] = {}
    for j, (_n, _k, _l, _ln, parent, _w, _h) in enumerate(guards):
        if parent >= 0:
            children.setdefault(parent, []).append(j)

    def _descendants(idx: int) -> list[int]:
        out: list[int] = []
        stack = list(children.get(idx, ()))
        while stack:
            cur = stack.pop()
            out.append(cur)
            stack.extend(children.get(cur, ()))
        return out

    claimed: set[int] = set().union(*region_lines.values()) if region_lines else set()
    startup_lines = all_module_lines - claimed

    features: list[CodeRegion] = []
    for i, (node, kind, label, line, _parent, widget, hint) in enumerate(guards):
        lines = set(region_lines[i])
        if not lines:
            continue
        if kind == "main":
            # The __main__ guard is the script's real entry — represent it as
            # a region so callers can seed the flow inside the guard only.
            features.append(
                CodeRegion(
                    kind="main",
                    title="Script entry point",
                    detail="Code inside the `if __name__ == '__main__'` block.",
                    call_lines=frozenset(lines),
                    line_number=line,
                )
            )
            continue

        is_page = _is_page_selector(node.test)
        item_hint = "" if label or is_page else hint

        # Split nested interactive guards into action sub-regions: opening
        # a page is not the same as clicking its button/uploading a file.
        # Each call line goes to the INNERMOST nested guard containing it.
        desc = [
            j for j in _descendants(i) if guards[j][1] == "feature"
        ]
        action_lines: dict[int, set[int]] = {j: set() for j in desc}
        for call_line in lines:
            containers = [
                j for j in desc if call_line in guard_lines[j]
            ]
            if containers:
                # Innermost guard has the largest source line number.
                winner = max(containers, key=lambda j: guards[j][3])
                action_lines[winner].add(call_line)
        nested_claimed = set().union(*action_lines.values()) if action_lines else set()
        page_lines = lines - nested_claimed

        if page_lines:
            features.append(
                CodeRegion(
                    kind="feature",
                    title=label or (f"Select {item_hint}" if item_hint else "Interactive action"),
                    is_page=is_page,
                    widget=widget,
                    item_hint=item_hint,
                    detail=(
                        "Runs when the user triggers this control in the "
                        "interface (evidenced by the surrounding condition)."
                    ),
                    call_lines=frozenset(page_lines),
                    line_number=line,
                )
            )
        for j in desc:
            j_lines = action_lines.get(j)
            if not j_lines:
                continue
            j_node, _jk, j_label, j_line, _jp, j_widget, j_hint = guards[j]
            j_is_page = _is_page_selector(j_node.test)
            j_item_hint = "" if j_label or j_is_page else j_hint
            features.append(
                CodeRegion(
                    kind="action",
                    title=(
                        j_label
                        or (f"Select {j_item_hint}" if j_item_hint else "Interactive action")
                    ),
                    parent=label or (f"Select {item_hint}" if item_hint else "Interactive action"),
                    is_page=j_is_page,
                    widget=j_widget,
                    item_hint=j_item_hint,
                    detail=(
                        "Runs when the user triggers this control inside "
                        "the page (evidenced by the surrounding condition)."
                    ),
                    call_lines=frozenset(j_lines),
                    line_number=j_line,
                )
            )

    # Merge regions that share a title within the same parent — the same
    # page/option may be rendered by several `if page == "X"` blocks
    # (e.g. sidebar + main), and the same button label may appear twice.
    merged: dict[tuple[str, str, str], CodeRegion] = {}
    order: list[tuple[str, str, str]] = []
    for region in features:
        key = (
            region.parent.strip().lower(),
            region.title.strip().lower(),
            region.widget,
        )
        existing = merged.get(key)
        if existing is None:
            merged[key] = region
            order.append(key)
        else:
            merged[key] = CodeRegion(
                kind=existing.kind if existing.kind == region.kind else "feature",
                title=existing.title,
                detail=existing.detail,
                call_lines=existing.call_lines | region.call_lines,
                line_number=min(existing.line_number, region.line_number),
                is_page=existing.is_page or region.is_page,
                widget=existing.widget or region.widget,
                parent=existing.parent or region.parent,
                item_hint=existing.item_hint or region.item_hint,
            )
    features = [merged[key] for key in order]
    features.sort(key=lambda r: r.line_number)
    if len(features) > _MAX_FEATURE_REGIONS:
        features = features[:_MAX_FEATURE_REGIONS]

    return ModuleRegions(
        features=tuple(features),
        startup_lines=frozenset(startup_lines),
        has_main_guard=any(g[1] == "main" for g in guards),
    )


# ---------------------------------------------------------------------------
# Source index: docstrings + conditional branch labels
# ---------------------------------------------------------------------------


def _iter_functions_with_scope(
    body: Iterable[ast.stmt], class_name: str | None = None
) -> Iterable[tuple[ast.AST, str, str | None]]:
    """Yield (node, qname, class_name) mirroring the call graph's naming."""
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qname = f"{class_name}.{stmt.name}" if class_name else stmt.name
            yield stmt, qname, class_name
        elif isinstance(stmt, ast.ClassDef):
            for sub in stmt.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield sub, f"{stmt.name}.{sub.name}", stmt.name
        else:
            # Nested functions keep their bare name (matches call graph).
            for node in ast.walk(stmt):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield node, node.name, class_name


class SourceIndex:
    """Lazy per-file AST access: docstrings and branch evidence.

    Parses each repository file at most once.  All lookups are keyed by the
    same ``(file_path, qualified_name)`` convention the call graph uses.
    """

    def __init__(self, repo_root: Path | str) -> None:
        self._root = Path(repo_root)
        self._trees: dict[str, ast.Module | None] = {}
        self._docstrings: dict[str, dict[str, str]] = {}
        self._bindings: dict[str, dict[str, str]] = {}

    def _tree(self, file_path: str) -> ast.Module | None:
        if file_path in self._trees:
            return self._trees[file_path]
        tree: ast.Module | None = None
        try:
            source = (self._root / file_path).read_text(encoding="utf-8")
            tree = ast.parse(source, filename=file_path)
        except (OSError, SyntaxError, ValueError, UnicodeDecodeError):
            tree = None
        self._trees[file_path] = tree
        return tree

    def docstring(self, file_path: str, qualified_name: str) -> str:
        """First usable docstring for a function or module pseudo-node."""
        if qualified_name == _MODULE_QNAME:
            tree = self._tree(file_path)
            if tree is None:
                return ""
            return ast.get_docstring(tree, clean=True) or ""
        if file_path not in self._docstrings:
            self._docstrings[file_path] = self._build_docstring_map(file_path)
        return self._docstrings[file_path].get(qualified_name, "")

    def instance_bindings(
        self, file_path: str, import_roots: Mapping[str, str]
    ) -> dict[str, str]:
        """Map local variable names to the module that constructed them.

        ``client = Groq(...)`` binds ``client`` to ``"groq"`` so later calls
        like ``client.audio.transcriptions.create(...)`` can be attributed
        to the real service module instead of looking like unknown locals.
        Only ``Name = Call(...)`` assignments are tracked; ``self.x = ...``
        attribute bindings are intentionally ignored (ambiguous scope).
        """
        cached = self._bindings.get(file_path)
        if cached is not None:
            return cached
        bindings: dict[str, str] = {}
        tree = self._tree(file_path)
        if tree is not None:
            for node in ast.walk(tree):
                value: ast.expr | None = None
                targets: list[ast.expr] = []
                if isinstance(node, ast.Assign):
                    targets = list(node.targets)
                    value = node.value
                elif isinstance(node, ast.AnnAssign):
                    targets = [node.target]
                    value = node.value
                if value is None or not isinstance(value, ast.Call):
                    continue
                module = _constructor_module(value.func, import_roots)
                if not module:
                    continue
                for target in targets:
                    if isinstance(target, ast.Name) and target.id not in bindings:
                        bindings[target.id] = module
        self._bindings[file_path] = bindings
        return bindings

    def _build_docstring_map(self, file_path: str) -> dict[str, str]:
        tree = self._tree(file_path)
        if tree is None:
            return {}
        mapping: dict[str, str] = {}
        for node, qname, _cls in _iter_functions_with_scope(tree.body):
            doc = ast.get_docstring(node, clean=True)
            if doc and qname not in mapping:
                mapping[qname] = doc
        return mapping

    def conditional_labels(
        self,
        file_path: str,
        qualified_name: str,
        target_lines: Mapping[str, list[int]],
    ) -> dict[str, str]:
        """Branch labels for call lines that sit in real decision branches.

        ``target_lines`` maps an opaque target key (e.g. a callee node id)
        to the caller-side line numbers of the calls to it.  Returns a
        subset of those keys with labels like ``"when <condition>"``,
        ``"otherwise"``, or ``"on error"`` — only when the call sites are
        actually inside ``if``/``elif``/``else``/``except`` regions of the
        caller's own body.  Sequential calls get no label.
        """
        tree = self._tree(file_path)
        if tree is None or not target_lines:
            return {}

        # Locate the caller's body: the function matching qualified_name,
        # or the module top level for the <module> pseudo-node.
        if qualified_name == _MODULE_QNAME:
            body: list[ast.stmt] = list(tree.body)
        else:
            body = []
            for node, qname, _cls in _iter_functions_with_scope(tree.body):
                if qname == qualified_name:
                    body = list(node.body)  # type: ignore[attr-defined]
                    break
            if not body:
                return {}

        # Walk the body tracking alternative-branch context per line.
        line_label: dict[int, str] = {}

        def _label_for_test(test: ast.expr) -> str:
            constants = _string_constants(test)
            if constants:
                return f"when {_clean_label(constants[0])}"
            try:
                text = ast.unparse(test)
            except Exception:
                text = ""
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) > 48:
                text = text[:47].rstrip() + "…"
            return f"when {text}" if text else "when a condition is met"

        def _walk_calls(node: ast.AST) -> Iterable[ast.Call]:
            """Call nodes under ``node`` excluding nested scopes and
            nested ``if``/``try`` statements (handled by recursion)."""
            for child in ast.iter_child_nodes(node):
                if isinstance(
                    child,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                        ast.ClassDef,
                        ast.Lambda,
                        ast.If,
                        ast.Try,
                    ),
                ):
                    continue
                if isinstance(child, ast.Call):
                    yield child
                yield from _walk_calls(child)

        def _record(stmt: ast.stmt, branch: str) -> None:
            if not branch:
                return
            for call in _walk_calls(stmt):
                line = int(getattr(call, "lineno", 0))
                if line and line not in line_label:
                    line_label[line] = branch

        def _visit_stmt(stmt: ast.stmt, branch: str) -> None:
            if isinstance(stmt, ast.If):
                _visit_stmts(stmt.body, _label_for_test(stmt.test))
                _visit_stmts(stmt.orelse, "otherwise")
                return
            if isinstance(stmt, ast.Try):
                _visit_stmts(stmt.body, branch)
                for handler in stmt.handlers:
                    _visit_stmts(handler.body, "on error")
                _visit_stmts(stmt.orelse, branch)
                _visit_stmts(stmt.finalbody, branch)
                return
            _record(stmt, branch)
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.stmt):
                    _visit_stmt(child, branch)

        def _visit_stmts(stmts: Iterable[ast.stmt], branch: str) -> None:
            for stmt in stmts:
                _visit_stmt(stmt, branch)

        _visit_stmts(body, "")

        result: dict[str, str] = {}
        for target, lines in target_lines.items():
            labels = {
                line_label.get(line)
                for line in lines
                if line in line_label
            }
            labels.discard(None)
            if len(labels) == 1:
                result[target] = next(iter(labels))
            elif labels:
                # Mixed evidence — prefer a condition label over 'otherwise'.
                cond = next((l for l in labels if l.startswith("when")), None)
                result[target] = cond or sorted(labels)[0]
        return result


def _constructor_module(
    func: ast.expr, import_roots: Mapping[str, str]
) -> str:
    """Dotted module a call constructs, via import roots.

    ``Groq(...)`` -> ``"groq"``; ``httpx.AsyncClient(...)`` -> ``"httpx"``.
    Returns "" when the callee is not an imported name/attribute.
    """
    if isinstance(func, ast.Name):
        return import_roots.get(func.id, "")
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return import_roots.get(func.value.id, "")
    return ""


def docstring_first_sentence(docstring: str, *, limit: int = 200) -> str:
    """First sentence/line of a docstring, cleaned for display."""
    if not docstring:
        return ""
    text = docstring.strip()
    # Prefer the summary line; docstrings often put it first.
    first_para = text.split("\n\n", 1)[0]
    first_line = first_para.strip().splitlines()[0] if first_para.strip() else ""
    candidate = first_line or first_para
    candidate = re.sub(r"\s+", " ", candidate).strip()
    # Cut at the first sentence end if the line is long.
    match = re.search(r"[.!?](\s|$)", candidate)
    if match and match.start() < len(candidate) - 1:
        candidate = candidate[: match.start() + 1]
    candidate = candidate.replace("`", "")
    if len(candidate) > limit:
        candidate = candidate[: limit - 1].rstrip() + "…"
    return candidate
