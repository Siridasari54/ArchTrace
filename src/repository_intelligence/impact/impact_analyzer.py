"""Static change impact analysis, breaking-change detection, and risk scoring."""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import networkx as nx

from repository_intelligence.analysis.ast_parser import PythonASTParser
from repository_intelligence.analysis.dependency_graph import FileDependencyGraphBuilder
from repository_intelligence.analysis.reference_finder import ReferenceFinder
from repository_intelligence.core.models import (
    FunctionCallRelation,
    FunctionInfo,
    RepositoryAnalysisResult,
)
from repository_intelligence.impact.models import (
    AffectedFileItem,
    CallerCompatibilityWarning,
    ChangedFunctionInfo,
    GitDiffEntry,
    RiskAssessment,
    SignatureChange,
    TestRecommendation,
)


@dataclass(frozen=True, slots=True)
class _ParsedParam:
    name: str
    kind: str  # "posonly", "positional", "vararg", "kwonly", "kwarg"
    has_default: bool


def _parse_parameter_specs(params: tuple[str, ...]) -> list[_ParsedParam]:
    """Parse formatted parameter strings using Python's own AST parser."""
    if not params:
        return []
    stub = f"def _stub({', '.join(params)}): pass"
    try:
        tree = ast.parse(stub)
        fn = tree.body[0]
        if not isinstance(fn, ast.FunctionDef):
            return []
    except SyntaxError:
        return []

    args = fn.args
    parsed: list[_ParsedParam] = []

    positional = list(args.posonlyargs) + list(args.args)
    defaults = list(args.defaults)
    no_default_count = len(positional) - len(defaults)
    posonly_count = len(args.posonlyargs)

    for idx, arg in enumerate(positional):
        kind = "posonly" if idx < posonly_count else "positional"
        parsed.append(
            _ParsedParam(
                name=arg.arg,
                kind=kind,
                has_default=idx >= no_default_count,
            )
        )

    if args.vararg is not None:
        parsed.append(
            _ParsedParam(name=args.vararg.arg, kind="vararg", has_default=True)
        )

    for kw_arg, kw_default in zip(args.kwonlyargs, args.kw_defaults):
        parsed.append(
            _ParsedParam(
                name=kw_arg.arg,
                kind="kwonly",
                has_default=kw_default is not None,
            )
        )

    if args.kwarg is not None:
        parsed.append(
            _ParsedParam(name=args.kwarg.arg, kind="kwarg", has_default=True)
        )

    return parsed


def compare_function_signatures(
    old_params: tuple[str, ...],
    new_params: tuple[str, ...],
) -> list[SignatureChange]:
    """Compare old and new function parameters and classify potential breaking changes."""
    old_specs = _parse_parameter_specs(old_params)
    new_specs = _parse_parameter_specs(new_params)

    old_by_name = {p.name: p for p in old_specs}
    new_by_name = {p.name: p for p in new_specs}

    removed = [p for p in old_specs if p.name not in new_by_name]
    added = [p for p in new_specs if p.name not in old_by_name]
    has_kwargs = any(p.kind == "kwarg" for p in new_specs)

    changes: list[SignatureChange] = []

    # Detect likely positional renames when parameter count matches or single swap
    renamed_old: set[str] = set()
    renamed_new: set[str] = set()
    if len(old_specs) == len(new_specs):
        for old_p, new_p in zip(old_specs, new_specs):
            if (
                old_p.name != new_p.name
                and old_p.name not in new_by_name
                and new_p.name not in old_by_name
                and old_p.kind == new_p.kind
            ):
                renamed_old.add(old_p.name)
                renamed_new.add(new_p.name)
                changes.append(
                    SignatureChange(
                        change_kind="renamed_parameter",
                        detail=f"Parameter '{old_p.name}' renamed to '{new_p.name}'.",
                        is_breaking=old_p.kind in ("positional", "kwonly"),
                    )
                )

    for p in removed:
        if p.name in renamed_old:
            continue
        changes.append(
            SignatureChange(
                change_kind="removed_parameter",
                detail=f"Removed {p.kind} parameter '{p.name}'.",
                is_breaking=not has_kwargs,
            )
        )

    for p in added:
        if p.name in renamed_new:
            continue
        if not p.has_default and p.kind not in ("vararg", "kwarg"):
            changes.append(
                SignatureChange(
                    change_kind="added_required_parameter",
                    detail=f"Added required {p.kind} parameter '{p.name}'.",
                    is_breaking=True,
                )
            )
        else:
            changes.append(
                SignatureChange(
                    change_kind="added_optional_parameter",
                    detail=f"Added optional {p.kind} parameter '{p.name}'.",
                    is_breaking=False,
                )
            )

    for name, old_p in old_by_name.items():
        if name not in new_by_name:
            continue
        new_p = new_by_name[name]
        if old_p.kind != new_p.kind:
            changes.append(
                SignatureChange(
                    change_kind="parameter_kind_changed",
                    detail=(
                        f"Parameter '{name}' changed from {old_p.kind} to {new_p.kind}."
                    ),
                    is_breaking=True,
                )
            )
        if old_p.has_default and not new_p.has_default:
            changes.append(
                SignatureChange(
                    change_kind="parameter_became_required",
                    detail=f"Optional parameter '{name}' became required.",
                    is_breaking=True,
                )
            )
        elif not old_p.has_default and new_p.has_default:
            changes.append(
                SignatureChange(
                    change_kind="parameter_became_optional",
                    detail=f"Required parameter '{name}' gained a default value.",
                    is_breaking=False,
                )
            )

    return changes


def _extract_function_map(
    source: str | None,
    *,
    file_path: str,
    parser: PythonASTParser,
) -> dict[str, tuple[FunctionInfo, str, str]]:
    """Map qualified function/method names to (FunctionInfo, AST dump, raw args)."""
    if not source or not source.strip():
        return {}
    parsed = parser.parse_source(source, file_path=file_path)
    if parsed.syntax_error is not None:
        return {}

    try:
        tree = ast.parse(source, filename=file_path)
    except (SyntaxError, ValueError):
        return {}

    ast_dumps: dict[str, str] = {}
    raw_args: dict[str, str] = {}

    def _walk_stmts(stmts: list[ast.stmt], class_name: str | None = None) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qname = f"{class_name}.{stmt.name}" if class_name else stmt.name
                ast_dumps[qname] = ast.dump(stmt, include_attributes=False)
                raw_args[qname] = ast.unparse(stmt.args)
                if class_name is None:
                    _walk_stmts(stmt.body, None)
            elif isinstance(stmt, ast.ClassDef) and class_name is None:
                _walk_stmts(stmt.body, stmt.name)
            elif class_name is None:
                for attr in ("body", "orelse", "finalbody"):
                    child = getattr(stmt, attr, None)
                    if isinstance(child, list):
                        _walk_stmts(child, None)
                for handler in getattr(stmt, "handlers", None) or ():
                    if isinstance(handler, ast.ExceptHandler):
                        _walk_stmts(handler.body, None)
                for case in getattr(stmt, "cases", None) or ():
                    if isinstance(getattr(case, "body", None), list):
                        _walk_stmts(case.body, None)

    _walk_stmts(tree.body)

    result: dict[str, tuple[FunctionInfo, str, str]] = {}
    for fn in parsed.functions:
        result[fn.name] = (fn, ast_dumps.get(fn.name, ""), raw_args.get(fn.name, ""))
    for cls in parsed.classes:
        for method in cls.methods:
            qname = f"{cls.name}.{method.name}"
            result[qname] = (method, ast_dumps.get(qname, ""), raw_args.get(qname, ""))
    return result


def detect_changed_functions(
    entries: tuple[GitDiffEntry, ...],
    *,
    parser: PythonASTParser | None = None,
) -> list[ChangedFunctionInfo]:
    """Identify added, removed, and modified functions/methods across changed files."""
    ast_parser = parser or PythonASTParser()
    changed: list[ChangedFunctionInfo] = []

    for entry in entries:
        old_map = _extract_function_map(
            entry.old_content, file_path=entry.file_path, parser=ast_parser
        )
        new_map = _extract_function_map(
            entry.new_content, file_path=entry.file_path, parser=ast_parser
        )

        all_qnames = sorted(set(old_map) | set(new_map))
        for qname in all_qnames:
            old_item = old_map.get(qname)
            new_item = new_map.get(qname)

            if old_item is None and new_item is not None:
                fn, _, _ = new_item
                changed.append(
                    ChangedFunctionInfo(
                        name=fn.name,
                        qualified_name=qname,
                        file_path=entry.file_path,
                        change_type="added",
                        new_start_line=fn.start_line,
                        new_parameters=fn.parameters,
                    )
                )
            elif old_item is not None and new_item is None:
                fn, _, _ = old_item
                changed.append(
                    ChangedFunctionInfo(
                        name=fn.name,
                        qualified_name=qname,
                        file_path=entry.file_path,
                        change_type="removed",
                        old_start_line=fn.start_line,
                        old_parameters=fn.parameters,
                        signature_changes=(
                            SignatureChange(
                                change_kind="removed_function",
                                detail=f"Function '{qname}' was removed.",
                                is_breaking=True,
                            ),
                        ),
                    )
                )
            elif old_item is not None and new_item is not None:
                old_fn, old_dump, old_raw_args = old_item
                new_fn, new_dump, new_raw_args = new_item
                if old_dump == new_dump and old_fn.parameters == new_fn.parameters:
                    continue
                old_sig_input = (old_raw_args,) if old_raw_args else old_fn.parameters
                new_sig_input = (new_raw_args,) if new_raw_args else new_fn.parameters
                sig_changes = tuple(
                    compare_function_signatures(old_sig_input, new_sig_input)
                )
                changed.append(
                    ChangedFunctionInfo(
                        name=new_fn.name,
                        qualified_name=qname,
                        file_path=entry.file_path,
                        change_type="modified",
                        old_start_line=old_fn.start_line,
                        new_start_line=new_fn.start_line,
                        old_parameters=old_fn.parameters,
                        new_parameters=new_fn.parameters,
                        signature_changes=sig_changes,
                    )
                )

    return changed


def check_caller_compatibility(
    changed_functions: list[ChangedFunctionInfo],
    direct_callers_by_fn: dict[str, list[FunctionCallRelation]],
    sources_by_file: dict[str, str],
) -> list[CallerCompatibilityWarning]:
    """Check existing AST call sites for argument incompatibilities with new signatures."""
    warnings: list[CallerCompatibilityWarning] = []
    for chg in changed_functions:
        if chg.change_type == "added":
            continue
        node_id = f"{chg.file_path}::{chg.qualified_name}"
        callers = direct_callers_by_fn.get(node_id, [])
        if not callers:
            continue

        if chg.change_type == "removed":
            for caller in callers:
                warnings.append(
                    CallerCompatibilityWarning(
                        caller_id=caller.function_id,
                        caller_file=caller.file_path,
                        call_line=caller.call_line,
                        callee_name=chg.qualified_name,
                        reason=f"Calls removed function '{chg.qualified_name}'.",
                    )
                )
            continue

        if not any(sc.is_breaking for sc in chg.signature_changes):
            continue

        new_specs = _parse_parameter_specs(chg.new_parameters)
        # Exclude implicit 'self'/'cls' if method
        effective_specs = (
            new_specs[1:]
            if "." in chg.qualified_name
            and new_specs
            and new_specs[0].name in ("self", "cls")
            else new_specs
        )
        has_vararg = any(p.kind == "vararg" for p in effective_specs)
        has_kwarg = any(p.kind == "kwarg" for p in effective_specs)
        min_pos = sum(
            1
            for p in effective_specs
            if p.kind in ("posonly", "positional") and not p.has_default
        )
        max_pos = sum(
            1 for p in effective_specs if p.kind in ("posonly", "positional")
        )
        allowed_kw = {
            p.name
            for p in effective_specs
            if p.kind in ("positional", "kwonly")
        }
        required_kwonly = {
            p.name
            for p in effective_specs
            if p.kind == "kwonly" and not p.has_default
        }

        for caller in callers:
            source = sources_by_file.get(caller.caller_file if hasattr(caller, "caller_file") else caller.file_path, "")
            call_node = _find_call_node_at_line(source, caller.call_line, chg.name)
            if call_node is None:
                warnings.append(
                    CallerCompatibilityWarning(
                        caller_id=caller.function_id,
                        caller_file=caller.file_path,
                        call_line=caller.call_line,
                        callee_name=chg.qualified_name,
                        reason="Signature has breaking changes; verify caller arguments.",
                        verified=False,
                    )
                )
                continue

            if any(isinstance(a, ast.Starred) for a in call_node.args) or any(
                kw.arg is None for kw in call_node.keywords
            ):
                warnings.append(
                    CallerCompatibilityWarning(
                        caller_id=caller.function_id,
                        caller_file=caller.file_path,
                        call_line=caller.call_line,
                        callee_name=chg.qualified_name,
                        reason="Uses *args/**kwargs unpacking; verify updated signature.",
                        verified=False,
                    )
                )
                continue

            pos_args_count = len(call_node.args)
            kw_names = {kw.arg for kw in call_node.keywords if kw.arg is not None}

            if not has_kwarg:
                unknown_kws = sorted(kw_names - allowed_kw)
                if unknown_kws:
                    warnings.append(
                        CallerCompatibilityWarning(
                            caller_id=caller.function_id,
                            caller_file=caller.file_path,
                            call_line=caller.call_line,
                            callee_name=chg.qualified_name,
                            reason=(
                                f"Passes removed/unknown keyword argument(s): "
                                f"{', '.join(unknown_kws)}."
                            ),
                        )
                    )
                    continue

            missing_kwonly = sorted(required_kwonly - kw_names)
            if missing_kwonly:
                warnings.append(
                    CallerCompatibilityWarning(
                        caller_id=caller.function_id,
                        caller_file=caller.file_path,
                        call_line=caller.call_line,
                        callee_name=chg.qualified_name,
                        reason=(
                            f"Missing required keyword-only argument(s): "
                            f"{', '.join(missing_kwonly)}."
                        ),
                    )
                )
                continue

            if not has_vararg and pos_args_count > max_pos:
                warnings.append(
                    CallerCompatibilityWarning(
                        caller_id=caller.function_id,
                        caller_file=caller.file_path,
                        call_line=caller.call_line,
                        callee_name=chg.qualified_name,
                        reason=(
                            f"Passes {pos_args_count} positional args, "
                            f"exceeding new max of {max_pos}."
                        ),
                    )
                )
                continue

            # Check if enough positional + keyword args cover required positional params
            positional_param_names = [
                p.name
                for p in effective_specs
                if p.kind in ("posonly", "positional")
            ]
            covered_pos = pos_args_count + len(
                kw_names & set(positional_param_names[pos_args_count:])
            )
            if not has_vararg and covered_pos < min_pos:
                warnings.append(
                    CallerCompatibilityWarning(
                        caller_id=caller.function_id,
                        caller_file=caller.file_path,
                        call_line=caller.call_line,
                        callee_name=chg.qualified_name,
                        reason=(
                            f"Provides {covered_pos} positional/named args, "
                            f"fewer than {min_pos} required."
                        ),
                    )
                )

    return warnings


def _find_call_node_at_line(
    source: str, line_number: int, target_name: str
) -> ast.Call | None:
    if not source.strip():
        return None
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node, "lineno", None) == line_number:
            if isinstance(node.func, ast.Name) and node.func.id == target_name:
                return node
            if isinstance(node.func, ast.Attribute) and node.func.attr == target_name:
                return node
    return None


def is_test_file(file_path: str) -> bool:
    """Return True if a file path follows common pytest test file conventions."""
    pure = PurePosixPath(file_path)
    return (
        pure.name.startswith("test_")
        or pure.name.endswith("_test.py")
        or "tests" in pure.parts
    )


def identify_affected_files_and_tests(
    *,
    changed_files: tuple[str, ...],
    changed_functions: list[ChangedFunctionInfo],
    direct_callers: list[FunctionCallRelation],
    indirect_callers: list[FunctionCallRelation],
    file_graph: nx.DiGraph,
    analysis: RepositoryAnalysisResult,
    sources_by_file: dict[str, str],
) -> tuple[list[AffectedFileItem], list[TestRecommendation]]:
    """Classify direct/indirect affected files and evidence-backed test recommendations."""
    changed_set = set(changed_files)
    direct_reasons: dict[str, list[str]] = defaultdict(list)
    indirect_reasons: dict[str, list[str]] = defaultdict(list)

    for caller in direct_callers:
        if caller.file_path not in changed_set:
            direct_reasons[caller.file_path].append(
                f"Directly calls changed symbol via '{caller.name}' (line {caller.call_line})."
            )

    for caller in indirect_callers:
        if caller.file_path not in changed_set and caller.file_path not in direct_reasons:
            indirect_reasons[caller.file_path].append(
                f"Indirectly calls affected flow via '{caller.name}' (line {caller.call_line})."
            )

    for changed_file in changed_files:
        deps = FileDependencyGraphBuilder.get_file_dependencies(file_graph, changed_file)
        for importer in deps.imported_by:
            if importer not in changed_set:
                direct_reasons[importer].append(f"Directly imports '{changed_file}'.")
        for transitive in FileDependencyGraphBuilder.get_transitive_dependents(
            file_graph, changed_file
        ):
            if transitive not in changed_set and transitive not in direct_reasons:
                indirect_reasons[transitive].append(
                    f"Transitively depends on '{changed_file}'."
                )

    affected: list[AffectedFileItem] = []
    for path in sorted(direct_reasons):
        affected.append(
            AffectedFileItem(
                file_path=path,
                impact_level="direct",
                reasons=tuple(dict.fromkeys(direct_reasons[path])),
            )
        )
    for path in sorted(indirect_reasons):
        affected.append(
            AffectedFileItem(
                file_path=path,
                impact_level="indirect",
                reasons=tuple(dict.fromkeys(indirect_reasons[path])),
            )
        )

    # Evidence-backed test recommendations
    ref_finder = ReferenceFinder()
    changed_symbol_names = sorted({chg.name for chg in changed_functions})
    test_reasons: dict[str, list[str]] = defaultdict(list)

    for item in affected:
        if is_test_file(item.file_path):
            test_reasons[item.file_path].extend(item.reasons)

    for changed_file in changed_files:
        if is_test_file(changed_file):
            test_reasons[changed_file].append("Test file itself was modified.")

    for parsed in analysis.files:
        if not is_test_file(parsed.file_path):
            continue
        source = sources_by_file.get(parsed.file_path, "")
        for sym in changed_symbol_names:
            refs = ref_finder.find_references_in_source(
                source, symbol_name=sym, file_path=parsed.file_path
            )
            if refs:
                lines = ", ".join(str(r.line_number) for r in refs[:3])
                test_reasons[parsed.file_path].append(
                    f"References changed symbol '{sym}' (line(s) {lines})."
                )

    test_files_sorted = sorted(test_reasons)
    cmd = f"pytest {' '.join(test_files_sorted)}" if test_files_sorted else ""
    recommendations = [
        TestRecommendation(
            test_file=test_file,
            reasons=tuple(dict.fromkeys(test_reasons[test_file])),
            suggested_command=cmd,
        )
        for test_file in test_files_sorted
    ]
    return affected, recommendations


def assess_change_risk(
    *,
    changed_functions: list[ChangedFunctionInfo],
    direct_callers: list[FunctionCallRelation],
    indirect_callers: list[FunctionCallRelation],
    breaking_changes: list[str],
    recommended_tests: list[TestRecommendation],
) -> RiskAssessment:
    """Compute an explainable rule-based risk score (0-100) from static evidence."""
    score = 0
    reasons: list[str] = []

    direct_count = len(direct_callers)
    if direct_count > 0:
        pts = min(30, direct_count * 10)
        score += pts
        reasons.append(f"+{pts}: {direct_count} direct caller(s) reference changed code.")

    indirect_count = len(indirect_callers)
    if indirect_count > 0:
        pts = min(20, indirect_count * 5)
        score += pts
        reasons.append(
            f"+{pts}: {indirect_count} indirect caller/dependent(s) in call graph."
        )

    public_sig_changes = [
        chg
        for chg in changed_functions
        if not chg.name.startswith("_") and chg.signature_changes
    ]
    if public_sig_changes:
        score += 15
        names = ", ".join(c.qualified_name for c in public_sig_changes[:3])
        reasons.append(f"+15: Public function signature changed ({names}).")

    if breaking_changes:
        score += 25
        reasons.append(
            f"+25: {len(breaking_changes)} potential breaking change(s) detected."
        )

    if not recommended_tests:
        score += 15
        reasons.append(
            "+15: No related pytest files found by static dependency or reference checks."
        )
    else:
        reasons.append(
            f"+0: {len(recommended_tests)} related test file(s) identified for verification."
        )

    score = min(100, score)
    if score >= 60:
        level = "High"
    elif score >= 30:
        level = "Medium"
    else:
        level = "Low"

    return RiskAssessment(
        score=score,
        level=level,
        reasons=tuple(reasons),
    )
