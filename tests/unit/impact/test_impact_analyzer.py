"""Unit tests for Phase 5 changed function detection, signatures, and risk scoring."""

from __future__ import annotations

from repository_intelligence.core.models import FunctionCallRelation
from repository_intelligence.impact.impact_analyzer import (
    assess_change_risk,
    check_caller_compatibility,
    compare_function_signatures,
    detect_changed_functions,
)
from repository_intelligence.impact.models import (
    ChangedFunctionInfo,
    GitDiffEntry,
    SignatureChange,
    TestRecommendation,
)


def test_detects_added_removed_and_modified_functions() -> None:
    old_code = (
        "def unchanged(x: int) -> int:\n"
        "    return x\n\n"
        "def calculate_salary(base: float, bonus: float = 0.0) -> float:\n"
        "    return base + bonus\n\n"
        "def legacy_helper() -> None:\n"
        "    pass\n"
    )
    new_code = (
        "def unchanged(x: int) -> int:\n"
        "    return x\n\n"
        "def calculate_salary(base: float, bonus: float, tax_rate: float) -> float:\n"
        "    return (base + bonus) * (1 - tax_rate)\n\n"
        "def format_payslip(amount: float) -> str:\n"
        "    return f'${amount:.2f}'\n"
    )
    changed = detect_changed_functions(
        (
            GitDiffEntry(
                file_path="payroll.py",
                status="modified",
                old_content=old_code,
                new_content=new_code,
            ),
        )
    )

    by_name = {c.name: c for c in changed}
    assert "unchanged" not in by_name
    assert by_name["calculate_salary"].change_type == "modified"
    assert by_name["legacy_helper"].change_type == "removed"
    assert by_name["format_payslip"].change_type == "added"

    sig_kinds = {s.change_kind for s in by_name["calculate_salary"].signature_changes}
    assert "parameter_became_required" in sig_kinds
    assert "added_required_parameter" in sig_kinds


def test_compare_function_signatures_detects_all_signature_change_kinds() -> None:
    # Added required, removed, optional->required
    changes = compare_function_signatures(
        ("user_id: int", "rate: float = 1.0", "legacy: str = ''"),
        ("user_id: int", "rate: float", "currency: str", "extra: bool = False"),
    )
    kinds = {c.change_kind: c.is_breaking for c in changes}
    assert kinds["removed_parameter"] is True
    assert kinds["parameter_became_required"] is True
    assert kinds["added_required_parameter"] is True
    assert kinds["added_optional_parameter"] is False

    # Parameter rename (matching parameter count)
    rename_changes = compare_function_signatures(
        ("user_id: int", "rate: float"),
        ("account_id: int", "rate: float"),
    )
    assert any(
        c.change_kind == "renamed_parameter" and c.is_breaking
        for c in rename_changes
    )

    # Non-breaking required->optional
    safe_changes = compare_function_signatures(
        ("amount: float",),
        ("amount: float = 0.0", "currency: str = 'USD'"),
    )
    assert all(not c.is_breaking for c in safe_changes)

    # Positional -> kwonly detection
    kind_changes = compare_function_signatures(
        ("a: int", "b: int"),
        ("a: int", "*", "b: int"),
    )
    assert any(
        c.change_kind == "parameter_kind_changed" and c.is_breaking
        for c in kind_changes
    )


def test_assess_change_risk_computes_explainable_score() -> None:
    high_risk = assess_change_risk(
        changed_functions=[
            ChangedFunctionInfo(
                name="calculate_salary",
                qualified_name="calculate_salary",
                file_path="payroll.py",
                change_type="modified",
                signature_changes=(
                    SignatureChange("added_required_parameter", "Added tax_rate", True),
                ),
            )
        ],
        direct_callers=[
            FunctionCallRelation("a::f1", "f1", "a.py", 1, 5),
            FunctionCallRelation("b::f2", "f2", "b.py", 1, 8),
        ],
        indirect_callers=[
            FunctionCallRelation("c::f3", "f3", "c.py", 1, 10),
        ],
        breaking_changes=["payroll.py::calculate_salary: Added required param"],
        recommended_tests=[],
    )
    assert high_risk.level == "High"
    assert high_risk.score >= 60
    assert any("direct caller" in reason for reason in high_risk.reasons)
    assert any("breaking change" in reason for reason in high_risk.reasons)
    assert "not a guaranteed prediction" in high_risk.disclaimer.lower()

    low_risk = assess_change_risk(
        changed_functions=[],
        direct_callers=[],
        indirect_callers=[],
        breaking_changes=[],
        recommended_tests=[
            TestRecommendation(
                test_file="tests/test_payroll.py",
                reasons=("References calculate_salary",),
                suggested_command="pytest tests/test_payroll.py",
            )
        ],
    )
    assert low_risk.level == "Low"
    assert low_risk.score == 0


def _breaking_change() -> ChangedFunctionInfo:
    return ChangedFunctionInfo(
        name="calculate",
        qualified_name="calculate",
        file_path="payroll.py",
        change_type="modified",
        new_parameters=("a: int", "b: int"),
        signature_changes=(
            SignatureChange("added_required_parameter", "Added b", True),
        ),
    )


def test_caller_warnings_marked_unverified_when_call_site_not_found() -> None:
    chg = _breaking_change()
    caller = FunctionCallRelation("app.py::main", "main", "app.py", 1, 3)
    sources = {"app.py": "def main():\n    pass\n"}

    warnings = check_caller_compatibility(
        [chg], {"payroll.py::calculate": [caller]}, sources
    )

    assert len(warnings) == 1
    assert warnings[0].verified is False


def test_caller_warnings_verified_when_arguments_mismatch() -> None:
    chg = _breaking_change()
    caller = FunctionCallRelation("app.py::main", "main", "app.py", 1, 2)
    sources = {"app.py": "def main():\n    calculate(1)\n"}

    warnings = check_caller_compatibility(
        [chg], {"payroll.py::calculate": [caller]}, sources
    )

    assert len(warnings) == 1
    assert warnings[0].verified is True
    assert "fewer than 2 required" in warnings[0].reason


def test_detects_nested_and_conditional_function_body_changes() -> None:
    old_code = (
        "if True:\n"
        "    def cond_fn(x: int) -> int:\n"
        "        return x + 1\n"
    )
    new_code = (
        "if True:\n"
        "    def cond_fn(x: int) -> int:\n"
        "        return x + 2\n"
    )
    changed = detect_changed_functions(
        (
            GitDiffEntry(
                file_path="mod.py",
                status="modified",
                old_content=old_code,
                new_content=new_code,
            ),
        )
    )
    assert [c.qualified_name for c in changed] == ["cond_fn"]
    assert changed[0].change_type == "modified"


def test_parse_unified_diff_applies_in_memory_without_modifying_repo(tmp_path) -> None:
    from repository_intelligence.impact.git_diff import parse_unified_diff

    repo = tmp_path / "repo"
    repo.mkdir()
    src_file = repo / "calc.py"
    original = "def add(a: int, b: int) -> int:\n    return a + b\n"
    src_file.write_text(original, encoding="utf-8")

    diff_text = (
        "diff --git a/calc.py b/calc.py\n"
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-def add(a: int, b: int) -> int:\n"
        "+def add(a: int, b: int, c: int) -> int:\n"
        "     return a + b\n"
    )
    report = parse_unified_diff(diff_text, repo)

    assert len(report.entries) == 1
    assert report.entries[0].file_path == "calc.py"
    assert "c: int" in (report.entries[0].new_content or "")
    # Must never modify file on disk.
    assert src_file.read_text(encoding="utf-8") == original
