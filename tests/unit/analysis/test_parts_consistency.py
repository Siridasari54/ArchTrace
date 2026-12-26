"""Tests for cross-section consistency checks on Project Parts."""

from __future__ import annotations

from repository_intelligence.analysis.app_architecture import (
    ArchEdge,
    ArchFlow,
    ArchNode,
)
from repository_intelligence.analysis.entry_points import EntryPoint
from repository_intelligence.analysis.project_architecture import (
    EntryCoverage,
    ProjectArchitecture,
)
from repository_intelligence.analysis.parts_consistency import (
    check_parts_consistency,
)


def _entry(kind: str = "route_handler", path: str = "api/main.py") -> EntryPoint:
    return EntryPoint(kind=kind, name="x", file_path=path, line_number=10)


def _node(nid: str, kind: str = "stage", **kw) -> ArchNode:
    return ArchNode(node_id=nid, label=nid, kind=kind, detail="", **kw)


def test_consistent_parts_produce_no_problems() -> None:
    entry = _entry()
    flow = ArchFlow(
        flow_id="f1",
        title="Route /x",
        entry_kind="route_handler",
        nodes=(_node("start", "start"), _node("s1"), _node("output", "output")),
        edges=(ArchEdge(src="start", dst="s1"),),
        entry=entry,
    )
    parts = ProjectArchitecture(
        flows=(flow,),
        coverage=(EntryCoverage(entry=entry, status="traced"),),
    )
    assert check_parts_consistency(parts) == []


def test_traced_coverage_without_flow_is_flagged() -> None:
    entry = _entry()
    parts = ProjectArchitecture(
        coverage=(EntryCoverage(entry=entry, status="traced"),),
    )
    problems = check_parts_consistency(parts)
    assert any("traced" in p for p in problems)


def test_flow_from_dev_entry_is_flagged() -> None:
    entry = _entry()
    flow = ArchFlow(
        flow_id="f1",
        title="Script",
        entry_kind="script_main",
        nodes=(_node("start", "start"), _node("s1"), _node("o", "output")),
        edges=(),
        entry=entry,
    )
    parts = ProjectArchitecture(
        flows=(flow,),
        dev_entries=(entry,),
    )
    problems = check_parts_consistency(parts)
    assert any("developer utility" in p for p in problems)


def test_branch_flag_without_condition_evidence_is_flagged() -> None:
    entry = _entry()
    flow = ArchFlow(
        flow_id="f1",
        title="Flow",
        entry_kind="route_handler",
        nodes=(
            _node("start", "start"),
            _node("a", branch=True),
            _node("b"),
            _node("c"),
            _node("o", "output"),
        ),
        edges=(
            ArchEdge(src="a", dst="b"),
            ArchEdge(src="a", dst="c"),
        ),
        entry=entry,
    )
    parts = ProjectArchitecture(flows=(flow,))
    problems = check_parts_consistency(parts)
    assert any("branch" in p for p in problems)


def test_labeled_branch_is_not_flagged() -> None:
    entry = _entry()
    flow = ArchFlow(
        flow_id="f1",
        title="Flow",
        entry_kind="route_handler",
        nodes=(
            _node("start", "start"),
            _node("a", branch=True),
            _node("b"),
            _node("c"),
            _node("o", "output"),
        ),
        edges=(
            ArchEdge(src="a", dst="b", label="branch via when x"),
            ArchEdge(src="a", dst="c"),
        ),
        entry=entry,
    )
    parts = ProjectArchitecture(flows=(flow,))
    assert check_parts_consistency(parts) == []
