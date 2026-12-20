"""Per-function inspection profiles for Execution Flow explanations.

Builds honest, structural descriptions of call-graph nodes: what kind of
symbol it is, where it lives, how it connects, and whether it is a
detected entry point or makes unresolved (dynamic/external) calls.
Nothing here claims runtime behavior that static analysis cannot verify.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from repository_intelligence.analysis.entry_points import EntryPointReport
from repository_intelligence.core.models import FunctionCallSite


@dataclass(frozen=True, slots=True)
class FunctionProfile:
    """Verified structural facts about one call-graph function node."""

    node_id: str
    name: str
    qualified_name: str
    kind: str  # function | method | module
    file_path: str
    line_number: int
    class_name: str | None
    parameters: tuple[str, ...]
    caller_count: int
    callee_count: int
    unresolved_calls: int
    entry_kinds: tuple[str, ...]

    @property
    def signature(self) -> str:
        params = ", ".join(self.parameters)
        return f"{self.name}({params})"

    @property
    def is_entry_point(self) -> bool:
        return bool(self.entry_kinds)


def function_profile(
    graph: nx.DiGraph,
    node_id: str,
    *,
    call_sites: list[FunctionCallSite] | tuple[FunctionCallSite, ...] = (),
    entry_report: EntryPointReport | None = None,
) -> FunctionProfile | None:
    """Return verified facts about ``node_id`` or None if unknown."""
    clean = node_id.removesuffix(" (cycle)")
    data = graph.nodes.get(clean)
    if data is None:
        return None

    callers = sum(1 for _ in graph.predecessors(clean))
    callees = sum(1 for _ in graph.successors(clean))

    unresolved = 0
    for site in call_sites:
        if site.caller_id == clean and site.callee_id is None:
            unresolved += 1

    entry_kinds: list[str] = []
    if entry_report is not None:
        for entry in entry_report.entries:
            targets = getattr(entry, "target_functions", ())
            name = str(data.get("qualified_name", ""))
            short = str(data.get("name", ""))
            if entry.file_path == data.get("file_path") and (
                entry.name in {name, short, entry.name}
                or any(t in {name, short} for t in targets)
            ):
                if entry.kind not in entry_kinds:
                    entry_kinds.append(entry.kind)

    params = data.get("parameters") or ()
    return FunctionProfile(
        node_id=clean,
        name=str(data.get("name", clean)),
        qualified_name=str(data.get("qualified_name", clean)),
        kind=str(data.get("kind", "function")),
        file_path=str(data.get("file_path", "")),
        line_number=int(data.get("start_line", 1)),
        class_name=data.get("class_name"),
        parameters=tuple(str(p) for p in params),
        caller_count=callers,
        callee_count=callees,
        unresolved_calls=unresolved,
        entry_kinds=tuple(entry_kinds),
    )


def describe_profile(profile: FunctionProfile) -> str:
    """One-paragraph honest description of a function's role."""
    parts: list[str] = []
    if profile.kind == "method" and profile.class_name:
        parts.append(f"Method `{profile.class_name}.{profile.name}`")
    elif profile.kind == "module":
        parts.append(f"Top-level code in `{profile.file_path}`")
    else:
        parts.append(f"Function `{profile.qualified_name}`")
    parts.append(f"defined at `{profile.file_path}:{profile.line_number}`")
    parts[-1] += "."

    facts: list[str] = []
    if profile.caller_count:
        facts.append(f"called by {profile.caller_count} internal function(s)")
    if profile.callee_count:
        facts.append(f"calls {profile.callee_count} internal function(s)")
    if profile.unresolved_calls:
        facts.append(
            f"makes {profile.unresolved_calls} call(s) that static analysis "
            "could not resolve (dynamic dispatch, external libraries, or "
            "framework-invoked)"
        )
    if profile.is_entry_point:
        facts.append(
            "is a detected entry point ("
            + ", ".join(profile.entry_kinds)
            + ") — likely invoked by a framework or runtime"
        )
    if facts:
        parts.append("It " + "; ".join(facts) + ".")
    else:
        parts.append(
            "No internal callers or callees were detected — it may be "
            "invoked dynamically or by a framework."
        )
    return " ".join(parts)
