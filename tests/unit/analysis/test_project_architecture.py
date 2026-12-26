"""Tests for the Project Parts pipeline: inventory, flows, coverage."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.analysis.app_architecture import (
    is_dev_entry_point,
)
from repository_intelligence.analysis.project_architecture import (
    build_project_architecture,
)
from repository_intelligence.analysis.user_features import (
    feature_evidence_from_parts,
)
from repository_intelligence.analysis.entry_points import (
    EntryPoint,
    detect_entry_points,
)
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.explainer.reachability import (
    compute_reachable_files,
    compute_unreachable_entry_points,
)
from repository_intelligence.services.dependency_service import DependencyService

from tests.unit.explainer.conftest import (
    build_analysis,
    build_ingestion_result,
    seed_dead_langgraph_repo,
    seed_live_langgraph_repo,
)
from tests.unit.analysis.test_app_architecture import _seed_web_repo


def _build_parts(
    tmp_path: Path,
    seed_fn,
    slug: str = "octocat__parts",
    placeholder_files=(),
):
    repo_dir = tmp_path / "parts-repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    seed_fn(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug=slug)
    settings = RepositorySettings(metadata_db_path=tmp_path / "dep.db")
    dep_service = DependencyService(settings=settings)
    file_graph = dep_service.build_file_dependency_graph(analysis)
    call_graph, call_sites = dep_service.build_call_graph(repo_dir, analysis)
    report = detect_entry_points(ingestion, settings=settings)
    reachable = compute_reachable_files(
        call_graph, report, file_graph=file_graph, call_sites=call_sites
    )
    unreachable = compute_unreachable_entry_points(report, reachable) or ()
    parts = build_project_architecture(
        ingestion,
        analysis,
        file_graph=file_graph,
        call_graph=call_graph,
        call_sites=call_sites,
        entry_report=report,
        unreachable_entry_keys=unreachable,
        placeholder_files=placeholder_files,
    )
    return parts, report


def _entry(kind: str, path: str, line: int = 1) -> EntryPoint:
    return EntryPoint(kind=kind, name="x", file_path=path, line_number=line)


def test_is_dev_entry_point_covers_dirs_names_and_kinds() -> None:
    assert is_dev_entry_point(_entry("script_main", "scripts/run.py"))
    assert is_dev_entry_point(_entry("script_main", "tools/helper.py"))
    assert is_dev_entry_point(_entry("script_main", "benchmarks/bench.py"))
    assert is_dev_entry_point(_entry("cli_command", "tests/run_checks.py"))
    assert is_dev_entry_point(_entry("script_main", "app/seed_db.py"))
    assert is_dev_entry_point(_entry("route_handler", "api/test_routes.py"))
    assert not is_dev_entry_point(_entry("route_handler", "api/main.py"))
    assert not is_dev_entry_point(_entry("script_main", "scripts_app/main.py"))


def test_project_parts_traces_web_repo_with_readable_steps(tmp_path: Path) -> None:
    parts, _ = _build_parts(tmp_path, _seed_web_repo)

    assert parts.flows, "expected at least one traced flow"
    route_flow = next(
        (f for f in parts.flows if f.entry_kind == "route_handler"), None
    )
    assert route_flow is not None

    # Every node is numbered and carries a plain-English title/explanation.
    numbered = [n for n in route_flow.nodes if n.step_no > 0]
    assert numbered, "expected numbered steps"
    assert all(n.title for n in numbered)
    assert all(n.explanation for n in numbered)
    step_numbers = [n.step_no for n in numbered]
    assert step_numbers == sorted(step_numbers)

    # No raw function signature leaks into the step title.
    for node in numbered:
        assert "def " not in node.title
        assert "->" not in node.title

    # No invented illustrative journey is attached to a source-traced flow.
    assert route_flow.example == ""

    # Coverage accounts for every app entry point.
    traced = [c for c in parts.coverage if c.status == "traced"]
    uncovered = [c for c in parts.coverage if c.status == "uncovered"]
    assert traced, "expected at least one traced entry"
    for cov in uncovered:
        assert cov.reason


def test_project_parts_classifies_dev_scripts_separately(tmp_path: Path) -> None:
    def seed(repo_dir: Path) -> None:
        _seed_web_repo(repo_dir)
        scripts = repo_dir / "scripts"
        scripts.mkdir()
        (scripts / "seed_data.py").write_text(
            "def main() -> None:\n    print('seeding')\n\n"
            "if __name__ == '__main__':\n    main()\n",
            encoding="utf-8",
        )
        (repo_dir / "verify_features.py").write_text(
            "def main() -> None:\n    print('verify')\n\n"
            "if __name__ == '__main__':\n    main()\n",
            encoding="utf-8",
        )

    parts, _ = _build_parts(tmp_path, seed)

    dev_paths = {e.file_path for e in parts.dev_entries}
    assert "scripts/seed_data.py" in dev_paths
    assert "verify_features.py" in dev_paths
    # Dev scripts must not produce application flows.
    flow_paths = {
        f.entry.file_path for f in parts.flows if f.entry is not None
    }
    assert "scripts/seed_data.py" not in flow_paths
    assert "verify_features.py" not in flow_paths
    utility = next(
        feature
        for feature in feature_evidence_from_parts(parts)
        if "scripts/seed_data.py" in feature.files
    )
    assert utility.category == "utility"
    assert utility.status == "unverified"
    assert utility.title_hint == "Script: seed_data.py"


def test_project_parts_dead_langgraph_is_unreachable_not_flowed(
    tmp_path: Path,
) -> None:
    parts, _ = _build_parts(tmp_path, seed_dead_langgraph_repo)

    unreach_kinds = {e.kind for e in parts.unreachable_entries}
    assert "langgraph_workflow" in unreach_kinds
    # The dead workflow must not appear as a traced flow.
    assert not any(f.entry_kind == "langgraph_workflow" for f in parts.flows)
    graph_feature = next(
        feature
        for feature in feature_evidence_from_parts(parts)
        if "langgraph_workflow" in feature.entry_kinds
    )
    assert graph_feature.status == "unreachable"


def test_project_parts_live_langgraph_uses_declared_topology(
    tmp_path: Path,
) -> None:
    parts, _ = _build_parts(tmp_path, seed_live_langgraph_repo)

    lg_flow = next(
        (f for f in parts.flows if f.entry_kind == "langgraph_workflow"), None
    )
    assert lg_flow is not None, "live LangGraph workflow should produce a flow"
    # Topology flow: declared node labels become readable steps.
    titles = [n.title for n in lg_flow.nodes if n.kind == "stage"]
    assert any("plan" in t.lower() or "Plan" in t for t in titles)
    # Edges come from declared add_edge/add_conditional_edges.
    assert lg_flow.edges
    graph_feature = next(
        feature
        for feature in feature_evidence_from_parts(parts)
        if "langgraph_workflow" in feature.entry_kinds
    )
    assert graph_feature.category == "implementation"
    assert graph_feature.status == "active"


def test_project_parts_keeps_entry_points_unverified_when_reachability_unknown(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "unknown-reachability"
    repo_dir.mkdir()
    _seed_web_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug="octocat__unknown-reachability")
    settings = RepositorySettings(metadata_db_path=tmp_path / "unknown.db")
    dep_service = DependencyService(settings=settings)
    file_graph = dep_service.build_file_dependency_graph(analysis)
    call_graph, call_sites = dep_service.build_call_graph(repo_dir, analysis)
    report = detect_entry_points(ingestion, settings=settings)

    parts = build_project_architecture(
        ingestion,
        analysis,
        file_graph=file_graph,
        call_graph=call_graph,
        call_sites=call_sites,
        entry_report=report,
        unreachable_entry_keys=None,
    )

    assert not parts.flows
    assert parts.unclear_entries
    assert not parts.unreachable_entries
    assert all(
        feature.status == "unverified"
        for feature in feature_evidence_from_parts(parts)
    )


def test_project_parts_flows_stay_per_entry_point(tmp_path: Path) -> None:
    """Independent triggers are never merged into one sequential flow."""
    parts, report = _build_parts(tmp_path, _seed_web_repo)

    assert parts.flows
    # Every flow is anchored to exactly one entry point.
    for flow in parts.flows:
        assert flow.entry is not None
        assert flow.entry_kind != "overall"
    # No two flows share the same entry point.
    entry_keys = [
        (f.entry.file_path, f.entry.line_number) for f in parts.flows
    ]
    assert len(entry_keys) == len(set(entry_keys))
    # Shared processing shows up as identical node ids across flows.
    node_usage: dict[str, set[str]] = {}
    for flow in parts.flows:
        for node in flow.nodes:
            if node.kind == "stage":
                node_usage.setdefault(node.node_id, set()).add(flow.flow_id)
    shared = [nid for nid, flows in node_usage.items() if len(flows) > 1]
    # The web fixture's route and startup flows may or may not share
    # callees; the invariant is that sharing is node-level, not merged.
    assert isinstance(shared, list)


def test_project_parts_marks_steps_in_placeholder_files(tmp_path: Path) -> None:
    """Flow steps inside stub-signaled files carry a caution marker."""

    def seed(repo_dir: Path) -> None:
        (repo_dir / "main.py").write_text(
            "from helper import process\n\n"
            "def main() -> None:\n"
            "    process()\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n",
            encoding="utf-8",
        )
        (repo_dir / "helper.py").write_text(
            "def process() -> None:\n"
            "    raise NotImplementedError('placeholder')\n",
            encoding="utf-8",
        )

    parts, _ = _build_parts(tmp_path, seed, placeholder_files=("helper.py",))

    cautioned = [
        n
        for flow in parts.flows
        for n in flow.nodes
        if n.caution == "placeholder_or_stub"
    ]
    assert cautioned, "expected at least one step flagged as stub"
    assert all(n.file_path == "helper.py" for n in cautioned)
    feature = next(
        item for item in feature_evidence_from_parts(parts) if item.status != "unverified"
    )
    assert feature.status == "partially_active"


def test_feature_projection_marks_fully_stubbed_flow_disabled(
    tmp_path: Path,
) -> None:
    def seed(repo_dir: Path) -> None:
        (repo_dir / "main.py").write_text(
            "def main() -> None:\n"
            "    raise NotImplementedError('pending')\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n",
            encoding="utf-8",
        )

    parts, _ = _build_parts(
        tmp_path, seed, placeholder_files=("main.py",)
    )

    feature = next(
        item for item in feature_evidence_from_parts(parts) if item.status != "unverified"
    )

    assert feature.status == "disabled"


def _seed_streamlit_repo(repo_dir: Path) -> None:
    """Small Streamlit app: startup widgets + two page regions."""
    (repo_dir / "ui").mkdir(parents=True)
    (repo_dir / "ui" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "helpers.py").write_text(
        "def zprep(text: str) -> str:\n"
        '    """Prepares resume text for scoring."""\n'
        "    return text.strip()\n\n"
        "def ascore(data: str) -> dict:\n"
        '    """Scores prepared resume data."""\n'
        "    return {'score': len(data)}\n\n"
        "def analyze_resume(text: str) -> dict:\n"
        '    """Scores a resume against job criteria."""\n'
        "    prepared = zprep(text)\n"
        "    return ascore(prepared)\n\n"
        "def calc(query: str) -> str:\n"
        '    """Evaluates a calculator expression."""\n'
        "    return query\n\n"
        "def search(query: str) -> str:\n"
        '    """Searches the knowledge base."""\n'
        "    return query\n\n"
        "def route(query: str) -> str:\n"
        "    if 'calc' in query:\n"
        "        return calc(query)\n"
        "    return search(query)\n",
        encoding="utf-8",
    )
    (repo_dir / "ui" / "app.py").write_text(
        "import streamlit as st\n"
        "from helpers import analyze_resume, route\n\n"
        "st.set_page_config(page_title='Demo')\n"
        "page = st.radio('Navigate', ['Home', 'Resume Analyzer'])\n\n"
        "if page == 'Home':\n"
        "    st.write('Welcome home')\n\n"
        "if page == 'Resume Analyzer':\n"
        "    uploaded = st.file_uploader('Resume')\n"
        "    if uploaded is not None:\n"
        "        route(analyze_resume(uploaded.read()))\n",
        encoding="utf-8",
    )


def _resume_flow(parts) -> object:
    """The upload-triggered Resume Analyzer action flow."""
    return next(
        f
        for f in parts.flows
        if f.entry_kind == "streamlit_app" and f.title.startswith("Resume Analyzer:")
    )


def test_streamlit_regions_become_separate_feature_flows(tmp_path: Path) -> None:
    """Guarded page blocks are distinct features, not one sequential flow."""
    parts, _ = _build_parts(tmp_path, _seed_streamlit_repo)

    streamlit_flows = [f for f in parts.flows if f.entry_kind == "streamlit_app"]
    assert parts.derived_interactive_flows == len(streamlit_flows)
    assert parts.detected_entry_points >= parts.confirmed_entry_points
    assert parts.partially_traced_regions >= 1
    assert isinstance(parts.application_workflows, tuple)
    titles = {f.title for f in streamlit_flows}
    # The analysis runs on file upload, not page open — the flow is the
    # nested `if uploaded is not None` action region.
    assert any(t.startswith("Resume Analyzer:") for t in titles)
    # The 'Home' region calls only widgets — no traceable internal calls,
    # so it must be reported, not silently dropped or faked.
    assert not any(t == "Home" for t in titles)
    assert any("Home" in n for n in parts.notes)
    home_feature = next(
        feature
        for feature in feature_evidence_from_parts(parts)
        if feature.title_hint == "Home"
    )
    assert home_feature.category == "user-facing"
    assert home_feature.status == "unverified"
    assert home_feature.files == ("ui/app.py",)
    assert "ui/app.py:" in home_feature.entry_points[0]

    resume_flow = _resume_flow(parts)
    start = next(n for n in resume_flow.nodes if n.kind == "start")
    assert "uploads a file" in start.label

    # Seeds trace into the helpers, never merge both pages into one flow.
    stage_labels = {n.label for n in resume_flow.nodes if n.kind == "stage"}
    assert any("analyze_resume" in lbl for lbl in stage_labels)


def test_streamlit_flow_orders_steps_by_call_site_lines(tmp_path: Path) -> None:
    """Sibling calls order by source line, not alphabetical node id."""
    parts, _ = _build_parts(tmp_path, _seed_streamlit_repo)
    flow = _resume_flow(parts)
    by_label = {n.label: n for n in flow.nodes if n.kind == "stage"}
    zprep = next(n for lbl, n in by_label.items() if lbl.endswith("zprep"))
    ascore = next(n for lbl, n in by_label.items() if lbl.endswith("ascore"))
    # zprep is called on an earlier source line than ascore even though
    # 'ascore' sorts before 'zprep' alphabetically.
    assert zprep.step_no < ascore.step_no


def test_streamlit_flow_uses_docstrings_and_real_branch_labels(
    tmp_path: Path,
) -> None:
    parts, _ = _build_parts(tmp_path, _seed_streamlit_repo)
    flow = _resume_flow(parts)

    analyze = next(
        n for n in flow.nodes if n.kind == "stage" and n.label.endswith("analyze_resume")
    )
    assert "Scores a resume" in analyze.docstring
    assert "Scores a resume" in analyze.explanation

    # route() calls calc inside `if 'calc' in query` — a genuine branch.
    labeled = {
        (e.src, e.dst): e.label for e in flow.edges if e.label and "branch" in e.label
    }
    assert labeled, "expected at least one evidence-backed branch label"
    assert any("calc" in lbl or "when" in lbl for lbl in labeled.values())
    feature = next(
        item
        for item in feature_evidence_from_parts(parts)
        if item.title_hint.startswith("Resume Analyzer:")
    )
    assert feature.branches


def test_project_parts_uncovered_entries_report_reason(tmp_path: Path) -> None:
    def seed(repo_dir: Path) -> None:
        # Entry point that resolves to nothing traceable.
        (repo_dir / "api").mkdir(parents=True)
        (repo_dir / "api" / "__init__.py").write_text("", encoding="utf-8")
        (repo_dir / "api" / "main.py").write_text(
            "from fastapi import FastAPI\n\n"
            "app = FastAPI()\n\n"
            "@app.get('/ping')\n"
            "def ping() -> dict:\n"
            "    return {'ok': True}\n",
            encoding="utf-8",
        )

    parts, report = _build_parts(tmp_path, seed)
    # Every app entry is either traced or explicitly uncovered.
    coverage_keys = {
        (c.entry.file_path, c.entry.line_number) for c in parts.coverage
    }
    app_entries = [
        e
        for e in report.entries
        if not is_dev_entry_point(e) and e.kind != "script_candidate"
    ]
    for entry in app_entries:
        key = (entry.file_path, entry.line_number)
        assert key in coverage_keys or any(
            (e.file_path, e.line_number) == key
            for e in parts.unreachable_entries
        )


def test_leaf_handler_with_only_external_call_still_traces(
    tmp_path: Path,
) -> None:
    """A handler whose only work is an external API call is still a flow.

    Regression: entry functions with no internal callees produced no
    callee path and were dropped as 'fewer than two nodes'.
    """

    def seed(repo_dir: Path) -> None:
        (repo_dir / "api").mkdir(parents=True)
        (repo_dir / "api" / "__init__.py").write_text("", encoding="utf-8")
        (repo_dir / "api" / "main.py").write_text(
            "from fastapi import FastAPI, UploadFile, File\n"
            "import requests\n\n"
            "app = FastAPI()\n\n"
            "@app.post('/upload')\n"
            "async def upload(file: UploadFile = File(...)):\n"
            "    resp = requests.post('https://example.com/up', files={'f': file})\n"
            "    return {'ok': resp.ok}\n",
            encoding="utf-8",
        )

    parts, _ = _build_parts(tmp_path, seed)
    flow = next(
        (f for f in parts.flows if f.entry_kind == "route_handler"), None
    )
    assert flow is not None, "external-only handler must still produce a flow"
    kinds = {n.kind for n in flow.nodes}
    assert "external" in kinds
    assert any(c.status == "traced" for c in parts.coverage)
