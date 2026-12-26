"""Project Parts page: understandable application flows + coverage."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    ProjectExplainerService,
    RepositoryIngestionResult,
)
from repository_intelligence.analysis.app_architecture import (
    ArchFlow,
    ArchNode,
)
from repository_intelligence.analysis.project_architecture import (
    ProjectArchitecture,
    build_project_architecture,
)
from repository_intelligence.analysis.architecture_dot import render_flow_dot
from repository_intelligence.analysis.entry_points import EntryPoint
from repository_intelligence.explainer.evidence import (
    collect_project_evidence,
    scan_placeholder_files,
)
from repository_intelligence.explainer.models import ProjectEvidence
from repository_intelligence.explainer.reachability import (
    compute_reachable_files,
    compute_unreachable_entry_points,
)
from repository_intelligence.insights.architecture import choose_module_key_fn

from ui.common import (
    get_or_build_graphs,
    open_in_code_explorer,
)
from ui.entry_points import get_entry_point_report
from ui.explainer import run_cached_generation
from ui.flow_diagram import (
    feature_intro,
    render_flow_diagrams,
    why_steps_matter,
)
from ui.theme import badge_html, render_page_header

_NODE_KIND_BADGE = {
    "start": ("Trigger", "info"),
    "stage": ("Processing", "neutral"),
    "external": ("External service", "warn"),
    "storage": ("Data storage", "ok"),
    "output": ("Output", "info"),
}

_KIND_LABEL = {
    "route_handler": "API route",
    "streamlit_app": "Streamlit app",
    "framework_app": "Web framework app",
    "wsgi_app": "WSGI/ASGI app",
    "asgi_app": "ASGI app",
    "cli_command": "CLI command",
    "script_main": "Script",
    "langgraph_workflow": "LangGraph workflow",
    "django_management": "Django command",
}

_STEP_ROLE_TEXT = {
    "start": "This is where execution begins — the trigger that starts the workflow.",
    "stage": "A processing step reached by tracing calls from the entry point.",
    "external": "An external service or API the code calls out to.",
    "storage": "A database, cache, or file-storage interaction.",
    "output": "The final result returned to the user or caller.",
}


def _get_parts_bundle(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
    *,
    include_evidence: bool = True,
) -> tuple[object, ProjectArchitecture, ProjectEvidence | None]:
    """Return (analysis, project architecture, evidence) — session cached."""
    analysis, file_graph, call_graph, call_sites = get_or_build_graphs(
        code_service, dep_service, repo_result
    )
    slug = repo_result.repository.slug
    cached = st.session_state.get("parts_bundle")
    cache_matches = (
        cached is not None
        and cached.get("slug") == slug
        and cached.get("path") == repo_result.local_path.resolve()
    )
    if (
        cache_matches
        and "parts" in cached
        and (not include_evidence or cached.get("evidence") is not None)
    ):
        return analysis, cached["parts"], cached.get("evidence")

    entry_report = get_entry_point_report(code_service, repo_result)
    if cache_matches and "parts" in cached:
        parts = cached["parts"]
        evidence = cached.get("evidence")
    else:
        with st.spinner("Tracing application flows..."):
            reachable_files = compute_reachable_files(
                call_graph,
                entry_report,
                file_graph=file_graph,
                call_sites=call_sites,
            )
            unreachable_keys = compute_unreachable_entry_points(
                entry_report, reachable_files
            )
            placeholder_files = scan_placeholder_files(
                repo_result,
                analysis,
                reachable_files=reachable_files,
            )
            parts = build_project_architecture(
                repo_result,
                analysis,
                file_graph=file_graph,
                call_graph=call_graph,
                call_sites=call_sites,
                entry_report=entry_report,
                unreachable_entry_keys=unreachable_keys,
                placeholder_files=placeholder_files,
            )
        evidence = None

    if include_evidence and evidence is None:
        try:
            evidence = collect_project_evidence(
                repo_result,
                analysis,
                file_graph=file_graph,
                call_graph=call_graph,
                call_sites=call_sites,
                entry_report=entry_report,
            )
        except Exception:  # evidence is advisory; never block the page
            evidence = None
    st.session_state["parts_bundle"] = {
        "slug": slug,
        "path": repo_result.local_path.resolve(),
        "parts": parts,
        "evidence": evidence,
    }
    return analysis, parts, evidence


def render_project_parts_page(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    explainer_service: ProjectExplainerService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render the understandable application-flow explorer."""
    render_page_header(
        "Project Parts",
        "How this application actually works: every detected trigger, the "
        "processing steps it reaches, external services, data stores, and "
        "outputs — plus honest coverage of what could not be traced.",
        right_badge="Architecture",
    )
    analysis, parts, evidence = _get_parts_bundle(
        code_service, dep_service, repo_result
    )

    _render_inventory_summary(parts)
    st.divider()

    st.subheader("Project Overview")
    _render_whole_project(parts)
    st.divider()

    st.subheader("Application Workflows")
    _render_application_workflows(parts)
    st.divider()

    st.subheader("Individual Feature Flows")
    st.caption(
        "One readable diagram per genuine user-facing feature. Steps are "
        "in traced execution order; long flows are split into connected "
        "parts. Technical details are collapsed by default."
    )
    if not parts.flows:
        st.info(
            "No application flows could be statically traced for this "
            "repository. See coverage notes below."
        )
    for flow in parts.flows:
        _render_feature_flow(flow, key_prefix=flow.flow_id)

    _render_shared_dependencies(parts)

    for note in parts.notes:
        st.caption(f"Note: {note}")

    st.divider()
    _render_coverage_section(parts)
    st.divider()
    _render_limitations_section(parts, evidence)
    st.divider()
    _render_module_responsibilities(
        code_service,
        dep_service,
        explainer_service,
        repo_result,
        analysis,
    )


def _render_inventory_summary(parts: ProjectArchitecture) -> None:
    """Headline counts: triggers, flows, dev utilities, uncovered."""
    traced = sum(1 for c in parts.coverage if c.status == "traced")
    uncovered = sum(1 for c in parts.coverage if c.status == "uncovered")
    st.markdown(
        f"{badge_html(str(parts.detected_entry_points), 'info')} entry points detected  "
        f"{badge_html(str(traced), 'ok')} confirmed entry points traced  "
        f"{badge_html(str(len(parts.dev_entries)), 'neutral')} developer "
        f"utilities  {badge_html(str(len(parts.unreachable_entries)), 'warn')} "
        f"unreachable  {badge_html(str(uncovered), 'warn')} uncovered  "
        f"{badge_html(str(len(parts.unclear_entries)), 'info')} unverified"
    )
    st.caption(
        "Counts come from static analysis of detected entry points — "
        "not runtime observation."
    )


def _entry_display(entry: EntryPoint) -> str:
    """Short human description of an entry point for lists."""
    kind = _KIND_LABEL.get(entry.kind, entry.kind)
    loc = f"{entry.file_path}:{entry.line_number}"
    name = entry.name if entry.name != "__main__" else loc
    return f"{kind} — {name} (`{loc}`)"


# Independent top-level journeys, grouped by the kind of interface that
# triggers them. Order controls display order.
_JOURNEY_ORDER = ("web_ui", "web_api", "cli", "workflow", "script")
_JOURNEY_META = {
    "web_ui": (
        "Interactive web interface",
        "Users interact with the app through its visual interface — "
        "pages, buttons, and forms.",
    ),
    "web_api": (
        "Web API",
        "Clients call HTTP endpoints exposed by the backend.",
    ),
    "cli": (
        "Command line",
        "Users run commands in a terminal.",
    ),
    "workflow": (
        "Background workflow",
        "A multi-step process executed by a workflow engine.",
    ),
    "script": (
        "Standalone script",
        "Run directly as a program.",
    ),
}
_JOURNEY_BY_KIND = {
    "streamlit_app": "web_ui",
    "route_handler": "web_api",
    "framework_app": "web_api",
    "wsgi_app": "web_api",
    "asgi_app": "web_api",
    "django_management": "cli",
    "cli_command": "cli",
    "script_main": "script",
    "script_candidate": "script",
    "langgraph_workflow": "workflow",
}

_FEATURE_HEADING = {
    "streamlit_app": "Interactive web app",
    "framework_app": "Web application",
    "wsgi_app": "Web server entry point",
    "asgi_app": "Web server entry point",
    "langgraph_workflow": "Workflow orchestration",
    "django_management": "Management command",
}


def _journey_key(flow: ArchFlow) -> str:
    kind = flow.entry_kind or (flow.entry.kind if flow.entry else "")
    return _JOURNEY_BY_KIND.get(kind, "script")


def _render_application_workflows(parts: ProjectArchitecture) -> None:
    """Show only higher-level groups backed by shared calls or UI regions."""
    if not parts.application_workflows:
        st.caption(
            "No complete higher-level workflow could be established from "
            "shared source evidence; the independently verified feature "
            "flows remain below."
        )
        return
    by_id = {flow.flow_id: flow for flow in parts.flows}
    for group in parts.application_workflows:
        st.markdown(f"**{group.title}**")
        names = [
            _feature_heading(by_id[flow_id])
            for flow_id in group.flow_ids
            if flow_id in by_id
        ]
        if names:
            st.markdown("Includes: " + " · ".join(names))
        for evidence in group.evidence:
            st.caption(evidence)


def _render_whole_project(parts: ProjectArchitecture) -> None:
    """Section A — 'The whole project': independent user journeys."""
    journeys: dict[str, list[ArchFlow]] = {}
    for flow in parts.flows:
        journeys.setdefault(_journey_key(flow), []).append(flow)
    if not journeys:
        st.info(
            "No application journeys could be identified — see coverage "
            "and limitations below."
        )
        return

    active_keys = [k for k in _JOURNEY_ORDER if journeys.get(k)]
    journey_titles = " and ".join(_JOURNEY_META[k][0].lower() for k in active_keys)

    feature_names: list[str] = []
    for flow in parts.flows:
        name = _feature_heading(flow)
        if name not in feature_names:
            feature_names.append(name)
    shown = feature_names[:8]
    if len(feature_names) > len(shown):
        shown.append(f"and {len(feature_names) - len(shown)} more")
    st.markdown(
        f"This project can be used through {journey_titles}. "
        "Each journey below lists the features it contains; the readable "
        "step-by-step diagrams for every feature appear under "
        "**Feature flows**."
    )
    st.caption(
        f"Features verified from source code ({len(parts.flows)} flows): "
        + ", ".join(shown)
        + "."
    )
    st.divider()

    for key in _JOURNEY_ORDER:
        flows = journeys.get(key)
        if not flows:
            continue
        title, description = _JOURNEY_META[key]
        st.markdown(f"**{title}** {badge_html(str(len(flows)), 'info')}")
        st.caption(description)
        for flow in sorted(flows, key=lambda f: -len(f.nodes)):
            step_count = sum(
                1 for n in flow.nodes if n.kind in {"stage", "external", "storage"}
            )
            st.markdown(
                f"- **{_feature_heading(flow)}** — {feature_intro(flow)} "
                f"({step_count} processing steps; diagram below)"
            )
        st.divider()


def _feature_heading(flow: ArchFlow) -> str:
    kind = flow.entry_kind or (flow.entry.kind if flow.entry else "")
    # Region-split flows (e.g. Streamlit pages) carry their own title.
    if kind == "streamlit_app" and flow.title and flow.title != "Streamlit app":
        return flow.title
    if kind in _FEATURE_HEADING:
        return _FEATURE_HEADING[kind]
    return flow.title


def _render_feature_flow(flow: ArchFlow, *, key_prefix: str) -> None:
    """One feature: heading, intro, diagrams, why, example, tech details."""
    st.markdown(f"**{_feature_heading(flow)}**")
    st.caption(feature_intro(flow))
    html_out = render_flow_diagrams(flow)
    if html_out:
        st.markdown(html_out, unsafe_allow_html=True)
    else:
        st.caption("No diagram could be rendered for this flow.")
    st.markdown(f"**Why these steps matter:** {why_steps_matter(flow)}")

    _render_technical_details(flow, key_prefix)


def _render_step_inspector(flow: ArchFlow, key_prefix: str) -> None:
    """Interactive step inspection: select a step for details."""
    nodes = sorted(flow.nodes, key=lambda n: (n.step_no or 99, n.node_id))
    if not nodes:
        return
    labels = {
        n.node_id: f"{n.step_no}. {n.title or n.label}" for n in nodes
    }
    options = ["(select a step)", *[n.node_id for n in nodes]]
    display = [
        labels.get(oid, oid) if oid != "(select a step)" else oid
        for oid in options
    ]
    selected_label = st.selectbox(
        "Inspect a step",
        options=display,
        key=f"parts_inspect_{key_prefix}",
    )
    selected_id = options[display.index(selected_label)]
    if selected_id == "(select a step)":
        return
    node = next(n for n in flow.nodes if n.node_id == selected_id)
    _render_step_detail(node, flow)


def _flow_neighbors(flow, node_id: str) -> tuple[list[str], list[str]]:
    """Return (predecessor titles, successor titles) for a flow node."""
    by_id = {n.node_id: n for n in flow.nodes}

    def _name(nid: str) -> str:
        n = by_id.get(nid)
        return (n.title or n.label) if n else nid

    preds = [
        _name(e.src)
        for e in flow.edges
        if e.dst == node_id and e.src in by_id
    ]
    succs = [
        _name(e.dst)
        for e in flow.edges
        if e.src == node_id and e.dst in by_id
    ]
    return preds, succs


def _render_step_detail(node: ArchNode, flow: ArchFlow) -> None:
    """Step inspector: what/why/data/component/evidence for a node."""
    kind_label, kind_tone = _NODE_KIND_BADGE.get(node.kind, ("Step", "neutral"))
    confidence_tone = "ok" if node.confidence == "confirmed" else (
        "info" if node.confidence == "traced" else "warn"
    )
    title = node.title or node.label
    st.markdown(
        f"**{title}** {badge_html(kind_label, kind_tone)} "
        f"{badge_html('Statically traced', confidence_tone)}",
        unsafe_allow_html=True,
    )

    st.markdown("**What happens**")
    st.markdown(node.explanation or node.detail)
    if node.caution == "placeholder_or_stub":
        st.warning(
            "This step's file contains placeholder or stub signals — the "
            "code path exists, but the implementation may be incomplete "
            "or disabled. See Limitations."
        )
    st.markdown(f"**Why this step exists**  \n{_STEP_ROLE_TEXT.get(node.kind, '')}")

    preds, succs = _flow_neighbors(flow, node.node_id)
    if preds:
        st.markdown(f"**Input from:** {', '.join(preds)}")
    else:
        st.markdown("**Input:** the initial trigger for this workflow")

    if node.signature:
        st.markdown(f"**Processing:** `{node.signature}`")
    elif node.kind == "stage":
        st.markdown("**Processing:** internal function call (signature unavailable)")

    if succs:
        st.markdown(f"**Output goes to:** {', '.join(succs)}")
    else:
        st.markdown("**Output:** end of the traced path for this workflow")

    if node.file_path:
        loc = (
            f"`{node.file_path}:{node.line_number}`"
            if node.line_number
            else f"`{node.file_path}`"
        )
        st.markdown(f"**Component / implementation:** {loc}")
        st.caption(node.detail)
        if st.button(
            f"Open `{node.file_path}` in Code Explorer",
            key=f"parts_open_{flow.flow_id}_{node.node_id}",
        ):
            open_in_code_explorer(node.file_path)


def _render_technical_details(flow: ArchFlow, key_prefix: str) -> None:
    """Collapsed technical view: function-level diagram + raw details."""
    with st.expander("Technical details (function-level)", expanded=False):
        details_flow = flow
        if flow.technical_nodes:
            details_flow = replace(
                flow,
                nodes=flow.technical_nodes,
                edges=flow.technical_edges,
                technical_nodes=(),
                technical_edges=(),
            )
        st.caption(
            "Raw function names, file locations, and the call-graph "
            "diagram. Use this when you need exact implementation "
            "references."
        )
        dot = render_flow_dot(details_flow)
        st.graphviz_chart(dot, width="stretch")
        for node in sorted(
            details_flow.nodes, key=lambda n: (n.step_no or 99, n.node_id)
        ):
            loc = (
                f"{node.file_path}:{node.line_number}"
                if node.file_path
                else "—"
            )
            sig = f" — `{node.signature}`" if node.signature else ""
            st.markdown(
                f"- **{node.step_no}.** `{node.label}` ({node.kind}) "
                f"`{loc}`{sig}"
            )
        st.markdown("**Inspect a step**")
        _render_step_inspector(details_flow, key_prefix)


def _render_shared_dependencies(parts: ProjectArchitecture) -> None:
    """Show processing steps shared by two or more independent flows.

    This replaces any merged "overall" workflow: each trigger keeps its
    own flow, and this section names the actual shared dependencies
    (same traced function/external/storage node reached by multiple
    entry points).
    """
    usage: dict[tuple[str, str], dict[str, str]] = {}
    for flow in parts.flows:
        for node in flow.nodes:
            if node.kind not in {"stage", "external", "storage"}:
                continue
            key = (node.kind, node.label)
            usage.setdefault(key, {})[flow.title] = (
                node.title or node.label
            )
    shared = {
        key: flows for key, flows in usage.items() if len(flows) > 1
    }
    if not shared:
        return
    st.subheader("Shared dependencies")
    st.caption(
        "Processing steps reached by more than one independent flow — "
        "these are the components the flows genuinely share."
    )
    rows = sorted(
        shared.items(),
        key=lambda item: (-len(item[1]), item[0][1]),
    )[:12]
    for (kind, _label), flow_titles in rows:
        title = next(iter(flow_titles.values()))
        kind_label, _ = _NODE_KIND_BADGE.get(kind, ("Step", "neutral"))
        flows = ", ".join(sorted(flow_titles))
        st.markdown(
            f"- **{title}** {badge_html(kind_label, 'neutral')} — "
            f"used by {flows}",
            unsafe_allow_html=True,
        )
    if len(shared) > len(rows):
        st.caption(f"…and {len(shared) - len(rows)} more shared steps.")


def _render_coverage_section(parts: ProjectArchitecture) -> None:
    """Coverage verification: traced vs uncovered vs dev vs unclear."""
    st.subheader("Coverage")
    traced = [c for c in parts.coverage if c.status == "traced"]
    uncovered = [c for c in parts.coverage if c.status == "uncovered"]
    st.markdown(
        f"**{parts.detected_entry_points}** detected entry points · "
        f"**{parts.confirmed_entry_points}** confirmed · "
        f"**{len(traced)}** confirmed entry points covered"
    )
    st.markdown(
        f"**{parts.derived_interactive_flows}** derived interactive flows · "
        f"**{parts.api_endpoint_flows}** API endpoint flows · "
        f"**{len(parts.dev_entries)}** developer utilities"
    )
    st.markdown(
        f"**{len(uncovered)}** uncovered entry points · "
        f"**{len(parts.unreachable_entries)}** unreachable code · "
        f"**{parts.partially_traced_regions}** partially traced interactive regions · "
        f"**{len(parts.unclear_entries)}** unverified guesses"
    )
    st.caption(
        "Every confirmed application entry point is either covered by a "
        "flow above or listed here — nothing is silently dropped."
    )

    if uncovered:
        st.markdown("**Uncovered entry points**")
        for cov in uncovered:
            st.markdown(f"- {_entry_display(cov.entry)} — {cov.reason}")
    if parts.unreachable_entries:
        st.markdown("**Entry points in unreachable code**")
        for entry in parts.unreachable_entries:
            st.markdown(f"- {_entry_display(entry)}")
        st.caption(
            "These files are not reachable from any active entry point "
            "through the static call graph — likely dead or dormant code."
        )
    if parts.unclear_entries:
        st.markdown("**Unverified entry-point guesses**")
        for entry in parts.unclear_entries:
            st.markdown(f"- {_entry_display(entry)}")
    if parts.dev_entries:
        with st.expander(
            f"Developer utilities ({len(parts.dev_entries)}) — not app workflows",
            expanded=False,
        ):
            for entry in parts.dev_entries:
                st.markdown(f"- {_entry_display(entry)}")


def _render_limitations_section(
    parts: ProjectArchitecture,
    evidence: ProjectEvidence | None,
) -> None:
    """Limitations: disabled, placeholder, unreachable, unclear features."""
    st.subheader("Limitations & disabled functionality")
    st.caption(
        "Static analysis can only show what the code declares. Items "
        "below are known-weak or unverifiable areas — they are NOT "
        "presented as working application features."
    )

    items: list[str] = []
    if evidence is not None:
        for signal in evidence.placeholder_signals[:12]:
            items.append(f"Placeholder/disabled signal: {signal}")
        for tech, locs in evidence.unreachable_technologies[:8]:
            items.append(
                f"Technology `{tech}` appears only in unreachable code "
                f"({', '.join(locs[:3])})"
            )
        for term in evidence.disabled_feature_terms[:8]:
            items.append(f"Feature term `{term}` has disabled-implementation evidence")
    else:
        items.append("Detailed evidence scan unavailable for this repository.")

    items.append(
        "Flows show statically traced call paths; runtime-only behavior "
        "(dynamic dispatch, plugins, reflection) may be missing."
    )
    items.append(
        "Branch labels come from real conditions in the source "
        "(if/elif/else, try/except, or declared workflow edges); steps "
        "with multiple static call paths but no source condition are "
        "shown sequentially, not as branches."
    )

    for item in items:
        st.markdown(f"- {item}")


def _module_groups(analysis) -> dict[str, list[str]]:
    """Group analysis files into modules using the shared key function."""
    file_paths = sorted(p.file_path for p in analysis.files)
    key_fn = choose_module_key_fn(file_paths)
    groups: dict[str, list[str]] = {}
    for path in file_paths:
        groups.setdefault(key_fn(path), []).append(path)
    return groups


def _split_module_sections(markdown: str) -> list[tuple[str, str]]:
    """Split module-explanation markdown on '## ' headings."""
    sections: list[tuple[str, str]] = []
    title, lines = "", []
    for line in markdown.splitlines():
        if line.startswith("## "):
            if lines or title:
                sections.append((title, "\n".join(lines).strip()))
            title, lines = line[3:].strip(), []
        else:
            lines.append(line)
    if lines or title:
        sections.append((title, "\n".join(lines).strip()))
    return sections


def _render_module_responsibilities(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    explainer_service: ProjectExplainerService,
    repo_result: RepositoryIngestionResult,
    analysis,
) -> None:
    """Render AI-assisted per-module responsibility explanations."""
    st.subheader("Module Responsibilities")
    st.caption(
        "What each major part of the codebase is responsible for, why it "
        "exists, and how it fits into the application."
    )

    _, file_graph, call_graph, call_sites = get_or_build_graphs(
        code_service, dep_service, repo_result
    )
    entry_report = get_entry_point_report(code_service, repo_result)

    def _generate(force: bool):
        return explainer_service.explain_module_responsibilities(
            repo_result,
            analysis,
            file_graph=file_graph,
            call_graph=call_graph,
            call_sites=call_sites,
            entry_report=entry_report,
            force_refresh=force,
        )

    result = run_cached_generation(
        "module_responsibilities",
        "modules_force_refresh",
        repo_result.repository.slug,
        spinner_text="Explaining module responsibilities...",
        generate=_generate,
    )

    groups = _module_groups(analysis)
    file_map = {module: files[0] for module, files in groups.items()}
    if result.error:
        if "GROQ_API_KEY" in result.error:
            st.info(
                "Configure `GROQ_API_KEY` in `.env` for AI-written module "
                "explanations. A static summary is shown below instead."
            )
            _render_static_module_fallback(analysis, groups)
        else:
            st.error(
                f"Module Responsibilities analysis failed: {result.error}"
            )
        return

    sections = _split_module_sections(result.markdown)
    if not sections:
        st.warning("The model returned an empty module explanation.")
        _render_static_module_fallback(analysis, groups)
        return

    for title, body in sections:
        matched_file = _match_module_file(title, file_map)
        with st.expander(title, expanded=len(sections) <= 3):
            st.markdown(body)
            if matched_file and st.button(
                "Browse files in Code Explorer", key=f"mod_open_{title}"
            ):
                open_in_code_explorer(matched_file)

    if st.button("Regenerate module explanations", key="modules_regen"):
        st.session_state["module_responsibilities"]["result"] = None
        st.session_state["modules_force_refresh"] = True
        st.rerun()


def _match_module_file(title: str, file_map: dict[str, str]) -> str | None:
    """Find the module group whose name best matches a section heading."""
    lowered = title.lower()
    for module, path in file_map.items():
        if module.lower() in lowered or lowered in module.lower():
            return path
    return None


def _render_static_module_fallback(analysis, groups: dict[str, list[str]]) -> None:
    """Deterministic module cards used when the AI explanation is unavailable."""
    functions_by_file: dict[str, list[str]] = {}
    classes_by_file: dict[str, list[str]] = {}
    for parsed in analysis.files:
        functions_by_file[parsed.file_path] = [
            f"{f.class_name + '.' if f.class_name else ''}{f.name}"
            for f in parsed.functions[:6]
        ]
        classes_by_file[parsed.file_path] = [c.name for c in parsed.classes[:6]]

    for module, files in sorted(groups.items()):
        funcs: list[str] = []
        cls: list[str] = []
        for f in files[:4]:
            funcs.extend(functions_by_file.get(f, []))
            cls.extend(classes_by_file.get(f, []))
        with st.expander(f"{module} — {len(files)} file(s)"):
            st.caption("Static summary — AI explanation unavailable.")
            st.markdown(
                f"**Files:** {', '.join(f'`{f}`' for f in files[:6]) or '—'}"
            )
            if funcs:
                st.markdown(f"**Key functions:** {', '.join(funcs[:8])}")
            if cls:
                st.markdown(f"**Classes:** {', '.join(cls[:8])}")
            if st.button(
                "Browse in Code Explorer", key=f"fallback_open_{module}"
            ):
                open_in_code_explorer(files[0])
