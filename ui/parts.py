"""Project Parts page: system architecture + end-to-end workflows."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    ProjectExplainerService,
    RepositoryIngestionResult,
)
from repository_intelligence.analysis.app_architecture import (
    ApplicationArchitecture,
    ArchNode,
    build_application_architecture,
)
from repository_intelligence.analysis.architecture_dot import (
    render_flow_dot,
    render_system_dot,
)
from repository_intelligence.analysis.system_architecture import (
    ArchComponent,
    SystemArchitecture,
    build_system_architecture,
)
from repository_intelligence.insights.architecture import choose_module_key_fn

from ui.common import (
    get_or_build_graphs,
    open_in_code_explorer,
)
from ui.entry_points import get_entry_point_report
from ui.explainer import run_cached_generation
from ui.theme import badge_html, render_page_header

_NODE_KIND_BADGE = {
    "start": ("Entry", "info"),
    "stage": ("Processing", "neutral"),
    "external": ("External API", "warn"),
    "storage": ("Storage / DB", "ok"),
    "output": ("Output", "info"),
}

_ROLE_BADGE = {
    "entry_point": ("Entry point", "info"),
    "user_interface": ("User interface", "warn"),
    "api_layer": ("API / web layer", "info"),
    "ai_workflow": ("AI / ML", "warn"),
    "core_logic": ("Core logic", "neutral"),
    "storage": ("Storage / DB", "ok"),
    "external": ("External", "warn"),
}

_STEP_ROLE_TEXT = {
    "start": "This is where execution begins — the trigger that starts the workflow.",
    "stage": "A processing step reached by tracing calls from the entry point.",
    "external": "An external service or API the code calls out to.",
    "storage": "A database, cache, or file-storage interaction.",
    "output": "The final result returned to the user or caller.",
}


def _get_architecture(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
) -> tuple[object, ApplicationArchitecture, SystemArchitecture]:
    """Return (analysis, workflow architecture, system architecture)."""
    analysis, file_graph, call_graph, call_sites = get_or_build_graphs(
        code_service, dep_service, repo_result
    )
    slug = repo_result.repository.slug
    cached = st.session_state.get("arch_bundle")
    if (
        cached is not None
        and cached.get("slug") == slug
        and cached.get("path") == repo_result.local_path.resolve()
        and "system_architecture" in cached
    ):
        return (
            analysis,
            cached["architecture"],
            cached["system_architecture"],
        )

    with st.spinner("Tracing application workflows..."):
        entry_report = get_entry_point_report(code_service, repo_result)
        architecture = build_application_architecture(
            repo_result,
            analysis,
            file_graph=file_graph,
            call_graph=call_graph,
            call_sites=call_sites,
            entry_report=entry_report,
        )
        system_architecture = build_system_architecture(
            repo_result,
            analysis,
            file_graph=file_graph,
            call_graph=call_graph,
            call_sites=call_sites,
            entry_report=entry_report,
        )
    st.session_state["arch_bundle"] = {
        "slug": slug,
        "path": repo_result.local_path.resolve(),
        "architecture": architecture,
        "system_architecture": system_architecture,
    }
    return analysis, architecture, system_architecture


def render_project_parts_page(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    explainer_service: ProjectExplainerService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render the interactive architecture explorer and module guide."""
    render_page_header(
        "Project Parts",
        "How the application is structured and how it works end-to-end: "
        "components, entry points, processing stages, data stores, "
        "external services, and module responsibilities.",
        right_badge="Architecture",
    )
    analysis, architecture, system_architecture = _get_architecture(
        code_service, dep_service, repo_result
    )

    _render_system_architecture_section(system_architecture)
    st.divider()
    _render_workflow_section(architecture)
    st.divider()
    _render_module_responsibilities(
        code_service,
        dep_service,
        explainer_service,
        repo_result,
        analysis,
    )


def _render_system_architecture_section(
    system_architecture: SystemArchitecture,
) -> None:
    """Render the structural component diagram with an inspector."""
    st.subheader("System Architecture")
    st.caption(
        "The repository's major components and how they depend on each "
        "other — structure, not execution order. Edges labeled "
        "\"N imports\" are module dependencies; \"N call sites\" are "
        "external/storage interactions detected in the code."
    )
    if not system_architecture.components:
        st.info(
            "No components could be identified. "
            + (" ".join(system_architecture.notes) if system_architecture.notes else "")
        )
        return
    for note in system_architecture.notes:
        st.caption(f"Note: {note}")

    labels = {c.component_id: c.label for c in system_architecture.components}
    options = ["(select a component)", *[c.component_id for c in system_architecture.components]]
    display = [
        labels.get(cid, cid) if cid != "(select a component)" else cid
        for cid in options
    ]
    selected_label = st.selectbox(
        "Inspect component",
        options=display,
        key="sysarch_inspect",
    )
    selected_id = options[display.index(selected_label)]
    highlight = None if selected_id == "(select a component)" else selected_id

    dot = render_system_dot(system_architecture, highlight_component_id=highlight)
    st.graphviz_chart(dot, width="stretch")

    if highlight is not None:
        component = next(
            c for c in system_architecture.components if c.component_id == highlight
        )
        _render_component_detail(component, system_architecture)


def _render_component_detail(
    component: ArchComponent,
    architecture: SystemArchitecture,
) -> None:
    """Inspector panel for a selected architecture component."""
    role_label, role_tone = _ROLE_BADGE.get(component.role, ("Component", "neutral"))
    confidence_tone = "ok" if component.confidence == "confirmed" else "info"
    st.markdown(
        f'{badge_html(component.label, "info")} {badge_html(role_label, role_tone)} '
        f'{badge_html(component.confidence, confidence_tone)}',
        unsafe_allow_html=True,
    )
    st.markdown(component.detail)

    connected = sorted(
        {
            e.dst if e.src == component.component_id else e.src
            for e in architecture.edges
            if component.component_id in (e.src, e.dst)
        }
        - {component.component_id}
    )
    if connected:
        by_id = {c.component_id: c for c in architecture.components}
        names = [
            f"{by_id[cid].label} ({'calls' if any(e.src == component.component_id and e.dst == cid and e.kind == 'calls' for e in architecture.edges) else 'imports'})"
            for cid in connected
            if cid in by_id
        ]
        if names:
            st.markdown(f"**Connected to:** {', '.join(names)}")

    if component.entry_kinds:
        st.markdown(f"**Entry points:** {', '.join(component.entry_kinds)}")
    if component.functions:
        st.markdown("**Key functions:**")
        for fn in component.functions[:6]:
            st.markdown(f"- `{fn}`")
    if component.classes:
        st.markdown(f"**Classes:** {', '.join(component.classes[:8])}")
    if component.imports:
        st.markdown(f"**Third-party imports:** {', '.join(component.imports)}")
    if component.external_calls:
        st.markdown("**External calls:**")
        for call in component.external_calls[:6]:
            st.markdown(f"- `{call}`")
    if component.storage_calls:
        st.markdown("**Storage calls:**")
        for call in component.storage_calls[:6]:
            st.markdown(f"- `{call}`")
    if component.files:
        st.markdown("**Files:**")
        for path in component.files[:8]:
            st.markdown(f"- `{path}`")
        if st.button(
            "Open first file in Code Explorer",
            key=f"sysarch_open_{component.component_id}",
        ):
            open_in_code_explorer(component.files[0])


def _render_workflow_section(architecture: ApplicationArchitecture) -> None:
    """Render per-entry-point end-to-end workflow diagrams."""
    st.subheader("End-to-End Workflows")
    st.caption(
        "Each diagram traces one real workflow from a detected entry point "
        "through the functions it calls, in execution order. Blue = trigger, "
        "gray = processing, orange = external API, green = storage, purple = "
        "output (inferred). Dashed nodes mark inferred endpoints. Select a "
        "node to inspect what happens at that step."
    )
    if not architecture.flows:
        st.info(
            "No executable workflows could be traced for this repository. "
            + (" ".join(architecture.notes) if architecture.notes else "")
        )
    for note in architecture.notes:
        st.caption(f"Note: {note}")

    for flow in architecture.flows:
        st.markdown(f"**{flow.title}**")
        node_labels = {n.node_id: n.label for n in flow.nodes}
        options = ["(select a component)", *[n.node_id for n in flow.nodes]]
        display = [
            node_labels.get(oid, oid) if oid != "(select a component)" else oid
            for oid in options
        ]
        selected_label = st.selectbox(
            "Inspect step",
            options=display,
            key=f"arch_inspect_{flow.flow_id}",
        )
        selected_id = options[display.index(selected_label)]
        highlight = None if selected_id == "(select a component)" else selected_id

        dot = render_flow_dot(flow, highlight_node_id=highlight)
        st.graphviz_chart(dot, width="stretch")

        if highlight is not None:
            node = next(n for n in flow.nodes if n.node_id == highlight)
            _render_step_detail(node, flow)


def _flow_neighbors(flow, node_id: str) -> tuple[list[str], list[str]]:
    """Return (predecessor labels, successor labels) for a flow node."""
    by_id = {n.node_id: n.label for n in flow.nodes}
    preds = [
        by_id.get(e.src, e.src)
        for e in flow.edges
        if e.dst == node_id and e.src in by_id
    ]
    succs = [
        by_id.get(e.dst, e.dst)
        for e in flow.edges
        if e.src == node_id and e.dst in by_id
    ]
    return preds, succs


def _render_step_detail(node: ArchNode, flow) -> None:
    """Step inspector: what/why/input/processing/output/next for a node."""
    kind_label, kind_tone = _NODE_KIND_BADGE.get(node.kind, ("Component", "neutral"))
    confidence_tone = "ok" if node.confidence == "confirmed" else (
        "info" if node.confidence == "traced" else "warn"
    )
    st.markdown(
        f'{badge_html(node.label, "info")} {badge_html(kind_label, kind_tone)} '
        f'{badge_html(node.confidence, confidence_tone)}',
        unsafe_allow_html=True,
    )

    preds, succs = _flow_neighbors(flow, node.node_id)

    st.markdown("**What happens**")
    st.markdown(node.detail)
    st.markdown(f"**Why this step exists**  \n{_STEP_ROLE_TEXT.get(node.kind, '')}")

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
        loc = f"`{node.file_path}:{node.line_number}`" if node.line_number else f"`{node.file_path}`"
        st.markdown(f"**Implementation:** {loc}")
        if st.button(
            f"Open `{node.file_path}` in Code Explorer",
            key=f"arch_open_{flow.flow_id}_{node.node_id}",
        ):
            open_in_code_explorer(node.file_path)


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
        else:
            st.error(result.error)
        _render_static_module_fallback(analysis, groups)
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
