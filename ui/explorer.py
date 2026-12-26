"""Repository browser: expandable tree and source code viewer (no page header)."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    RepositoryIngestionResult,
    RepositoryIntelligenceError,
    RepositoryService,
    TreeNode,
)

from ui.analysis_inspect import (
    iter_symbol_matches,
    render_reference_panel,
    render_symbol_explanation,
)
from ui.common import get_or_build_graphs


def render_repository_browser(
    service: RepositoryService,
    result: RepositoryIngestionResult,
    *,
    code_service: CodeIntelligenceService | None = None,
    dep_service: DependencyService | None = None,
) -> None:
    """Render a two-pane IDE-style workspace: tree/search and code/inspector."""
    st.caption(
        "Code analysis currently covers Python `.py` files. "
        "Files larger than 1 MiB and ignored directories are excluded."
    )
    tree_col, viewer_col = st.columns([1.05, 2.25], gap="large")

    with tree_col:
        if code_service is not None:
            files_tab, search_tab = st.tabs(["Files", "Search Symbols"])
            with files_tab:
                _render_tree(result.tree.root, result.file_paths)
            with search_tab:
                _render_symbol_search_pane(code_service, result)
        else:
            st.markdown("**Folders & Files**")
            _render_tree(result.tree.root, result.file_paths)

    with viewer_col:
        _render_file_viewer(
            service,
            result,
            code_service=code_service,
            dep_service=dep_service,
        )


def _render_symbol_search_pane(
    code_service: CodeIntelligenceService,
    result: RepositoryIngestionResult,
) -> None:
    """Ranked symbol search pane allowing one-click jump to matching file."""
    query = st.text_input(
        "Symbol name",
        placeholder="e.g., Auth, router, parse",
        key="explorer_symbol_query",
    )
    if not query.strip():
        st.caption("Ranks exact matches and production code ahead of tests.")
        return
    matches = code_service.search_symbols(result.repository.slug, query)
    if not matches:
        st.info(f"No symbols matching `{query.strip()}`.")
        return
    st.caption(f"{len(matches)} ranked match(es)")
    for idx, match in enumerate(matches[:20]):
        qualified = (
            f"{match.class_name}.{match.name}" if match.class_name else match.name
        )
        label = f"{qualified} ({match.file_path}:{match.start_line})"
        if st.button(
            label,
            key=f"sym_jump_{idx}_{match.file_path}_{match.start_line}_{qualified}",
            use_container_width=True,
        ):
            st.session_state["explorer_file"] = match.file_path
            st.session_state["explorer_target_line"] = match.start_line
            st.session_state["explorer_target_file"] = match.file_path
            st.session_state.pop("explorer_show_full_file", None)
            st.rerun()


def _render_tree(root: TreeNode, file_paths: list[str]) -> None:
    """Render the repository tree with expandable directories and file buttons."""
    selected = st.session_state.get("explorer_file") or (
        file_paths[0] if file_paths else None
    )
    if not file_paths:
        st.info("No supported Python files were found in this repository.")
        return

    with st.expander(f"{root.name}/", expanded=True):
        for child in root.children:
            _render_tree_node(child, selected)


def _render_tree_node(node: TreeNode, selected_file: str | None) -> None:
    """Recursively render a directory expander or a selectable file button."""
    if node.is_dir:
        with st.expander(f"{node.name}/"):
            for child in node.children:
                _render_tree_node(child, selected_file)
        return

    is_selected = node.relative_path == selected_file
    if st.button(
        node.name,
        key=f"tree_file_{node.relative_path}",
        type="primary" if is_selected else "secondary",
        use_container_width=True,
    ):
        st.session_state["explorer_file"] = node.relative_path
        st.session_state.pop("explorer_target_line", None)
        st.session_state.pop("explorer_target_file", None)
        st.session_state.pop("explorer_show_full_file", None)


def _source_window(
    content: str,
    target_line: int,
) -> tuple[str, int, int]:
    """Return a bounded, numbered source window centered near a target line."""
    lines = content.splitlines()
    line_count = len(lines)
    target_line = max(1, min(target_line, line_count))
    first_line = max(1, target_line - 20)
    last_line = min(line_count, target_line + 35)
    window = "\n".join(
        f"{line_number:5d} | {lines[line_number - 1]}"
        for line_number in range(first_line, last_line + 1)
    )
    return window, first_line, last_line


def _render_file_viewer(
    service: RepositoryService,
    result: RepositoryIngestionResult,
    *,
    code_service: CodeIntelligenceService | None = None,
    dep_service: DependencyService | None = None,
) -> None:
    """Display the source code of the currently selected file."""
    st.markdown("**Source Code**")
    if not result.file_paths:
        return

    selected_file = st.session_state.get("explorer_file") or result.file_paths[0]
    if selected_file not in result.file_paths:
        selected_file = result.file_paths[0]
        st.session_state["explorer_file"] = selected_file

    try:
        file_data = service.read_file(result.local_path, selected_file)
    except RepositoryIntelligenceError as exc:
        st.error(f"Could not read `{selected_file}`: {exc}")
        return

    st.caption(
        f"`{file_data.relative_path}` · {file_data.line_count} lines"
    )
    target_file = st.session_state.get("explorer_target_file")
    target_line = st.session_state.get("explorer_target_line")
    show_full = st.session_state.get("explorer_show_full_file") is True

    if (
        target_file == selected_file
        and isinstance(target_line, int)
        and 1 <= target_line <= file_data.line_count
        and not show_full
    ):
        focused, first_line, last_line = _source_window(
            file_data.content,
            target_line,
        )
        st.caption(
            f"Focused around line {target_line} "
            f"(showing lines {first_line}-{last_line})."
        )
        st.code(focused, language="python", line_numbers=False)
        if st.button(
            "Show full file",
            key=f"explorer_full_{selected_file}",
        ):
            st.session_state["explorer_show_full_file"] = True
            st.rerun()
    else:
        st.code(file_data.content, language="python", line_numbers=True)

    if code_service is not None and dep_service is not None:
        _render_file_symbol_explainer(
            code_service, dep_service, result, selected_file
        )


def _render_file_symbol_explainer(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    result: RepositoryIngestionResult,
    file_path: str,
) -> None:
    """Tabbed inspector below source code: symbols, references, deps, AI explain."""
    try:
        analysis, file_graph, _, _ = get_or_build_graphs(
            code_service, dep_service, result
        )
    except RepositoryIntelligenceError:
        return
    matches = [
        m for m in iter_symbol_matches(analysis) if m.file_path == file_path
    ]
    deps = dep_service.get_file_dependencies(file_graph, file_path)

    sym_tab, ref_tab, dep_tab, ai_tab = st.tabs(
        [
            f"Symbols ({len(matches)})",
            "References",
            f"Dependencies ({len(deps.imports) + len(deps.imported_by)})",
            "AI Explain",
        ]
    )

    with sym_tab:
        if not matches:
            st.caption("No top-level functions, classes, or methods parsed in this file.")
        else:
            st.dataframe(
                [
                    {
                        "Type": m.symbol_type,
                        "Symbol": f"{m.class_name}.{m.name}" if m.class_name else m.name,
                        "Lines": f"{m.start_line}-{m.end_line}",
                        "Signature": m.signature,
                    }
                    for m in matches
                ],
                use_container_width=True,
                hide_index=True,
            )

    with ref_tab:
        if not matches:
            st.caption("No symbols available in this file to find references for.")
        else:
            ref_options = {
                f"{m.class_name + '.' if m.class_name else ''}{m.name} (L{m.start_line})": m
                for m in matches
            }
            ref_sel = st.selectbox(
                "Find references for",
                options=list(ref_options),
                key=f"explorer_ref_sel_{file_path}",
            )
            render_reference_panel(
                code_service,
                result,
                ref_options[ref_sel].name,
                key_prefix=f"explorer_ref_{file_path}",
                class_name=ref_options[ref_sel].class_name,
            )

    with dep_tab:
        d1, d2 = st.columns(2)
        with d1:
            st.markdown(f"**Imports ({len(deps.imports)})**")
            if deps.imports:
                for idx, imp_path in enumerate(deps.imports):
                    if st.button(imp_path, key=f"dep_imp_{file_path}_{idx}_{imp_path}"):
                        st.session_state["explorer_file"] = imp_path
                        st.session_state.pop("explorer_target_line", None)
                        st.session_state.pop("explorer_target_file", None)
                        st.session_state.pop("explorer_show_full_file", None)
                        st.rerun()
            else:
                st.caption("No internal Python imports.")
        with d2:
            st.markdown(f"**Imported by ({len(deps.imported_by)})**")
            if deps.imported_by:
                for idx, rev_path in enumerate(deps.imported_by):
                    if st.button(rev_path, key=f"dep_rev_{file_path}_{idx}_{rev_path}"):
                        st.session_state["explorer_file"] = rev_path
                        st.session_state.pop("explorer_target_line", None)
                        st.session_state.pop("explorer_target_file", None)
                        st.session_state.pop("explorer_show_full_file", None)
                        st.rerun()
            else:
                st.caption("No internal files import this file.")

    with ai_tab:
        if not matches:
            st.caption("No symbols available in this file to explain.")
            return
        options = {
            f"{m.symbol_type}: "
            f"{m.class_name + '.' if m.class_name else ''}{m.name} "
            f"(lines {m.start_line}-{m.end_line})": m
            for m in matches
        }
        selected = st.selectbox(
            "Symbol",
            options=list(options),
            key=f"explorer_symbol_{file_path}",
        )
        render_symbol_explanation(
            code_service,
            dep_service,
            result,
            options[selected],
            key_prefix=f"explorer_{file_path}",
        )
