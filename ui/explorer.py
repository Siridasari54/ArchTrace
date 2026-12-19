"""Repository browser: expandable tree and source code viewer (no page header)."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    RepositoryIngestionResult,
    RepositoryIntelligenceError,
    RepositoryService,
    TreeNode,
)


def render_repository_browser(
    service: RepositoryService,
    result: RepositoryIngestionResult,
) -> None:
    """Render the folder tree and a viewer for the selected Python file."""
    tree_col, viewer_col = st.columns([1, 2], gap="large")

    with tree_col:
        st.markdown("**Folders & Files**")
        _render_tree(result.tree.root, result.file_paths)

    with viewer_col:
        _render_file_viewer(service, result)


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


def _render_file_viewer(
    service: RepositoryService,
    result: RepositoryIngestionResult,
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
    st.code(file_data.content, language="python", line_numbers=True)
