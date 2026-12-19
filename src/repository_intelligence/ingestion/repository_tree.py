"""Readable and structured repository directory tree generation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import PurePosixPath

from repository_intelligence.core.models import RepositoryTree, TreeNode


class RepositoryTreeGenerator:
    """Build a deterministic structured and formatted repository tree."""

    def build_from_paths(
        self,
        root_name: str,
        relative_paths: Sequence[str],
    ) -> RepositoryTree:
        """Build a RepositoryTree from deterministic repository-relative paths."""
        clean_root = root_name.strip() or "repository"
        tree_dict: dict[str, dict] = {}

        for raw_path in sorted(set(relative_paths)):
            parts = [part for part in PurePosixPath(raw_path).parts if part not in {"", "."}]
            if not parts:
                continue
            cursor = tree_dict
            for index, part in enumerate(parts):
                is_last = index == len(parts) - 1
                if part not in cursor:
                    cursor[part] = {} if not is_last else {"__file__": True}
                elif is_last and cursor[part] is not None and "__file__" not in cursor[part]:
                    cursor[part]["__file__"] = True
                cursor = cursor[part]

        root_node = self._to_tree_node(
            name=clean_root,
            relative_path="",
            subtree=tree_dict,
            is_dir=True,
        )
        rendered = self._render_tree(root_node)
        return RepositoryTree(root_name=clean_root, root=root_node, rendered=rendered)

    def _to_tree_node(
        self,
        *,
        name: str,
        relative_path: str,
        subtree: dict[str, dict],
        is_dir: bool,
    ) -> TreeNode:
        if not is_dir:
            return TreeNode(name=name, relative_path=relative_path, is_dir=False)

        children_items: list[tuple[bool, str, dict[str, dict]]] = []
        for child_name, child_map in subtree.items():
            if child_name == "__file__":
                continue
            child_is_dir = "__file__" not in child_map or len(child_map) > 1
            children_items.append((child_is_dir, child_name, child_map))

        children_items.sort(key=lambda item: (not item[0], item[1].lower(), item[1]))
        children = tuple(
            self._to_tree_node(
                name=child_name,
                relative_path=(
                    f"{relative_path}/{child_name}" if relative_path else child_name
                ),
                subtree=child_map,
                is_dir=child_is_dir,
            )
            for child_is_dir, child_name, child_map in children_items
        )
        return TreeNode(
            name=name,
            relative_path=relative_path,
            is_dir=True,
            children=children,
        )

    def _render_tree(self, root: TreeNode) -> str:
        lines = [f"{root.name}/"]
        self._append_children_lines(root.children, prefix="", lines=lines)
        return "\n".join(lines)

    def _append_children_lines(
        self,
        children: tuple[TreeNode, ...],
        *,
        prefix: str,
        lines: list[str],
    ) -> None:
        total = len(children)
        for index, child in enumerate(children):
            is_last = index == total - 1
            connector = "└── " if is_last else "├── "
            suffix = "/" if child.is_dir else ""
            lines.append(f"{prefix}{connector}{child.name}{suffix}")
            if child.is_dir and child.children:
                child_prefix = f"{prefix}{'    ' if is_last else '│   '}"
                self._append_children_lines(
                    child.children,
                    prefix=child_prefix,
                    lines=lines,
                )
