"""Documentation-reading tool so the agent can inspect README and Markdown docs."""

from __future__ import annotations

import json
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from langchain_core.tools import tool

from repository_intelligence.core.exceptions import RepositoryIntelligenceError

if TYPE_CHECKING:
    from repository_intelligence.agent.tools import RepositoryToolContext

_DOC_SUFFIXES = {".md", ".markdown", ".txt", ".rst"}
_MAX_CHARS = 8000


def build_documentation_tools(context: RepositoryToolContext) -> list:
    """Create the read_documentation tool bound to the active repository."""

    @tool
    def read_documentation(relative_path: str = "README.md") -> str:
        """Read a documentation file (README, Markdown, or text) in the repository.

        Use this for project-level questions about purpose, setup, or features.
        Only .md, .markdown, .txt, and .rst files are allowed.

        Args:
            relative_path: Repository-relative path, e.g. 'README.md' or 'docs/guide.md'.
        """
        path = relative_path.strip()
        suffix = PurePosixPath(path.replace("\\", "/")).suffix.lower()
        if suffix not in _DOC_SUFFIXES:
            return json.dumps(
                {"error": f"Unsupported documentation type '{suffix}'. "
                 "Only .md, .markdown, .txt, and .rst files are allowed."}
            )
        try:
            file_data = context.file_reader.read_file(context.repo_path, path)
        except RepositoryIntelligenceError as exc:
            return json.dumps({"error": str(exc)})
        except Exception as exc:
            return json.dumps({"error": f"read_documentation failed: {exc}"})

        content = file_data.content
        truncated = len(content) > _MAX_CHARS
        if truncated:
            content = content[:_MAX_CHARS] + "\n... [truncated]"
        return json.dumps(
            {
                "file_path": file_data.relative_path,
                "line_count": file_data.line_count,
                "truncated": truncated,
                "content": content,
            },
            indent=2,
        )

    return [read_documentation]
