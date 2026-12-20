"""Code Explorer page: folder tree, source viewer, and symbol explanations."""

from __future__ import annotations

from repository_intelligence import (
    CodeIntelligenceService,
    DependencyService,
    RepositoryIngestionResult,
    RepositoryService,
)

from ui.explorer import render_repository_browser
from ui.theme import render_page_header


def render_code_explorer(
    repo_service: RepositoryService,
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Browse the repository tree, search ranked symbols, and inspect source files."""
    render_page_header(
        "Code Explorer",
        "Folder tree, ranked symbol search, references, file dependencies, and on-demand AI explanation.",
        right_badge="Workbench",
    )
    render_repository_browser(
        repo_service,
        repo_result,
        code_service=code_service,
        dep_service=dep_service,
    )
