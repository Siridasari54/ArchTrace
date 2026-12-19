"""Phase 7 lightweight repository insights: hotspots, architecture, reports."""

from repository_intelligence.insights.architecture import (
    build_module_dependency_graph,
    module_key,
)
from repository_intelligence.insights.hotspots import (
    FileHotspot,
    GitHotspotAnalyzer,
    GitHotspotResult,
)
from repository_intelligence.insights.report import build_markdown_report

__all__ = [
    "FileHotspot",
    "GitHotspotAnalyzer",
    "GitHotspotResult",
    "build_markdown_report",
    "build_module_dependency_graph",
    "module_key",
]
