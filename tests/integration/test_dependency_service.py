"""Integration tests for Phase 3 DependencyService."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.services.code_intelligence_service import (
    CodeIntelligenceService,
)
from repository_intelligence.services.dependency_service import DependencyService


def test_dependency_service_end_to_end(tmp_path: Path) -> None:
    repo = tmp_path / "sample-repo"
    (repo / "services").mkdir(parents=True)
    (repo / "utils.py").write_text(
        "def normalize(text: str) -> str:\n    return text.strip().lower()\n",
        encoding="utf-8",
    )
    (repo / "services" / "auth.py").write_text(
        "from utils import normalize\n\n"
        "def login(username: str) -> bool:\n"
        "    return normalize(username) == 'admin'\n",
        encoding="utf-8",
    )

    settings = RepositorySettings(metadata_db_path=tmp_path / "repomind.db")
    code_service = CodeIntelligenceService(settings)
    dep_service = DependencyService(settings)

    analysis = code_service.analyze_repository(repo, repository_slug="sample")
    file_graph = dep_service.build_file_dependency_graph(analysis)
    deps = dep_service.get_file_dependencies(file_graph, "services/auth.py")
    assert deps.imports == ("utils.py",)

    call_graph, call_sites = dep_service.build_call_graph(repo, analysis)
    assert len(call_sites) >= 1
    callers = dep_service.get_callers(call_graph, "normalize")
    assert [c.name for c in callers] == ["login"]
    callees = dep_service.get_callees(call_graph, "login")
    assert [c.name for c in callees] == ["normalize"]
