"""Tests for Phase 4 repository investigation tools and Groq configuration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from repository_intelligence.agent.llm import create_groq_llm
from repository_intelligence.agent.tools import (
    RepositoryToolContext,
    build_repository_tools,
)
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import AgentConfigurationError
from repository_intelligence.ingestion.file_reader import SafeFileReader
from repository_intelligence.services.code_intelligence_service import (
    CodeIntelligenceService,
)
from repository_intelligence.services.dependency_service import DependencyService


def _create_tool_context(tmp_path: Path) -> RepositoryToolContext:
    repo = tmp_path / "repo"
    (repo / "services").mkdir(parents=True)
    (repo / "models").mkdir(parents=True)

    (repo / "models" / "user.py").write_text(
        "class User:\n"
        "    def __init__(self, name: str) -> None:\n"
        "        self.name = name\n",
        encoding="utf-8",
    )
    (repo / "services" / "auth.py").write_text(
        "from models.user import User\n\n"
        "def authenticate(name: str) -> User:\n"
        "    return User(name)\n",
        encoding="utf-8",
    )
    (repo / "app.py").write_text(
        "from services.auth import authenticate\n\n"
        "def main() -> None:\n"
        "    authenticate('alice')\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text(
        "# Demo App\n\nThis project authenticates users via services/auth.py.\n",
        encoding="utf-8",
    )

    settings = RepositorySettings(metadata_db_path=tmp_path / "repomind.db")
    code_service = CodeIntelligenceService(settings)
    dep_service = DependencyService(settings)
    analysis = code_service.analyze_repository(repo, repository_slug="octocat__repo")
    file_graph = dep_service.build_file_dependency_graph(analysis)
    call_graph, _ = dep_service.build_call_graph(repo, analysis)

    return RepositoryToolContext(
        repo_path=repo,
        repository_slug="octocat__repo",
        analysis=analysis,
        file_graph=file_graph,
        call_graph=call_graph,
        code_service=code_service,
        dependency_service=dep_service,
        file_reader=SafeFileReader(settings),
    )


def test_create_groq_llm_raises_clear_error_when_api_key_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "repository_intelligence.agent.llm.load_dotenv", lambda *a, **k: False
    )

    with pytest.raises(AgentConfigurationError, match="GROQ_API_KEY"):
        create_groq_llm(RepositorySettings())


def test_repository_tools_execute_against_phase_2_and_3_services(
    tmp_path: Path,
) -> None:
    ctx = _create_tool_context(tmp_path)
    tools = {t.name: t for t in build_repository_tools(ctx)}

    assert set(tools) == {
        "get_repo_overview",
        "list_entry_points",
        "search_code",
        "search_symbol",
        "find_references",
        "get_file_content",
        "get_function_details",
        "get_callers",
        "get_callees",
        "get_dependencies",
        "trace_execution_flow",
        "read_documentation",
    }

    overview_data = json.loads(tools["get_repo_overview"].invoke({}))
    assert overview_data["stats"]["python_files"] == 3
    assert "services" in overview_data["top_level_directories"]

    code_hits = json.loads(tools["search_code"].invoke({"query": "authenticate"}))
    assert code_hits["count"] >= 2

    ep_data = json.loads(tools["list_entry_points"].invoke({}))
    assert "entry_points" in ep_data

    search_data = json.loads(tools["search_symbol"].invoke({"query": "auth"}))
    assert search_data["count"] == 1
    assert search_data["matches"][0]["file_path"] == "services/auth.py"

    refs_data = json.loads(tools["find_references"].invoke({"symbol_name": "authenticate"}))
    assert refs_data["count"] == 2

    file_data = json.loads(
        tools["get_file_content"].invoke(
            {"relative_path": "services/auth.py", "start_line": 1, "end_line": 10}
        )
    )
    assert "def authenticate" in file_data["content"]

    traversal_err = json.loads(
        tools["get_file_content"].invoke({"relative_path": "../secret.txt"})
    )
    assert "error" in traversal_err

    fn_data = json.loads(
        tools["get_function_details"].invoke({"function_name": "authenticate"})
    )
    assert fn_data["count"] == 1
    assert fn_data["functions"][0]["return_annotation"] == "User"

    callers_data = json.loads(
        tools["get_callers"].invoke({"function_name": "authenticate"})
    )
    assert callers_data["callers"][0]["name"] == "main"

    callees_data = json.loads(
        tools["get_callees"].invoke({"function_name": "main"})
    )
    assert callees_data["callees"][0]["name"] == "authenticate"

    deps_data = json.loads(
        tools["get_dependencies"].invoke({"file_path": "services/auth.py"})
    )
    assert deps_data["imports"] == ["models/user.py"]
    assert deps_data["imported_by"] == ["app.py"]

    flow_data = json.loads(
        tools["trace_execution_flow"].invoke({"function_name": "authenticate"})
    )
    assert "app.py::main -> services/auth.py::authenticate" in flow_data["caller_paths"]

    doc_data = json.loads(tools["read_documentation"].invoke({}))
    assert "Demo App" in doc_data["content"]

    bad_doc = json.loads(
        tools["read_documentation"].invoke({"relative_path": "services/auth.py"})
    )
    assert "error" in bad_doc


def test_get_file_content_blocks_sensitive_files(tmp_path: Path) -> None:
    """Agent tools must not read .env, keys, or other sensitive files."""
    ctx = _create_tool_context(tmp_path)
    repo = ctx.repo_path
    (repo / ".env").write_text("GROQ_API_KEY=secret\n", encoding="utf-8")
    (repo / "server.pem").write_text("pem-data", encoding="utf-8")

    tools = {t.name: t for t in build_repository_tools(ctx)}
    for rel in (".env", "server.pem"):
        data = json.loads(tools["get_file_content"].invoke({"relative_path": rel}))
        assert "error" in data
        assert "sensitive" in data["error"]
        assert "GROQ_API_KEY=secret" not in json.dumps(data)
