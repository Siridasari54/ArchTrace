"""Tests for Groq-backed project explanation generation (mocked LLM)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import AgentConfigurationError
from repository_intelligence.explainer import (
    ProjectEvidence,
    ProjectExplainer,
    collect_project_evidence,
)

from .conftest import (
    build_analysis,
    build_ingestion_result,
    seed_dead_langgraph_repo,
    seed_live_langgraph_repo,
    seed_repo,
)


class _FakeLLM:
    """Minimal stand-in for ChatGroq returning canned content."""

    def __init__(self, content: str) -> None:
        self._content = content
        self.prompts: list[str] = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)
        return SimpleNamespace(content=self._content)


class _SequenceLLM:
    """LLM stand-in returning a different response per invoke call."""

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)
        return self._responses.pop(0)


_GUIDE_MD = (
    "## What is this project?\nA demo app.\n\n"
    "## Who uses it and what can they do?\nDevelopers use it.\n\n"
    "## How does it work?\nIt processes requests.\n\n"
    "## Technologies and why they are used\nPython and SQLite.\n\n"
    "## Limitations and unfinished parts\nNone detected.\n"
)


def _evidence(tmp_path: Path) -> ProjectEvidence:
    repo_dir = tmp_path / "sample-app"
    seed_repo(repo_dir)
    return collect_project_evidence(
        build_ingestion_result(repo_dir), build_analysis(repo_dir)
    )


def test_explain_returns_markdown_and_sends_evidence(tmp_path: Path) -> None:
    llm = _FakeLLM("## A. Project Overview\nA demo app.\n")
    explainer = ProjectExplainer(RepositorySettings(), llm=llm)

    result = explainer.explain(_evidence(tmp_path))

    assert "Project Overview" in result
    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "Repository evidence (JSON):" in prompt
    payload = json.loads(prompt.split("Repository evidence (JSON):")[1])
    assert payload["repository"] == "octocat__sample-app"
    assert payload["python_files"] > 0
    assert "models.user" in payload["top_imported_modules"]
    assert payload["readme_excerpt"]


def test_explain_raises_on_empty_response(tmp_path: Path) -> None:
    explainer = ProjectExplainer(RepositorySettings(), llm=_FakeLLM("   "))

    with pytest.raises(ValueError, match="empty"):
        explainer.explain(_evidence(tmp_path))


def test_explain_onboarding_returns_guide_with_reading_order(tmp_path: Path) -> None:
    llm = _FakeLLM("## 1. What This Project Does\nA demo app.\n")
    explainer = ProjectExplainer(RepositorySettings(), llm=llm)

    result = explainer.explain_onboarding(_evidence(tmp_path))

    assert "What This Project Does" in result
    prompt = llm.prompts[0]
    assert "onboarding guide" in prompt
    payload = json.loads(prompt.split("Repository evidence (JSON):")[1])
    assert "detected_entry_points" in payload
    assert "key_functions" in payload


def test_explain_onboarding_raises_on_empty_response(tmp_path: Path) -> None:
    explainer = ProjectExplainer(RepositorySettings(), llm=_FakeLLM(""))

    with pytest.raises(ValueError, match="empty"):
        explainer.explain_onboarding(_evidence(tmp_path))


def test_explain_guide_returns_single_merged_guide(tmp_path: Path) -> None:
    llm = _FakeLLM(_GUIDE_MD)
    explainer = ProjectExplainer(RepositorySettings(), llm=llm)

    result = explainer.explain_guide(_evidence(tmp_path))

    assert "What is this project?" in result
    prompt = llm.prompts[0]
    assert "project guide" in prompt
    for section in (
        "What is this project?",
        "Who uses it and what can they do?",
        "How does it work?",
        "Technologies and why they are used",
        "Limitations and unfinished parts",
    ):
        assert section in prompt
    assert "execution_flows" in prompt
    payload = json.loads(prompt.split("Repository evidence (JSON):")[1])
    assert "detected_entry_points" in payload
    assert "execution_flows" in payload
    assert "module_connections" in payload
    assert "user_features" in payload
    assert "reachable_technology_usage" in payload
    assert "unreachable_technologies" in payload
    assert "docstrings" in payload
    assert "integration_calls" in payload
    assert "code_excerpts" in payload
    assert "placeholder_signals" in payload


def test_explain_guide_raises_on_empty_response(tmp_path: Path) -> None:
    explainer = ProjectExplainer(RepositorySettings(), llm=_FakeLLM("  "))

    with pytest.raises(ValueError, match="empty"):
        explainer.explain_guide(_evidence(tmp_path))


def test_explain_guide_repairs_invalid_response_once(tmp_path: Path) -> None:
    """An invalid first response triggers exactly one bounded repair."""
    llm = _SequenceLLM(
        [
            "## What is this project?\nOnly one section.\n",
            _GUIDE_MD,
        ]
    )
    explainer = ProjectExplainer(RepositorySettings(), llm=llm)

    result = explainer.explain_guide(_evidence(tmp_path))

    assert "What is this project?" in result
    assert len(llm.prompts) == 2
    assert "incomplete" in llm.prompts[1].lower()


def test_explain_guide_raises_after_failed_repair(tmp_path: Path) -> None:
    llm = _FakeLLM("## What is this project?\nOnly one section.\n")
    explainer = ProjectExplainer(RepositorySettings(), llm=llm)

    with pytest.raises(ValueError, match="incomplete project guide"):
        explainer.explain_guide(_evidence(tmp_path))

    assert len(llm.prompts) == 2


def test_explain_guide_retries_truncated_response(tmp_path: Path) -> None:
    """finish_reason=length is treated as truncation and retried once."""
    truncated = SimpleNamespace(
        content="## What is this project?\nPartial",
        response_metadata={"finish_reason": "length"},
    )
    complete = SimpleNamespace(
        content=_GUIDE_MD,
        response_metadata={"finish_reason": "stop"},
    )
    llm = _SequenceLLM([truncated, complete])
    explainer = ProjectExplainer(RepositorySettings(), llm=llm)

    result = explainer.explain_guide(_evidence(tmp_path))

    assert "What is this project?" in result
    assert len(llm.prompts) == 2


def test_explain_guide_raises_when_every_response_truncated(
    tmp_path: Path,
) -> None:
    truncated = SimpleNamespace(
        content="## What is this project?\nPartial",
        response_metadata={"finish_reason": "length"},
    )
    llm = _SequenceLLM([truncated, truncated])
    explainer = ProjectExplainer(RepositorySettings(), llm=llm)

    with pytest.raises(ValueError, match="truncated"):
        explainer.explain_guide(_evidence(tmp_path))

    assert len(llm.prompts) == 2


def test_explain_raises_when_llm_client_cannot_be_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(settings):  # noqa: ANN001, ANN202
        raise AgentConfigurationError("Missing GROQ_API_KEY.")

    monkeypatch.setattr(
        "repository_intelligence.explainer.explainer.create_groq_llm", _boom
    )
    explainer = ProjectExplainer(RepositorySettings())

    with pytest.raises(AgentConfigurationError):
        explainer.explain(_evidence(tmp_path))


def test_explain_modules_uses_module_guidance(tmp_path: Path) -> None:
    from repository_intelligence.explainer.models import ModuleEvidence, ModuleFunction

    llm = _FakeLLM("## services\nHandles auth.\n")
    explainer = ProjectExplainer(RepositorySettings(), llm=llm)
    modules = (
        ModuleEvidence(
            name="services",
            files=("services/auth.py",),
            functions=(
                ModuleFunction(
                    name="authenticate",
                    file_path="services/auth.py",
                    line_number=3,
                    signature="def authenticate(username: str)",
                    reachable=True,
                ),
            ),
            classes=("AuthService",),
            imports=("requests",),
            entry_points=("app.py:10 [route_handler] login",),
            external_calls=("external: requests (services/auth.py:8)",),
        ),
    )

    result = explainer.explain_modules(modules)

    assert "Handles auth" in result
    prompt = llm.prompts[0]
    assert "Module evidence (JSON):" in prompt
    payload = json.loads(prompt.split("Module evidence (JSON):")[1])
    assert payload[0]["name"] == "services"
    assert payload[0]["functions"][0]["name"] == "authenticate"
    # Per-function reachability verdict reaches the model payload.
    assert payload[0]["functions"][0]["reachable"] is True
    # Guidance forbids describing unreachable code as active.
    assert "active application flow" in prompt
    assert "Implemented and application-reachable" in prompt
    assert "Implemented but unreachable" in prompt
    assert "Disabled or placeholder" in prompt
    assert "Do not claim that every user request passes through RAGPipeline.query" in prompt
    assert "appears designed to" in prompt


def test_explain_user_features_uses_feature_guidance() -> None:
    import json

    from repository_intelligence.analysis.user_features import FeatureEvidence

    summary = "Returns a report status."
    llm = _FakeLLM(
        json.dumps(
            [{"feature_id": "route-report", "summary": summary}]
        )
    )
    explainer = ProjectExplainer(RepositorySettings(), llm=llm)
    features = (
        FeatureEvidence(
            feature_id="route-report",
            title_hint="Route group /report",
            entry_points=("api/routes.py:10 [route_handler] create_report",),
            entry_kinds=("route_handler",),
            steps=("create_report (api/routes.py:10)",),
            files=("api/routes.py", "services/client.py"),
            external_calls=("httpx (services/client.py:4)",),
            storage_calls=(),
            confidence="confirmed",
            description_evidence=(summary,),
        ),
    )

    result = explainer.explain_user_features(features)

    assert json.loads(result) == [
        {"feature_id": "route-report", "summary": summary}
    ]
    prompt = llm.prompts[0]
    assert "Feature evidence (JSON):" in prompt
    payload = json.loads(prompt.split("Feature evidence (JSON):")[1])
    assert payload[0]["feature_id"] == "route-report"
    assert payload[0]["description_evidence"] == [summary]


def test_explain_user_features_rejects_unsupported_summary() -> None:
    import json

    from repository_intelligence.analysis.user_features import FeatureEvidence

    llm = _FakeLLM(
        json.dumps(
            [{"feature_id": "route-report", "summary": "Deletes all reports."}]
        )
    )
    explainer = ProjectExplainer(RepositorySettings(), llm=llm)
    features = (
        FeatureEvidence(
            feature_id="route-report",
            title_hint="API route /report",
            description_evidence=("Returns a report status.",),
        ),
    )

    result = explainer.explain_user_features(features)

    assert json.loads(result) == [{"feature_id": "route-report", "summary": None}]


def _graphs_evidence(tmp_path: Path, seed, slug: str) -> ProjectEvidence:
    """Collect evidence with real file/call graphs for a seeded repo."""
    from repository_intelligence.analysis.entry_points import (
        detect_entry_points,
    )
    from repository_intelligence.config.settings import RepositorySettings
    from repository_intelligence.services.dependency_service import (
        DependencyService,
    )

    repo_dir = tmp_path / slug.replace("__", "-")
    seed(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug=slug)
    settings = RepositorySettings(metadata_db_path=tmp_path / f"{slug}.db")
    dep = DependencyService(settings=settings)
    file_graph = dep.build_file_dependency_graph(analysis)
    call_graph, call_sites = dep.build_call_graph(repo_dir, analysis)
    return collect_project_evidence(
        ingestion,
        analysis,
        settings=settings,
        file_graph=file_graph,
        call_graph=call_graph,
        call_sites=call_sites,
        entry_report=detect_entry_points(ingestion, settings=settings),
    )


def test_guide_payload_excludes_unreachable_langgraph(tmp_path: Path) -> None:
    """Dead LangGraph entries are filtered out of guide evidence."""
    from repository_intelligence.explainer.explainer import (
        _guide_evidence_payload,
    )

    evidence = _graphs_evidence(
        tmp_path, seed_dead_langgraph_repo, "octocat__dead-wf"
    )

    payload = _guide_evidence_payload(evidence)

    assert all(
        "dead/" not in ep for ep in payload["detected_entry_points"]
    )
    assert "langgraph.graph" in payload["unreachable_technologies"]
    assert any("dead/graph.py" in s for s in evidence.placeholder_signals)


def test_guide_payload_keeps_reachable_langgraph(tmp_path: Path) -> None:
    """A reachable LangGraph workflow remains eligible guide evidence."""
    from repository_intelligence.explainer.explainer import (
        _guide_evidence_payload,
    )

    evidence = _graphs_evidence(
        tmp_path, seed_live_langgraph_repo, "octocat__live-wf"
    )

    payload = _guide_evidence_payload(evidence)

    assert any(
        "agent/graph.py" in ep for ep in payload["detected_entry_points"]
    )
    assert "langgraph.graph" in payload["reachable_technology_usage"]
    assert "langgraph.graph" not in payload["unreachable_technologies"]


def test_is_dev_or_unused_entry_text_uses_reachability_keys() -> None:
    """The payload filter keys on file:line reachability, not kind names."""
    from repository_intelligence.explainer.explainer import (
        _is_dev_or_unused_entry_text,
    )

    dead = "dead/graph.py:12 [langgraph_workflow/confirmed] builder"
    live = "agent/graph.py:20 [langgraph_workflow/confirmed] app"
    keys = {"dead/graph.py:12"}

    assert _is_dev_or_unused_entry_text(dead, keys)
    # A reachable langgraph_workflow entry is NOT filtered by kind alone.
    assert not _is_dev_or_unused_entry_text(live, keys)
    # Dev-script heuristics still apply without reachability data.
    assert _is_dev_or_unused_entry_text(
        "scripts/setup.py:1 [script_main/confirmed] main", set()
    )


def test_is_dev_or_unused_entry_text_line_prefix_collision() -> None:
    """Unreachable ``app.py:5`` must not hide ``app.py:50``/``app.py:500``."""
    from repository_intelligence.explainer.explainer import (
        _is_dev_or_unused_entry_text,
    )

    keys = {"app.py:5"}
    assert _is_dev_or_unused_entry_text(
        "app.py:5 [route_handler/confirmed] dead_route", keys
    )
    assert not _is_dev_or_unused_entry_text(
        "app.py:50 [route_handler/confirmed] live_route", keys
    )
    assert not _is_dev_or_unused_entry_text(
        "app.py:500 [route_handler/confirmed] other_route", keys
    )
    # Same line number in a different file is unaffected.
    assert not _is_dev_or_unused_entry_text(
        "other.py:5 [route_handler/confirmed] route", keys
    )
    # Similar file names must not collide either.
    assert not _is_dev_or_unused_entry_text(
        "myapp.py:5 [route_handler/confirmed] route", keys
    )


def test_guide_payload_keeps_line_prefix_reachable_entries(
    tmp_path: Path,
) -> None:
    """Reachable entries sharing a line-number prefix stay in the payload."""
    import dataclasses

    from repository_intelligence.explainer.explainer import (
        _guide_evidence_payload,
    )

    repo_dir = tmp_path / "prefix-app"
    seed_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir)
    evidence = collect_project_evidence(ingestion, analysis)
    crafted = dataclasses.replace(
        evidence,
        unreachable_entry_points=("app.py:5",),
        entry_points=(
            "app.py:5 [route_handler/confirmed] dead_route",
            "app.py:50 [route_handler/confirmed] live_route",
            "app.py:500 [route_handler/confirmed] other_route",
            "other.py:5 [route_handler/confirmed] fine_route",
        ),
    )

    payload = _guide_evidence_payload(crafted)
    eps = payload["detected_entry_points"]

    assert not any(ep.startswith("app.py:5 ") for ep in eps)
    assert any(ep.startswith("app.py:50 ") for ep in eps)
    assert any(ep.startswith("app.py:500 ") for ep in eps)
    assert any(ep.startswith("other.py:5 ") for ep in eps)
