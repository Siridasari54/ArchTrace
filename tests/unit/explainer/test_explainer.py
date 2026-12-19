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

from .conftest import build_analysis, build_ingestion_result, seed_repo


class _FakeLLM:
    """Minimal stand-in for ChatGroq returning canned content."""

    def __init__(self, content: str) -> None:
        self._content = content
        self.prompts: list[str] = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)
        return SimpleNamespace(content=self._content)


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
    llm = _FakeLLM("## 1. What This Project Does\nA demo app.\n")
    explainer = ProjectExplainer(RepositorySettings(), llm=llm)

    result = explainer.explain_guide(_evidence(tmp_path))

    assert "What This Project Does" in result
    prompt = llm.prompts[0]
    assert "project guide" in prompt
    assert "exactly once" in prompt
    payload = json.loads(prompt.split("Repository evidence (JSON):")[1])
    assert "detected_entry_points" in payload
    assert "key_functions" in payload


def test_explain_guide_raises_on_empty_response(tmp_path: Path) -> None:
    explainer = ProjectExplainer(RepositorySettings(), llm=_FakeLLM("  "))

    with pytest.raises(ValueError, match="empty"):
        explainer.explain_guide(_evidence(tmp_path))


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
