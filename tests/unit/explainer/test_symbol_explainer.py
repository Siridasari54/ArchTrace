"""Tests for on-demand single-symbol AI explanations (mocked LLM)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.models import SymbolMatch
from repository_intelligence.explainer import explain_symbol
from repository_intelligence.services.code_intelligence_service import (
    CodeIntelligenceService,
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


def _symbol_match(repo_dir: Path, name: str = "authenticate") -> SymbolMatch:
    """Locate a function in the seeded repo and wrap it as a SymbolMatch."""
    analysis = build_analysis(repo_dir)
    for parsed in analysis.files:
        for fn in parsed.functions:
            if fn.name == name:
                return SymbolMatch(
                    name=fn.name,
                    symbol_type="function",
                    file_path=fn.file_path,
                    start_line=fn.start_line,
                    end_line=fn.end_line,
                    class_name=fn.class_name,
                    signature=fn.signature,
                )
    raise AssertionError(f"{name} not found in seeded repo")


def test_explain_symbol_sends_grounded_evidence(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sample-app"
    seed_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir)
    code_service = CodeIntelligenceService(
        RepositorySettings(metadata_db_path=tmp_path / "meta.db")
    )
    llm = _FakeLLM("## What it does\nAuthenticates a user.\n")

    result = explain_symbol(
        _symbol_match(repo_dir),
        repo_path=repo_dir,
        analysis=analysis,
        code_service=code_service,
        file_paths=[f.relative_path for f in ingestion.files],
        settings=RepositorySettings(),
        llm=llm,
    )

    assert "Authenticates" in result
    prompt = llm.prompts[0]
    payload = json.loads(prompt.split("Symbol evidence (JSON):")[1])
    assert payload["symbol"]["name"] == "authenticate"
    assert payload["symbol"]["file_path"] == "services/auth.py"
    assert payload["source_snippet"]
    assert payload["reference_count"] >= 1


def test_explain_symbol_raises_on_empty_response(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sample-app"
    seed_repo(repo_dir)
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir)
    code_service = CodeIntelligenceService(
        RepositorySettings(metadata_db_path=tmp_path / "meta.db")
    )

    with pytest.raises(ValueError, match="empty"):
        explain_symbol(
            _symbol_match(repo_dir),
            repo_path=repo_dir,
            analysis=analysis,
            code_service=code_service,
            file_paths=[f.relative_path for f in ingestion.files],
            settings=RepositorySettings(),
            llm=_FakeLLM("   "),
        )
