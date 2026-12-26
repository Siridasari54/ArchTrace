"""Tests for deterministic guide-claim validation."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.analysis.entry_points import detect_entry_points
from repository_intelligence.explainer.validation import (
    validate_guide_technologies,
)
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.services.dependency_service import DependencyService

from tests.unit.explainer.conftest import (
    build_analysis,
    build_ingestion_result,
)


def _repo_with_dead_langgraph(tmp_path: Path):
    """App entry that never calls the LangGraph module."""
    repo_dir = tmp_path / "dead-graph-app"
    (repo_dir / "dead").mkdir(parents=True)
    (repo_dir / "dead" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "dead" / "agent.py").write_text(
        "from langgraph.graph import StateGraph, END\n\n"
        "def build() -> object:\n"
        "    g = StateGraph(dict)\n"
        "    return g\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text(
        "def main() -> None:\n"
        "    print('hello')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    return repo_dir


def _analyze(repo_dir: Path, slug: str, tmp_path: Path):
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug=slug)
    settings = RepositorySettings(metadata_db_path=tmp_path / f"{slug}.db")
    dep = DependencyService(settings=settings)
    call_graph, _ = dep.build_call_graph(repo_dir, analysis)
    report = detect_entry_points(ingestion, settings=settings)
    return ingestion, analysis, call_graph, report


def test_unreachable_langgraph_claim_marked_unverified(tmp_path: Path) -> None:
    repo_dir = _repo_with_dead_langgraph(tmp_path)
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__dead-graph", tmp_path
    )
    guide = "This app uses LangGraph to orchestrate agents.\n"

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert "langgraph" in unverified
    assert "*(unverified)*" in validated


def test_reachable_technology_claim_not_marked(tmp_path: Path) -> None:
    repo_dir = tmp_path / "api-app"
    repo_dir.mkdir()
    (repo_dir / "routes.py").write_text(
        "from fastapi import FastAPI\n\n"
        "app = FastAPI()\n\n"
        "@app.get('/health')\n"
        "def health() -> dict:\n"
        "    return {'ok': True}\n",
        encoding="utf-8",
    )
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__api-app", tmp_path
    )
    guide = "This service is built with FastAPI.\n"

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert "fastapi" not in unverified
    assert "*(unverified)*" not in validated


def test_common_noun_requests_not_flagged(tmp_path: Path) -> None:
    repo_dir = _repo_with_dead_langgraph(tmp_path / "nouns")
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__dead-graph2", tmp_path
    )
    guide = "Users can send requests and the app answers them.\n"

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert "requests" not in unverified
    assert "*(unverified)*" not in validated


def test_capitalized_requests_flagged_when_unevidenced(tmp_path: Path) -> None:
    repo_dir = _repo_with_dead_langgraph(tmp_path / "nouns2")
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__dead-graph3", tmp_path
    )
    guide = "It uses the Requests library for HTTP calls.\n"

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert "requests" in unverified
    assert "*(unverified)*" in validated


def test_already_marked_claim_not_remarked(tmp_path: Path) -> None:
    repo_dir = _repo_with_dead_langgraph(tmp_path / "nouns3")
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__dead-graph4", tmp_path
    )
    guide = "It uses LangGraph *(unverified)* for agents.\n"

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert validated.count("*(unverified)*") == 1
