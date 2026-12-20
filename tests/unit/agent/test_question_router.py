"""Tests for heuristic question classification in Ask ArchTrace."""

from __future__ import annotations

from repository_intelligence.agent.question_router import classify_question


def test_overview_questions_route_to_direct_answer() -> None:
    plan = classify_question("Explain the overall architecture and key modules.")
    assert plan.direct is True
    assert plan.category == "overview"


def test_project_purpose_question_is_direct() -> None:
    plan = classify_question("What does this project do?")
    assert plan.direct is True


def test_symbol_question_uses_scoped_tools() -> None:
    plan = classify_question("Explain SemanticCache.get")
    assert plan.direct is False
    assert "search_symbol" in plan.tools
    assert "get_repo_overview" not in plan.tools
    assert "SemanticCache.get" in plan.symbol_hints


def test_backticked_symbol_is_hinted() -> None:
    plan = classify_question("What does `router_node` return?")
    assert plan.direct is False
    assert "router_node" in plan.symbol_hints


def test_workflow_question_routes_to_flow_tools() -> None:
    plan = classify_question("How does the LangGraph workflow work?")
    assert plan.direct is False
    assert plan.category == "workflow"
    assert "trace_execution_flow" in plan.tools
    assert "read_documentation" not in plan.tools


def test_conditional_branch_question_is_workflow() -> None:
    plan = classify_question("What happens when confidence is low?")
    assert plan.direct is False
    assert plan.category == "workflow"


def test_documentation_question_scopes_to_docs() -> None:
    plan = classify_question("What does the README say about setup?")
    assert plan.direct is False
    assert plan.category == "documentation"
    assert plan.tools == frozenset(
        {"read_documentation", "get_repo_overview", "search_code"}
    )


def test_followup_marked_with_history() -> None:
    history = [
        {"role": "user", "content": "Explain the ingestion pipeline."},
        {"role": "assistant", "content": "It parses files then stores them."},
    ]
    plan = classify_question(
        "Explain the parsing stage in more detail.", chat_history=history
    )
    assert plan.is_followup is True


def test_same_question_without_history_is_not_followup() -> None:
    plan = classify_question("Explain the parsing stage in more detail.")
    assert plan.is_followup is False


def test_ambiguous_question_gets_full_toolset() -> None:
    plan = classify_question("Loop test")
    assert plan.direct is False
    assert plan.category == "general"
    assert len(plan.tools) == 12
