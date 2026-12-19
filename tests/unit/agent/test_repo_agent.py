"""Tests for Phase 4 LangGraph RepositoryInvestigationAgent using mocked LLMs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from repository_intelligence.agent.repo_agent import RepositoryInvestigationAgent
from repository_intelligence.agent.schemas import AgentAnswer, AgentEvidenceItem
from repository_intelligence.config.settings import RepositorySettings
from tests.unit.agent.test_tools import _create_tool_context


class _FakeStructuredOutputRunnable:
    def __init__(self, answer: AgentAnswer, recorder: list[list[BaseMessage]]) -> None:
        self._answer = answer
        self._recorder = recorder

    def invoke(self, messages: list[BaseMessage]) -> AgentAnswer:
        self._recorder.append(messages)
        return self._answer


class _FakeToolCallingLLM:
    """Deterministic fake LLM simulating multi-step tool calls and structured output."""

    def __init__(self, script: list[AIMessage], final_answer: AgentAnswer) -> None:
        self._script = list(script)
        self._final_answer = final_answer
        self._idx = 0
        self.invocations: list[list[BaseMessage]] = []
        self.structured_invocations: list[list[BaseMessage]] = []

    def bind_tools(self, tools: list[Any]) -> _FakeToolCallingLLM:
        self.bound_tools = tools
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.invocations.append(messages)
        if self._idx < len(self._script):
            msg = self._script[self._idx]
            self._idx += 1
            return msg
        return AIMessage(content="Ready to answer.")

    def with_structured_output(self, schema: Any) -> _FakeStructuredOutputRunnable:
        assert schema is AgentAnswer
        return _FakeStructuredOutputRunnable(
            self._final_answer, self.structured_invocations
        )


def test_agent_executes_multi_step_tool_investigation_and_returns_structured_answer(
    tmp_path: Path,
) -> None:
    ctx = _create_tool_context(tmp_path)
    expected_answer = AgentAnswer(
        direct_answer="Authentication is implemented in authenticate() in services/auth.py.",
        investigation_summary="Searched symbols, inspected authenticate, and checked callers.",
        evidence=[
            AgentEvidenceItem(
                file_path="services/auth.py",
                line_number=3,
                symbol="authenticate",
                detail="Defines authenticate(name: str) -> User.",
            ),
            AgentEvidenceItem(
                file_path="app.py",
                line_number=4,
                symbol="main",
                detail="Calls authenticate('alice').",
            ),
        ],
        limitations="Static AST analysis cannot detect runtime dynamic dispatch.",
    )
    fake_llm = _FakeToolCallingLLM(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "search_symbol", "args": {"query": "auth"}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c2",
                        "name": "get_callers",
                        "args": {"function_name": "authenticate"},
                    }
                ],
            ),
            AIMessage(content="I have gathered enough evidence."),
        ],
        final_answer=expected_answer,
    )

    agent = RepositoryInvestigationAgent(RepositorySettings(), llm=fake_llm)
    result = agent.ask(
        "Where is authentication implemented in this repository?",
        context=ctx,
        chat_history=[
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ],
    )

    assert result.repository_slug == "octocat__repo"
    assert [step.tool_name for step in result.steps] == ["search_symbol", "get_callers"]
    assert result.answer == expected_answer
    assert result.answer.evidence[0].file_path == "services/auth.py"
    assert result.answer.evidence[0].line_number == 3
    assert any(
        getattr(m, "content", "") == "Hi" for m in fake_llm.invocations[0]
    )


def test_agent_enforces_max_steps_limit_and_handles_unknown_tool(
    tmp_path: Path,
) -> None:
    ctx = _create_tool_context(tmp_path)
    expected_answer = AgentAnswer(
        direct_answer="Stopped after reaching step limit.",
        investigation_summary="Hit max_steps safety cap.",
        evidence=[],
        limitations="Max investigation steps reached.",
    )
    fake_llm = _FakeToolCallingLLM(
        script=[
            AIMessage(
                content="",
                tool_calls=[{"id": "loop_1", "name": "nonexistent_tool", "args": {}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "loop_2", "name": "nonexistent_tool", "args": {}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "loop_3", "name": "nonexistent_tool", "args": {}}],
            ),
        ],
        final_answer=expected_answer,
    )

    settings = RepositorySettings(agent_max_steps=2)
    agent = RepositoryInvestigationAgent(settings, llm=fake_llm)
    result = agent.ask("Loop test", context=ctx)

    assert len(result.steps) == 2
    assert "Unknown tool" in result.steps[0].result_summary
    assert result.answer.direct_answer == "Stopped after reaching step limit."
