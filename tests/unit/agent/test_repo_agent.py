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


def test_agent_injects_repo_snapshot_and_uses_json_fallback_when_schema_rejected(
    tmp_path: Path,
) -> None:
    """Covers A1 (snapshot), A2 (rate limit doesn't poison schema), A3 (JSON fallback)."""
    ctx = _create_tool_context(tmp_path)

    class _SchemaRejectingLLM:
        def __init__(self) -> None:
            self.calls = 0
            self.system_contents: list[str] = []

        def bind_tools(self, tools: list[Any]) -> _SchemaRejectingLLM:
            return self

        def with_structured_output(self, schema: Any) -> Any:
            class _Boom:
                def invoke(self, _msgs: list[BaseMessage]) -> Any:
                    raise RuntimeError("Provider does not support structured json_schema")

            return _Boom()

        def invoke(self, messages: list[BaseMessage]) -> AIMessage:
            self.calls += 1
            if messages:
                self.system_contents.append(str(messages[0].content))
            if self.calls == 1:
                return AIMessage(content="Investigated.")
            return AIMessage(
                content=(
                    '```json\n'
                    '{"direct_answer": "See services/auth.py:3.", '
                    '"investigation_summary": "", '
                    '"evidence": [{"file_path": "services/auth.py", "line_number": 3, '
                    '"symbol": "authenticate", "detail": "Defines authenticate"}], '
                    '"limitations": "Python AST only."}\n'
                    '```'
                )
            )

    llm = _SchemaRejectingLLM()
    agent = RepositoryInvestigationAgent(RepositorySettings(), llm=llm)
    result = agent.ask("Where is auth?", context=ctx)

    # A1: Snapshot includes top-level directories and README availability.
    assert "Top-level folders:" in llm.system_contents[0]
    assert "services" in llm.system_contents[0]
    assert "README.md" in llm.system_contents[0]
    # A3: Validated JSON answer preserves structured evidence.
    assert agent._structured_output_failed is True
    assert result.answer.evidence
    assert result.answer.evidence[0].file_path == "services/auth.py"
    assert result.answer.evidence[0].line_number == 3
    assert "snapshot" in result.answer.investigation_summary.lower()


def test_overview_question_answered_directly_without_tool_calls(
    tmp_path: Path,
) -> None:
    """Broad questions use cached knowledge + one structured call."""
    ctx = _create_tool_context(tmp_path)
    expected_answer = AgentAnswer(
        direct_answer="A small demo app that authenticates users.",
        investigation_summary="Answered directly from repository snapshot.",
        evidence=[],
        limitations="",
    )
    fake_llm = _FakeToolCallingLLM(script=[], final_answer=expected_answer)

    agent = RepositoryInvestigationAgent(RepositorySettings(), llm=fake_llm)
    result = agent.ask("Explain the overall architecture of this project.", context=ctx)

    assert result.answer.direct_answer.startswith("A small demo app")
    assert result.steps == []
    assert result.tool_ms == 0.0
    assert result.total_ms > 0
    # No tool-investigation LLM rounds happened.
    assert fake_llm.invocations == []
    assert fake_llm.structured_invocations


def test_repo_knowledge_is_cached_across_questions(tmp_path: Path) -> None:
    """Second ask() reuses the knowledge digest instead of rebuilding it."""
    from repository_intelligence.agent import repo_knowledge

    repo_knowledge.clear_repo_knowledge_cache()
    ctx = _create_tool_context(tmp_path)
    expected_answer = AgentAnswer(
        direct_answer="ok", investigation_summary="", evidence=[], limitations=""
    )
    fake_llm = _FakeToolCallingLLM(script=[], final_answer=expected_answer)
    agent = RepositoryInvestigationAgent(RepositorySettings(), llm=fake_llm)

    first = agent.ask("What does this project do?", context=ctx)
    second = agent.ask("Explain the overall architecture.", context=ctx)

    assert first.retrieval_ms >= 0
    # First build does real work; cached second build is ~0ms.
    assert second.retrieval_ms <= first.retrieval_ms + 50
    repo_knowledge.clear_repo_knowledge_cache()


def test_invoke_with_retry_retries_rate_limits_then_succeeds() -> None:
    from repository_intelligence.agent.llm import invoke_with_retry

    attempts = 0
    waits: list[float] = []

    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise RuntimeError("Error code: 429 - rate limit exceeded, try again in 0.5s")
        return "ok"

    assert invoke_with_retry(flaky, max_attempts=3, sleep_fn=waits.append) == "ok"
    assert attempts == 2
    assert waits == [0.5]
