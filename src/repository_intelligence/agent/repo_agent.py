"""LangGraph repository investigation agent for Phase 4 Q&A."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from repository_intelligence.agent.llm import create_groq_llm
from repository_intelligence.agent.schemas import (
    AgentAnswer,
    AgentRunResult,
    AgentToolStep,
)
from repository_intelligence.agent.tools import (
    RepositoryToolContext,
    build_repository_tools,
)
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import AgentExecutionError

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are RepoMind, a Repository Intelligence investigation agent.
You must investigate the connected Python repository by calling the provided analysis tools
instead of guessing.

Available workflow:
1. Understand what the developer is asking.
2. Call relevant tools (`search_symbol`, `find_references`, `get_file_content`,
   `get_function_details`, `get_callers`, `get_callees`, `get_dependencies`,
   `trace_execution_flow`, `read_documentation`) to gather concrete file paths,
   line numbers, and relationships.
3. Inspect the tool outputs and call additional tools if more evidence is needed.
4. Once you have sufficient evidence, provide a concise, grounded response citing only
   verified file paths, symbol names, and line numbers observed in tool outputs.
5. Clearly state any static analysis limitations or uncertainty.

Guidance by question type:
- Project-level questions (purpose, architecture, folder structure, entry point,
  execution flow, technologies): start with `read_documentation` (README.md and
  other docs), then inspect entry-point files, dependencies, and key modules.
  Cover: project purpose, main functionalities, important folders/files, the
  application entry point if identifiable, and how major modules interact.
- Function-level questions: use `get_function_details` for parameters, return
  information, and location; `find_references`, `get_callers`, and
  `trace_execution_flow` for callers and impact.
- Only Python files are analyzed; non-Python parts of the repository may not be
  visible. State this limitation when relevant."""


class _AgentState(TypedDict):
    """LangGraph state tracking messages, tool steps, and iteration limits."""

    question: str
    repository_slug: str
    messages: Annotated[list[BaseMessage], add_messages]
    steps: list[dict[str, Any]]
    step_count: int
    max_steps: int
    final_answer: AgentAnswer | None


class RepositoryInvestigationAgent:
    """Multi-step LangGraph agent that investigates a repository using analysis tools."""

    def __init__(
        self,
        settings: RepositorySettings | None = None,
        *,
        llm: Any | None = None,
    ) -> None:
        self._settings = settings or RepositorySettings()
        self._llm = llm
        self._structured_output_failed = False

    def ask(
        self,
        question: str,
        *,
        context: RepositoryToolContext,
        chat_history: Sequence[dict[str, str]] | None = None,
    ) -> AgentRunResult:
        """Investigate a developer question against the connected repository."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise AgentExecutionError("Question must not be empty.")

        llm = self._llm if self._llm is not None else create_groq_llm(self._settings)
        tools = build_repository_tools(context)
        timings = {"llm_ms": 0.0, "tool_ms": 0.0}
        graph = self._compile_workflow(llm=llm, tools=tools, timings=timings)

        initial_messages: list[BaseMessage] = [
            SystemMessage(
                content=(
                    f"{_SYSTEM_PROMPT}\n\n"
                    f"Connected repository: {context.repository_slug} "
                    f"({context.analysis.stats.total_files} Python files)."
                )
            )
        ]
        if chat_history:
            for turn in chat_history[-6:]:
                role = turn.get("role", "")
                content = turn.get("content", "").strip()
                if not content:
                    continue
                if role == "user":
                    initial_messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    initial_messages.append(AIMessage(content=content))

        initial_messages.append(HumanMessage(content=cleaned_question))

        try:
            final_state = graph.invoke(
                {
                    "question": cleaned_question,
                    "repository_slug": context.repository_slug,
                    "messages": initial_messages,
                    "steps": [],
                    "step_count": 0,
                    "max_steps": self._settings.agent_max_steps,
                    "final_answer": None,
                }
            )
        except Exception as exc:
            raise AgentExecutionError(f"Agent investigation failed: {exc}") from exc

        answer = final_state.get("final_answer")
        if answer is None:
            answer = AgentAnswer(
                direct_answer="Investigation did not produce a structured answer.",
                investigation_summary="No final structured response was generated.",
                limitations="Unexpected empty agent state.",
            )

        steps = [AgentToolStep(**step) for step in final_state.get("steps", [])]
        return AgentRunResult(
            answer=answer,
            steps=steps,
            repository_slug=context.repository_slug,
            llm_ms=round(timings["llm_ms"], 1),
            tool_ms=round(timings["tool_ms"], 1),
        )

    def _compile_workflow(
        self,
        *,
        llm: Any,
        tools: list[BaseTool],
        timings: dict[str, float],
    ):
        """Construct and compile the LangGraph investigation state machine."""
        tools_by_name = {tool_obj.name: tool_obj for tool_obj in tools}
        llm_with_tools = llm.bind_tools(tools)

        def investigate_node(state: _AgentState) -> dict[str, Any]:
            started = time.perf_counter()
            response = llm_with_tools.invoke(state["messages"])
            timings["llm_ms"] += (time.perf_counter() - started) * 1000
            return {"messages": [response]}

        def execute_tools_node(state: _AgentState) -> dict[str, Any]:
            last_message = state["messages"][-1]
            tool_calls = getattr(last_message, "tool_calls", None) or []
            new_messages: list[ToolMessage] = []
            recorded_steps = list(state["steps"])

            for call in tool_calls:
                tool_name = str(call.get("name", ""))
                tool_args = call.get("args") or {}
                call_id = str(call.get("id", f"call_{len(recorded_steps)}"))

                tool_obj = tools_by_name.get(tool_name)
                step_started = time.perf_counter()
                if tool_obj is None:
                    result_text = json.dumps(
                        {"error": f"Unknown tool '{tool_name}'."}
                    )
                else:
                    try:
                        raw_output = tool_obj.invoke(tool_args)
                        result_text = (
                            raw_output
                            if isinstance(raw_output, str)
                            else json.dumps(raw_output)
                        )
                    except Exception as exc:
                        logger.warning("Tool %s failed: %s", tool_name, exc)
                        result_text = json.dumps({"error": str(exc)})
                step_ms = (time.perf_counter() - step_started) * 1000
                timings["tool_ms"] += step_ms

                summary = (
                    result_text[:280] + "..."
                    if len(result_text) > 280
                    else result_text
                )
                recorded_steps.append(
                    {
                        "tool_name": tool_name,
                        "arguments": dict(tool_args),
                        "result_summary": summary,
                        "duration_ms": round(step_ms, 1),
                    }
                )
                new_messages.append(
                    ToolMessage(
                        content=result_text,
                        tool_call_id=call_id,
                        name=tool_name,
                    )
                )

            return {
                "messages": new_messages,
                "steps": recorded_steps,
                "step_count": state["step_count"] + 1,
            }

        def route_after_investigate(state: _AgentState) -> str:
            last_message = state["messages"][-1]
            tool_calls = getattr(last_message, "tool_calls", None) or []
            if tool_calls and state["step_count"] < state["max_steps"]:
                return "execute_tools"
            return "finalize"

        def route_after_tools(state: _AgentState) -> str:
            if state["step_count"] >= state["max_steps"]:
                return "finalize"
            return "investigate"

        def finalize_node(state: _AgentState) -> dict[str, Any]:
            # Drop any unanswered tool-calling AIMessage so structured output stays valid.
            cleaned_history = list(state["messages"])
            while cleaned_history and getattr(cleaned_history[-1], "tool_calls", None):
                cleaned_history.pop()
            prompt_messages = [
                *cleaned_history,
                HumanMessage(
                    content=(
                        "Produce the final structured answer based strictly on the "
                        "tool evidence collected above. Include verified file paths "
                        "and line numbers, and note any static analysis limitations."
                    )
                ),
            ]
            structured_answer = self._invoke_structured_answer(
                llm, prompt_messages, timings
            )

            return {"final_answer": structured_answer}

        workflow = StateGraph(_AgentState)
        workflow.add_node("investigate", investigate_node)
        workflow.add_node("execute_tools", execute_tools_node)
        workflow.add_node("finalize", finalize_node)

        workflow.add_edge(START, "investigate")
        workflow.add_conditional_edges(
            "investigate",
            route_after_investigate,
            {
                "execute_tools": "execute_tools",
                "finalize": "finalize",
            },
        )
        workflow.add_conditional_edges(
            "execute_tools",
            route_after_tools,
            {
                "investigate": "investigate",
                "finalize": "finalize",
            },
        )
        workflow.add_edge("finalize", END)
        return workflow.compile()

    def _invoke_structured_answer(
        self,
        llm: Any,
        messages: list[BaseMessage],
        timings: dict[str, float] | None = None,
    ) -> AgentAnswer:
        """Produce the final AgentAnswer, skipping structured output once it fails.

        Groq rejects LangChain's structured-output tool call, so after the
        first failure we go straight to the plain-LLM fallback and remember
        the provider limitation for subsequent questions.
        """

        def _timed(invoke: Any) -> Any:
            started = time.perf_counter()
            try:
                return invoke()
            finally:
                if timings is not None:
                    timings["llm_ms"] += (time.perf_counter() - started) * 1000

        if not self._structured_output_failed:
            try:
                structured_llm = llm.with_structured_output(AgentAnswer)
                result = _timed(lambda: structured_llm.invoke(messages))
                if isinstance(result, AgentAnswer):
                    return result
                if isinstance(result, dict):
                    return AgentAnswer.model_validate(result)
            except Exception as exc:
                logger.warning("Structured output fallback triggered: %s", exc)
                self._structured_output_failed = True

        try:
            fallback_msg = _timed(lambda: llm.invoke(messages))
            content = getattr(fallback_msg, "content", str(fallback_msg))
            return AgentAnswer(
                direct_answer=str(content),
                investigation_summary=(
                    "Generated via fallback after structured output error."
                ),
                evidence=[],
                limitations=(
                    "Structured schema formatting failed; showing raw response."
                ),
            )
        except Exception as exc:
            logger.warning("Plain fallback invoke failed: %s", exc)

        for message in reversed(messages):
            if isinstance(message, AIMessage):
                content = getattr(message, "content", "")
                if isinstance(content, str) and content.strip():
                    return AgentAnswer(
                        direct_answer=content.strip(),
                        investigation_summary=(
                            "Recovered from the last assistant message after "
                            "the final answer call failed."
                        ),
                        evidence=[],
                        limitations=(
                            "The final answer generation failed; showing the "
                            "last investigation message instead."
                        ),
                    )
        return AgentAnswer(
            direct_answer="Investigation completed but no answer could be generated.",
            investigation_summary="All answer-generation attempts failed.",
            evidence=[],
            limitations=str(exc),
        )
