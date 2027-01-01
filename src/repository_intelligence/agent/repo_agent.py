"""LangGraph repository investigation agent for Phase 4 Q&A.

``RepositoryInvestigationAgent`` answers developer questions two ways:
a single-shot answer from cached repository knowledge for broad
questions, or a multi-step LangGraph tool-investigation loop for
specific ones. Supporting pieces live in sibling modules:

- ``agent_prompts`` — system prompts + repository snapshot
- ``agent_messages`` — message trimming, JSON extraction, location harvest
- ``agent_workflow`` — the LangGraph investigate/tools/finalize machine
- ``answer_sanitize`` — citation verification for produced answers
- ``structured_answer`` — AgentAnswer generation with provider fallbacks
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from repository_intelligence.agent.agent_messages import collect_observed_locations
from repository_intelligence.agent.agent_prompts import (
    _DIRECT_SYSTEM_PROMPT,
    _SYSTEM_PROMPT,
    _build_repo_snapshot,  # noqa: F401  (repo_knowledge lazy import)
    build_presentation_guidance,
)
from repository_intelligence.agent.agent_workflow import (
    compile_investigation_workflow,
)
from repository_intelligence.agent.answer_sanitize import sanitize_agent_answer
from repository_intelligence.agent.llm import (
    create_groq_llm,
    direct_answer_max_tokens,
    tokens_from_timings,
)
from repository_intelligence.agent.orchestrator import (
    resolve_agent_route,
    run_composite_investigation,
    run_impact_only,
)
from repository_intelligence.agent.question_router import (
    QuestionPlan,
    classify_question,
)
from repository_intelligence.agent.repo_knowledge import (
    RepoKnowledge,
    get_repo_knowledge,
)
from repository_intelligence.agent.schemas import (
    AgentAnswer,
    AgentRunResult,
    AgentToolStep,
)
from repository_intelligence.agent.structured_answer import invoke_structured_answer
from repository_intelligence.agent.tools import (
    RepositoryToolContext,
    build_repository_tools,
)
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import AgentExecutionError

logger = logging.getLogger(__name__)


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
        self._direct_llm: Any | None = None

    def _answer_llm(self, llm: Any) -> Any:
        """Return a token-capped client for single-shot answers.

        Injected (test) LLMs are reused as-is; real Groq clients get a
        lazily-created sibling with a smaller output budget so direct
        answers finish faster.
        """
        if self._llm is not None:
            return llm
        if self._direct_llm is None:
            self._direct_llm = create_groq_llm(
                self._settings, max_tokens=direct_answer_max_tokens()
            )
        return self._direct_llm

    def ask(
        self,
        question: str,
        *,
        context: RepositoryToolContext,
        chat_history: Sequence[dict[str, str]] | None = None,
    ) -> AgentRunResult:
        """Investigate a developer question against the connected repository."""
        total_started = time.perf_counter()
        investigation_id = uuid.uuid4().hex[:12]
        cleaned_question = question.strip()
        if not cleaned_question:
            raise AgentExecutionError("Question must not be empty.")

        llm = self._llm if self._llm is not None else create_groq_llm(self._settings)
        timings = {"llm_ms": 0.0, "tool_ms": 0.0}

        plan = classify_question(cleaned_question, chat_history=chat_history)

        retrieval_started = time.perf_counter()
        knowledge = get_repo_knowledge(context)
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

        mode = getattr(self._settings, "agent_mode", "auto")
        route = resolve_agent_route(cleaned_question, plan, mode)
        try:
            if route == "composite":
                result = run_composite_investigation(
                    self,
                    cleaned_question,
                    context=context,
                    chat_history=chat_history,
                    knowledge=knowledge,
                    plan=plan,
                    llm=llm,
                    retrieval_ms=retrieval_ms,
                    parallel=mode != "sequential",
                )
            elif route == "impact":
                result = run_impact_only(
                    self,
                    cleaned_question,
                    context=context,
                    chat_history=chat_history,
                    knowledge=knowledge,
                    plan=plan,
                    llm=llm,
                    retrieval_ms=retrieval_ms,
                )
            elif route == "direct":
                result = self._ask_from_knowledge(
                    cleaned_question,
                    context=context,
                    chat_history=chat_history,
                    knowledge=knowledge,
                    llm=llm,
                    timings=timings,
                    retrieval_ms=retrieval_ms,
                    question_type=plan.question_type,
                )
            else:
                result = self._ask_with_tools(
                    cleaned_question,
                    context=context,
                    chat_history=chat_history,
                    knowledge=knowledge,
                    plan=plan,
                    llm=llm,
                    timings=timings,
                    retrieval_ms=retrieval_ms,
                )
        except Exception:
            logger.warning(
                "investigation id=%s repo=%s mode=%s route=%s failed",
                investigation_id,
                context.repository_slug,
                mode,
                route,
                exc_info=True,
            )
            raise

        total_ms = round((time.perf_counter() - total_started) * 1000, 1)
        result = result.model_copy(
            update={
                "total_ms": total_ms,
                "investigation_id": investigation_id,
                "route": route,
                "question_type": plan.question_type,
            }
        )
        logger.info(
            "investigation id=%s repo=%s mode=%s route=%s status=ok "
            "total_ms=%.0f llm_ms=%.0f tool_ms=%.0f retrieval_ms=%.0f "
            "tool_calls=%d prompt_tokens=%s completion_tokens=%s",
            investigation_id,
            context.repository_slug,
            mode,
            route,
            total_ms,
            result.llm_ms,
            result.tool_ms,
            result.retrieval_ms,
            len(result.steps),
            result.prompt_tokens,
            result.completion_tokens,
        )
        return result

    def _ask_from_knowledge(
        self,
        question: str,
        *,
        context: RepositoryToolContext,
        chat_history: Sequence[dict[str, str]] | None,
        knowledge: "RepoKnowledge",
        llm: Any,
        timings: dict[str, float],
        retrieval_ms: float,
        question_type: str = "overview",
    ) -> AgentRunResult:
        """Answer a broad question in a single LLM call from cached digests."""
        guidance = build_presentation_guidance(question_type)
        system_content = (
            f"{_DIRECT_SYSTEM_PROMPT}\n\n"
            f"{guidance}\n\n"
            f"{knowledge.combined_context()}"
        )
        messages: list[BaseMessage] = [SystemMessage(content=system_content)]
        if chat_history:
            for turn in chat_history[-4:]:
                role = turn.get("role", "")
                content = turn.get("content", "").strip()
                if not content:
                    continue
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=question))

        invoker = self._structured_answer_invoker()
        answer = invoker(self._answer_llm(llm), messages, timings, steps=())
        meta = getattr(invoker, "meta", {})
        observed = frozenset(knowledge.observed_locations)
        answer = self._sanitize_answer(
            answer,
            context,
            allowed_locations=set(observed),
        )
        prompt_tokens, completion_tokens = tokens_from_timings(timings)
        return AgentRunResult(
            answer=answer,
            steps=[],
            repository_slug=context.repository_slug,
            llm_ms=round(timings["llm_ms"], 1),
            tool_ms=0.0,
            retrieval_ms=round(retrieval_ms, 1),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            observed_locations=observed,
            is_partial=bool(meta.get("is_partial", False)),
            provider_error=str(meta.get("provider_error", "") or ""),
            retry_after_seconds=meta.get("retry_after_seconds"),
        )

    def _ask_with_tools(
        self,
        question: str,
        *,
        context: RepositoryToolContext,
        chat_history: Sequence[dict[str, str]] | None,
        knowledge: "RepoKnowledge",
        plan: QuestionPlan,
        llm: Any,
        timings: dict[str, float],
        retrieval_ms: float,
        agent_label: str | None = None,
        tools_override: list | None = None,
        system_prompt: str | None = None,
    ) -> AgentRunResult:
        """Run the multi-step LangGraph investigation with a scoped toolset.

        ``agent_label`` is recorded on every emitted ``AgentToolStep`` so
        multi-agent orchestrated runs can attribute steps to the agent that
        produced them; it stays ``None`` on the default single-agent path.
        ``tools_override``/``system_prompt`` let the orchestrator run the
        same loop with a dedicated toolset (e.g. impact tools only).
        """
        if tools_override is not None:
            tools = list(tools_override)
        else:
            all_tools = build_repository_tools(context)
            tools = [t for t in all_tools if t.name in plan.tools]
            if not tools:
                tools = all_tools
        tool_cache: dict[str, str] = {}
        invoker = self._structured_answer_invoker()
        graph = compile_investigation_workflow(
            llm=llm,
            tools=tools,
            timings=timings,
            tool_cache=tool_cache,
            invoke_structured=invoker,
        )

        context_block = knowledge.combined_context()
        if plan.symbol_hints:
            hints = ", ".join(plan.symbol_hints)
            context_block += (
                f"\n\nSymbols explicitly mentioned in the question: {hints}"
            )
        guidance = build_presentation_guidance(plan.question_type)
        initial_messages: list[BaseMessage] = [
            SystemMessage(
                content=(
                    f"{system_prompt or _SYSTEM_PROMPT}\n\n"
                    f"{guidance}\n\n"
                    f"{context_block}"
                )
            )
        ]
        if chat_history:
            for turn in chat_history[-4:]:
                role = turn.get("role", "")
                content = turn.get("content", "").strip()
                if not content:
                    continue
                if role == "user":
                    initial_messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    initial_messages.append(AIMessage(content=content))

        initial_messages.append(HumanMessage(content=question))

        try:
            final_state = graph.invoke(
                {
                    "question": question,
                    "repository_slug": context.repository_slug,
                    "messages": initial_messages,
                    "steps": [],
                    "observed_locations": set(),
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

        observed_locations = set(final_state.get("observed_locations", set()))
        observed_locations.update(collect_observed_locations(context_block))
        answer = self._sanitize_answer(
            answer,
            context,
            allowed_locations=observed_locations,
        )
        steps = [
            AgentToolStep(**step, agent_name=agent_label)
            for step in final_state.get("steps", [])
        ]
        meta = getattr(invoker, "meta", {})
        prompt_tokens, completion_tokens = tokens_from_timings(timings)
        return AgentRunResult(
            answer=answer,
            steps=steps,
            repository_slug=context.repository_slug,
            llm_ms=round(timings["llm_ms"], 1),
            tool_ms=round(timings["tool_ms"], 1),
            retrieval_ms=round(retrieval_ms, 1),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            observed_locations=frozenset(observed_locations),
            is_partial=bool(meta.get("is_partial", False)),
            provider_error=str(meta.get("provider_error", "") or ""),
            retry_after_seconds=meta.get("retry_after_seconds"),
        )

    def _compile_workflow(
        self,
        *,
        llm: Any,
        tools: list,
        timings: dict[str, float],
        tool_cache: dict[str, str],
    ):
        """Construct and compile the LangGraph investigation state machine."""
        return compile_investigation_workflow(
            llm=llm,
            tools=tools,
            timings=timings,
            tool_cache=tool_cache,
            invoke_structured=self._structured_answer_invoker(),
        )

    def _sanitize_answer(
        self,
        answer: AgentAnswer,
        context: RepositoryToolContext,
        *,
        allowed_locations: set[tuple[str, int]] | None = None,
    ) -> AgentAnswer:
        """Verify file:line citations and mark ones that cannot be checked."""
        return sanitize_agent_answer(
            answer,
            context,
            allowed_locations=allowed_locations,
        )

    def _structured_answer_invoker(self):
        """Return a structured-answer invoker with isolated per-run state.

        Each invoker owns its ``structured_output_failed`` flag so
        concurrent sub-agent runs (parallel composite execution) cannot
        leak schema-rejection state into each other.
        """
        state = {"structured_output_failed": False}
        meta: dict[str, Any] = {}

        def invoke(
            llm: Any,
            messages: list[BaseMessage],
            timings: dict[str, float] | None = None,
            *,
            steps: Sequence[dict[str, Any]] = (),
        ) -> AgentAnswer:
            """Produce a validated AgentAnswer reliably across Groq and mocked LLMs."""
            answer, state["structured_output_failed"] = invoke_structured_answer(
                llm,
                messages,
                timings,
                steps=steps,
                structured_output_failed=state["structured_output_failed"],
                meta=meta,
            )
            return answer

        invoke.meta = meta  # type: ignore[attr-defined]
        return invoke
