"""LangGraph repository investigation agent for Phase 4 Q&A."""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from repository_intelligence.agent.citations import (
    citations_to_evidence,
    sanitize_answer_text,
)
from repository_intelligence.agent.llm import (
    create_groq_llm,
    direct_answer_max_tokens,
    invoke_with_retry,
    is_schema_rejection_error,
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
    AgentEvidenceItem,
    AgentRunResult,
    AgentToolStep,
)
from repository_intelligence.agent.tools import (
    RepositoryToolContext,
    build_repository_tools,
)
from repository_intelligence.analysis.entry_points import detect_entry_points
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import AgentExecutionError

logger = logging.getLogger(__name__)

_MAX_TOOL_MSG_CHARS = 3200
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_SYSTEM_PROMPT = """You are ArchTrace, an evidence-backed Repository Intelligence investigation agent.
Investigate the connected Python repository by calling the provided analysis tools
instead of guessing.

Available tools:
- `get_repo_overview`: top-level dirs, most-imported files, entry points, stats.
- `list_entry_points`: routes (FastAPI/Flask/routers), LangGraph workflows, CLI commands, scripts.
- `search_code`: literal substring search across Python files (routes, configs, errors, strings).
- `search_symbol` / `find_references` / `get_function_details`: AST symbols & usages.
- `get_file_content`: read exact numbered source lines.
- `get_callers` / `get_callees` / `trace_execution_flow` / `get_dependencies`: graph traversal.
- `read_documentation`: README and Markdown docs.

Workflow rules:
1. For project-level questions, start with `read_documentation` and/or `get_repo_overview`.
2. For feature/route/workflow questions, call `list_entry_points`, `search_code`, and `trace_execution_flow`.
3. For symbol/change questions, use `search_symbol`, `get_function_details`, `find_references`, and `get_callers`.
4. Cite ONLY verified `file_path:line_number` locations observed in tool outputs.
5. Clearly state static-analysis limitations and note that only Python files are AST-analyzed."""


def _build_repo_snapshot(context: RepositoryToolContext) -> str:
    """Build a compact deterministic repository summary to prevent context starvation."""
    stats = context.analysis.stats
    dir_counts: Counter[str] = Counter()
    for parsed in context.analysis.files:
        parts = PurePosixPath(parsed.file_path).parts
        dir_counts[parts[0] if len(parts) > 1 else "(root)"] += 1
    top_dirs = ", ".join(f"{d} ({n})" for d, n in dir_counts.most_common(8)) or "(none)"

    central_files = sorted(
        ((context.file_graph.in_degree(n), str(n)) for n in context.file_graph.nodes()),
        key=lambda item: (-item[0], item[1]),
    )[:6]
    central_str = ", ".join(
        f"{p} (in:{deg})" for deg, p in central_files if deg > 0
    ) or ", ".join(p for _, p in central_files[:4])

    entry_lines: list[str] = []
    try:
        from repository_intelligence.agent.tools import _minimal_ingestion

        report = detect_entry_points(
            _minimal_ingestion(context), settings=context.code_service.settings
        )
        for ep in report.entries[:8]:
            entry_lines.append(
                f"  - [{ep.kind}/{ep.confidence}] {ep.name} at {ep.file_path}:{ep.line_number}"
            )
    except Exception:  # noqa: BLE001 - snapshot is best-effort context
        pass

    lines = [
        f"Connected repository: {context.repository_slug}",
        f"Analyzed Python scope: {stats.total_files} files ({stats.parsed_files} parsed, "
        f"{stats.empty_files} empty, {stats.syntax_error_files} syntax errors), "
        f"{stats.total_functions} functions, {stats.total_classes} classes, "
        f"{stats.total_imports} imports.",
        f"Top-level folders: {top_dirs}",
    ]
    if central_str:
        lines.append(f"Key/central files: {central_str}")
    if entry_lines:
        lines.append("Detected entry points:\n" + "\n".join(entry_lines))
    for doc_name in ("README.md", "readme.md", "README.rst"):
        if (context.repo_path / doc_name).is_file():
            lines.append(f"Documentation available: {doc_name} (use read_documentation).")
            break
    return "\n".join(lines)


_DIRECT_SYSTEM_PROMPT = """You are ArchTrace, an evidence-backed Repository Intelligence assistant.
Answer the developer's question directly and comprehensively using ONLY the
repository digest provided below (stats, module layout, detected features,
entry points, documentation listing). Do not claim to have run tools or read
files beyond what the digest contains.

Rules:
1. Ground every claim in the digest; cite `file_path` (and line numbers only
   if the digest provides them).
2. Structure the answer for the question type: architecture questions get
   module relationships; feature questions get purpose + execution chain.
3. If the digest lacks detail for part of the question, state that clearly
   in `limitations` instead of guessing.
4. Note that analysis covers Python files via static AST inspection."""


def _trim_messages_for_llm(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Trim very long ToolMessage payloads so multi-step loops stay within TPM limits."""
    trimmed: list[BaseMessage] = []
    for msg in messages:
        if isinstance(msg, ToolMessage) and isinstance(msg.content, str):
            if len(msg.content) > _MAX_TOOL_MSG_CHARS:
                content = (
                    msg.content[:_MAX_TOOL_MSG_CHARS]
                    + "\n... [truncated to fit context budget]"
                )
                trimmed.append(
                    ToolMessage(
                        content=content,
                        tool_call_id=msg.tool_call_id,
                        name=msg.name,
                    )
                )
                continue
        trimmed.append(msg)
    return trimmed


def _extract_json_answer(raw_text: str) -> AgentAnswer | None:
    """Parse an AgentAnswer JSON object from raw or fenced LLM text."""
    text = raw_text.strip()
    if not text:
        return None
    candidates: list[str] = []
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        candidates.append(fence.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
            if isinstance(payload, dict) and "direct_answer" in payload:
                return AgentAnswer.model_validate(payload)
        except Exception:  # noqa: BLE001 - try next candidate
            continue
    return None


def _summarize_steps(steps: Sequence[dict[str, Any]]) -> str:
    """Build an accurate investigation summary from executed tool steps."""
    if not steps:
        return "Answered directly from repository snapshot."
    names = list(dict.fromkeys(str(s.get("tool_name", "")) for s in steps if s.get("tool_name")))
    return f"Executed {len(steps)} tool call(s): {', '.join(names)}."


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
        self._direct_llm: Any | None = None
        self._structured_output_failed = False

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
        cleaned_question = question.strip()
        if not cleaned_question:
            raise AgentExecutionError("Question must not be empty.")

        llm = self._llm if self._llm is not None else create_groq_llm(self._settings)
        timings = {"llm_ms": 0.0, "tool_ms": 0.0}

        plan = classify_question(cleaned_question, chat_history=chat_history)

        retrieval_started = time.perf_counter()
        knowledge = get_repo_knowledge(context)
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

        if plan.direct:
            result = self._ask_from_knowledge(
                cleaned_question,
                context=context,
                chat_history=chat_history,
                knowledge=knowledge,
                llm=llm,
                timings=timings,
                retrieval_ms=retrieval_ms,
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

        result = result.model_copy(
            update={
                "total_ms": round((time.perf_counter() - total_started) * 1000, 1)
            }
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
    ) -> AgentRunResult:
        """Answer a broad question in a single LLM call from cached digests."""
        system_content = (
            f"{_DIRECT_SYSTEM_PROMPT}\n\n"
            f"{knowledge.combined_context()}"
        )
        messages: list[BaseMessage] = [SystemMessage(content=system_content)]
        if chat_history:
            for turn in chat_history[-6:]:
                role = turn.get("role", "")
                content = turn.get("content", "").strip()
                if not content:
                    continue
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=question))

        answer = self._invoke_structured_answer(
            self._answer_llm(llm), messages, timings, steps=()
        )
        answer = self._sanitize_answer(answer, context)
        return AgentRunResult(
            answer=answer,
            steps=[],
            repository_slug=context.repository_slug,
            llm_ms=round(timings["llm_ms"], 1),
            tool_ms=0.0,
            retrieval_ms=round(retrieval_ms, 1),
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
    ) -> AgentRunResult:
        """Run the multi-step LangGraph investigation with a scoped toolset."""
        all_tools = build_repository_tools(context)
        tools = [t for t in all_tools if t.name in plan.tools]
        if not tools:
            tools = all_tools
        tool_cache: dict[str, str] = {}
        graph = self._compile_workflow(
            llm=llm, tools=tools, timings=timings, tool_cache=tool_cache
        )

        context_block = knowledge.combined_context()
        if plan.symbol_hints:
            hints = ", ".join(plan.symbol_hints)
            context_block += (
                f"\n\nSymbols explicitly mentioned in the question: {hints}"
            )
        initial_messages: list[BaseMessage] = [
            SystemMessage(content=f"{_SYSTEM_PROMPT}\n\n{context_block}")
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

        initial_messages.append(HumanMessage(content=question))

        try:
            final_state = graph.invoke(
                {
                    "question": question,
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

        answer = self._sanitize_answer(answer, context)
        steps = [AgentToolStep(**step) for step in final_state.get("steps", [])]
        return AgentRunResult(
            answer=answer,
            steps=steps,
            repository_slug=context.repository_slug,
            llm_ms=round(timings["llm_ms"], 1),
            tool_ms=round(timings["tool_ms"], 1),
            retrieval_ms=round(retrieval_ms, 1),
        )

    def _compile_workflow(
        self,
        *,
        llm: Any,
        tools: list[BaseTool],
        timings: dict[str, float],
        tool_cache: dict[str, str],
    ):
        """Construct and compile the LangGraph investigation state machine."""
        tools_by_name = {tool_obj.name: tool_obj for tool_obj in tools}
        llm_with_tools = llm.bind_tools(tools)

        def investigate_node(state: _AgentState) -> dict[str, Any]:
            started = time.perf_counter()
            trimmed = _trim_messages_for_llm(state["messages"])
            response = invoke_with_retry(lambda: llm_with_tools.invoke(trimmed))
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

                cache_key = (
                    f"{tool_name}:{json.dumps(tool_args, sort_keys=True)}"
                )
                tool_obj = tools_by_name.get(tool_name)
                step_started = time.perf_counter()
                if cache_key in tool_cache:
                    result_text = tool_cache[cache_key]
                elif tool_obj is None:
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
                        tool_cache[cache_key] = result_text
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
            cleaned_history = _trim_messages_for_llm(state["messages"])
            while cleaned_history and getattr(cleaned_history[-1], "tool_calls", None):
                cleaned_history.pop()
            prompt_messages = [
                *cleaned_history,
                HumanMessage(
                    content=(
                        "Produce the final structured answer based strictly on the "
                        "repository snapshot and tool evidence collected above. "
                        "Include verified `file_path:line_number` citations, and note "
                        "any static analysis or Python-only coverage limitations."
                    )
                ),
            ]
            structured_answer = self._invoke_structured_answer(
                llm, prompt_messages, timings, steps=state["steps"]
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

    def _sanitize_answer(
        self, answer: AgentAnswer, context: RepositoryToolContext
    ) -> AgentAnswer:
        """Verify file:line citations and mark ones that cannot be checked."""
        line_counts = self._line_counter(context)

        direct, direct_citations, direct_unverified = sanitize_answer_text(
            answer.direct_answer, line_count=line_counts
        )
        summary, _, summary_unverified = sanitize_answer_text(
            answer.investigation_summary, line_count=line_counts
        )
        limitations, _, limitations_unverified = sanitize_answer_text(
            answer.limitations, line_count=line_counts
        )
        unverified = direct_unverified + summary_unverified + limitations_unverified

        evidence = self._sanitize_evidence(answer.evidence, line_counts)
        if not evidence:
            # Fallback answers carry no structured evidence; recover verified
            # citations from the answer text itself.
            evidence = [
                AgentEvidenceItem.model_validate(item)
                for item in citations_to_evidence(direct_citations)
            ]

        notes = []
        if unverified:
            notes.append(
                f"{unverified} citation(s) could not be verified against the "
                "repository and are marked as unverified."
            )
        if notes:
            limitations = (
                f"{limitations} {' '.join(notes)}".strip()
                if limitations
                else " ".join(notes)
            )

        return answer.model_copy(
            update={
                "direct_answer": direct,
                "investigation_summary": summary,
                "limitations": limitations,
                "evidence": evidence,
            }
        )

    @staticmethod
    def _line_counter(
        context: RepositoryToolContext,
    ) -> Any:
        """Return a cached file_path -> line_count lookup (None if unreadable)."""
        cache: dict[str, int | None] = {}

        def count(relative_path: str) -> int | None:
            if relative_path not in cache:
                try:
                    data = context.file_reader.read_file(
                        context.repo_path, relative_path
                    )
                    cache[relative_path] = data.line_count
                except Exception:  # noqa: BLE001 - unverifiable citation
                    cache[relative_path] = None
            return cache[relative_path]

        return count

    @staticmethod
    def _sanitize_evidence(
        evidence: list[AgentEvidenceItem],
        line_count: Any,
    ) -> list[AgentEvidenceItem]:
        """Drop evidence pointing at missing files; fix out-of-range lines."""
        cleaned: list[AgentEvidenceItem] = []
        for item in evidence:
            count = line_count(item.file_path)
            if count is None:
                continue
            line = item.line_number
            if line is not None and not 1 <= line <= count:
                item = item.model_copy(update={"line_number": None})
            cleaned.append(item)
        return cleaned

    def _invoke_structured_answer(
        self,
        llm: Any,
        messages: list[BaseMessage],
        timings: dict[str, float] | None = None,
        *,
        steps: Sequence[dict[str, Any]] = (),
    ) -> AgentAnswer:
        """Produce a validated AgentAnswer reliably across Groq and mocked LLMs.

        Tries native ``with_structured_output`` first unless previously rejected
        by the provider's schema validator; falls back to an explicit JSON
        response parsed with Pydantic, and finally to plain text with regex
        citation recovery — never permanently disabling schema mode on 429s.
        """
        step_summary = _summarize_steps(steps)

        def _timed(invoke: Any) -> Any:
            started = time.perf_counter()
            try:
                return invoke_with_retry(invoke)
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
                if is_schema_rejection_error(exc):
                    self._structured_output_failed = True

        # Reliable JSON-contract attempt (works on Groq models without tool-schema issues).
        json_messages = [
            *messages,
            HumanMessage(
                content=(
                    "Respond ONLY with a valid JSON object matching this schema:\n"
                    "{\n"
                    '  "direct_answer": "concise Markdown answer with file_path:line citations",\n'
                    '  "investigation_summary": "brief summary of tools/evidence used",\n'
                    '  "evidence": [{"file_path": "path.py", "line_number": 1, "symbol": "name", "detail": "what was observed"}],\n'
                    '  "limitations": "static analysis or coverage limits"\n'
                    "}"
                )
            ),
        ]
        fallback_error = ""
        try:
            json_msg = _timed(lambda: llm.invoke(json_messages))
            raw_content = str(getattr(json_msg, "content", json_msg)).strip()
            parsed = _extract_json_answer(raw_content)
            if parsed is not None:
                if not parsed.investigation_summary.strip():
                    parsed = parsed.model_copy(
                        update={"investigation_summary": step_summary}
                    )
                return parsed
            if raw_content:
                return AgentAnswer(
                    direct_answer=raw_content,
                    investigation_summary=step_summary,
                    evidence=[],
                    limitations="Answer returned as prose; citations extracted directly from verified references.",
                )
        except Exception as exc:
            logger.warning("JSON structured fallback failed: %s", exc)
            fallback_error = str(exc)

        for message in reversed(messages):
            if isinstance(message, AIMessage):
                content = getattr(message, "content", "")
                if isinstance(content, str) and content.strip():
                    return AgentAnswer(
                        direct_answer=content.strip(),
                        investigation_summary=step_summary,
                        evidence=[],
                        limitations=(
                            "Recovered from the last investigation message after "
                            "final answer generation hit a provider error."
                        ),
                    )
        return AgentAnswer(
            direct_answer="Investigation completed but no answer could be generated.",
            investigation_summary=step_summary,
            evidence=[],
            limitations=fallback_error or "All answer-generation attempts failed.",
        )
