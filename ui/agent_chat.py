"""Ask Your Codebase page: LangGraph tool-using repository Q&A."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    AgentConfigurationError,
    AgentExecutionError,
    CodeIntelligenceService,
    DependencyService,
    RepositoryIngestionResult,
    RepositoryInvestigationAgent,
)
from repository_intelligence.agent.tools import RepositoryToolContext
from repository_intelligence.ingestion.file_reader import SafeFileReader

from ui.analysis_inspect import (
    iter_symbol_matches,
    render_symbol_explanation,
)
from ui.common import get_or_build_graphs, page_header

SUGGESTED_QUESTIONS = [
    "Explain this entire project in simple terms.",
    "What problem does this project solve?",
    "Explain the overall architecture and folder structure.",
    "Where does the application start executing?",
    "Explain the login flow step by step.",
    "How do the main modules interact?",
    "Which functions are responsible for authentication?",
    "If I modify this function, what might be affected?",
]


def render_agent_chat(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    agent: RepositoryInvestigationAgent,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render the Phase 4 LangGraph tool-using repository Q&A interface."""
    page_header(
        "Ask Your Codebase",
        "Tool-using LangGraph + Groq investigation agent. Inspects symbols, "
        "references, source files, callers, callees, and dependencies.",
    )
    if st.button("Clear Chat"):
        st.session_state["agent_chat_history"] = []

    if st.session_state.get("agent_chat_repo_slug") != repo_result.repository.slug:
        st.session_state["agent_chat_repo_slug"] = repo_result.repository.slug
        st.session_state["agent_chat_history"] = []

    history: list[dict] = st.session_state.setdefault("agent_chat_history", [])
    analysis, file_graph, call_graph, _ = get_or_build_graphs(
        code_service, dep_service, repo_result
    )

    for entry in history:
        _render_chat_entry(entry)

    _render_suggested_questions(bool(history))
    _render_symbol_explainer(
        code_service, dep_service, repo_result, analysis
    )

    typed_question = st.chat_input(
        "Ask a question about this repository (e.g., Where is authentication implemented?)"
    )
    pending_question = st.session_state.pop("agent_pending_question", None)
    question = typed_question or pending_question
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)

    context = RepositoryToolContext(
        repo_path=repo_result.local_path,
        repository_slug=repo_result.repository.slug,
        analysis=analysis,
        file_graph=file_graph,
        call_graph=call_graph,
        code_service=code_service,
        dependency_service=dep_service,
        file_reader=SafeFileReader(code_service.settings),
    )
    simple_history = [
        {"role": m["role"], "content": m["content"]} for m in history
    ]
    try:
        with st.spinner("Investigating repository using analysis tools..."):
            run_result = agent.ask(
                question, context=context, chat_history=simple_history
            )
    except AgentConfigurationError as exc:
        st.error(str(exc))
        return
    except AgentExecutionError as exc:
        st.error(f"Agent investigation failed: {exc}")
        return

    history.append({"role": "user", "content": question})
    history.append(_build_assistant_entry(run_result))
    st.rerun()


def _render_symbol_explainer(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
    analysis,
) -> None:
    """Let users pick a function, method, or class for an AI explanation."""
    matches = iter_symbol_matches(analysis)
    if not matches:
        return
    st.divider()
    st.subheader("Explain a specific symbol")
    st.caption(
        "Pick a function, method, or class for a step-by-step explanation "
        "grounded in its source code, callers, and callees."
    )
    options = {
        f"{m.symbol_type}: "
        f"{m.class_name + '.' if m.class_name else ''}{m.name} "
        f"({m.file_path}:{m.start_line})": m
        for m in matches
    }
    selected = st.selectbox(
        "Symbol", options=list(options), key="ask_symbol_select"
    )
    render_symbol_explanation(
        code_service,
        dep_service,
        repo_result,
        options[selected],
        key_prefix="ask_symbol",
    )


def _render_suggested_questions(has_history: bool) -> None:
    """Render clickable example questions that prefill an investigation."""
    with st.expander("Suggested Questions", expanded=not has_history):
        st.caption("Click a question to investigate it, or type your own below.")
        for row_start in range(0, len(SUGGESTED_QUESTIONS), 2):
            col_a, col_b = st.columns(2)
            for col, text in zip(
                (col_a, col_b), SUGGESTED_QUESTIONS[row_start : row_start + 2]
            ):
                if col.button(text, key=f"suggested_q_{row_start}_{text[:20]}"):
                    st.session_state["agent_pending_question"] = text


def _render_chat_entry(entry: dict) -> None:
    """Render one stored chat message with evidence and tool steps."""
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry["role"] != "assistant":
            return
        if entry.get("investigation_summary"):
            st.caption(f"Investigation: {entry['investigation_summary']}")
        if entry.get("evidence"):
            with st.expander("Evidence (File Paths & Line Numbers)"):
                st.dataframe(entry["evidence"], use_container_width=True, hide_index=True)
        if entry.get("steps"):
            with st.expander(f"Agent Investigation Steps ({len(entry['steps'])} tool calls)"):
                st.dataframe(entry["steps"], use_container_width=True, hide_index=True)
        if entry.get("llm_ms") or entry.get("tool_ms"):
            st.caption(
                f"Timing: LLM {_fmt_seconds(entry.get('llm_ms', 0))} · "
                f"tools {_fmt_seconds(entry.get('tool_ms', 0))}"
            )
        if entry.get("limitations"):
            st.caption(f"Limitations: {entry['limitations']}")


def _build_assistant_entry(run_result) -> dict:
    """Convert an agent run result into a storable chat history entry."""
    return {
        "role": "assistant",
        "content": run_result.answer.direct_answer,
        "investigation_summary": run_result.answer.investigation_summary,
        "evidence": [
            {
                "File": ev.file_path,
                "Line": ev.line_number if ev.line_number is not None else "—",
                "Symbol": ev.symbol or "—",
                "Detail": ev.detail,
            }
            for ev in run_result.answer.evidence
        ],
        "steps": [
            {
                "Tool": step.tool_name,
                "Arguments": str(step.arguments),
                "Result Preview": step.result_summary,
                "Duration (ms)": step.duration_ms,
            }
            for step in run_result.steps
        ],
        "llm_ms": run_result.llm_ms,
        "tool_ms": run_result.tool_ms,
        "limitations": run_result.answer.limitations,
    }


def _fmt_seconds(ms: float) -> str:
    """Format a millisecond duration as a short human-readable string."""
    return f"{ms / 1000:.1f}s" if ms >= 1000 else f"{ms:.0f}ms"
