"""Ask ArchTrace page: grounded LangGraph repository Q&A with clickable citations."""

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
from ui.common import get_or_build_graphs, open_in_code_explorer
from ui.entry_points import get_entry_point_report
from ui.theme import badge_html, render_page_header


def _build_dynamic_suggestions(
    code_service: CodeIntelligenceService,
    repo_result: RepositoryIngestionResult,
    file_graph,
) -> list[str]:
    """Generate repo-aware starter questions instead of hardcoded auth prompts."""
    questions = [
        "Explain this entire project in simple terms.",
        "Explain the overall architecture and key modules.",
    ]
    try:
        ep_report = get_entry_point_report(code_service, repo_result)
        for ep in ep_report.entries[:2]:
            if ep.kind == "route_handler":
                questions.append(f"Trace how route `{ep.name}` in `{ep.file_path}` works.")
            elif ep.kind == "langgraph_workflow":
                questions.append(f"Explain the LangGraph workflow in `{ep.file_path}` step by step.")
            elif ep.kind == "cli_command":
                questions.append(f"What does CLI command `{ep.name}` in `{ep.file_path}` do?")
            else:
                questions.append(f"Where does execution start around `{ep.file_path}:{ep.line_number}`?")
    except Exception:  # noqa: BLE001
        pass

    if file_graph is not None and len(file_graph.nodes) > 0:
        central = max(
            file_graph.nodes,
            key=lambda n: (file_graph.in_degree(n), file_graph.out_degree(n)),
        )
        questions.append(f"What depends on `{central}`, and what breaks if I change it?")

    questions.append("How do I add a new feature without breaking existing modules?")
    return list(dict.fromkeys(questions))[:6]


def render_agent_chat(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    agent: RepositoryInvestigationAgent,
    repo_result: RepositoryIngestionResult,
) -> None:
    """Render the ArchTrace tool-using repository Q&A interface."""
    render_page_header(
        "Ask ArchTrace",
        "Evidence-backed Q&A over repo layout, routes, workflows, symbols, and call graphs.",
        right_badge="LangGraph + Groq",
    )
    if st.session_state.get("agent_chat_repo_slug") != repo_result.repository.slug:
        st.session_state["agent_chat_repo_slug"] = repo_result.repository.slug
        st.session_state["agent_chat_history"] = []

    history: list[dict] = st.session_state.setdefault("agent_chat_history", [])
    analysis, file_graph, call_graph, call_sites = get_or_build_graphs(
        code_service, dep_service, repo_result
    )

    top_a, top_b = st.columns([4, 1])
    top_a.caption(
        f"Connected to `{repo_result.repository.slug}` · {analysis.stats.total_files} Python files indexed."
    )
    if history and top_b.button("Clear chat", use_container_width=True):
        st.session_state["agent_chat_history"] = []
        st.rerun()

    for idx, entry in enumerate(history):
        _render_chat_entry(entry, idx)

    suggestions = _build_dynamic_suggestions(code_service, repo_result, file_graph)
    _render_suggested_questions(suggestions, bool(history))

    with st.expander("Explain a specific symbol (optional)"):
        _render_symbol_explainer(
            code_service, dep_service, repo_result, analysis
        )

    typed_question = st.chat_input(
        "Ask about architecture, features, execution flows, or change impact..."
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
        call_sites=call_sites,
    )
    simple_history = [
        {"role": m["role"], "content": m["content"]} for m in history
    ]
    try:
        with st.spinner("Analyzing repository and preparing answer..."):
            run_result = agent.ask(
                question, context=context, chat_history=simple_history
            )
    except AgentConfigurationError as exc:
        st.error(str(exc))
        return
    except AgentExecutionError as exc:
        st.error(_friendly_agent_error(exc))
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


def _render_suggested_questions(suggestions: list[str], has_history: bool) -> None:
    """Render clickable repo-aware example questions."""
    with st.expander("Suggested questions (repo-aware)", expanded=not has_history):
        for row_start in range(0, len(suggestions), 2):
            col_a, col_b = st.columns(2)
            for col, text in zip(
                (col_a, col_b), suggestions[row_start : row_start + 2]
            ):
                if col.button(
                    text,
                    key=f"suggested_q_{row_start}_{text[:24]}",
                    use_container_width=True,
                ):
                    st.session_state["agent_pending_question"] = text


def _friendly_agent_error(exc: AgentExecutionError) -> str:
    """Translate raw provider errors into an understandable user message."""
    text = str(exc)
    if "429" in text or "rate limit" in text.lower() or "rate_limit" in text:
        return (
            "The Groq API rate limit was reached after automatic retries. "
            "Wait a few seconds and try again — all static exploration pages remain available."
        )
    if "401" in text or "403" in text or "api_key" in text.lower():
        return (
            "The AI provider rejected the request — check that GROQ_API_KEY "
            "is valid in your environment or .env file."
        )
    return f"ArchTrace could not complete the investigation: {text[:300]}"


def _render_chat_entry(entry: dict, msg_idx: int) -> None:
    """Render one stored chat message with clickable citations and tool trace."""
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry["role"] != "assistant":
            return

        meta_badges: list[str] = []
        ev_count = len(entry.get("evidence") or [])
        if ev_count:
            meta_badges.append(badge_html(f"{ev_count} verified citation(s)", "ok"))
        if entry.get("steps"):
            meta_badges.append(badge_html(f"{len(entry['steps'])} tool call(s)", "info"))
        if entry.get("llm_ms") or entry.get("tool_ms") or entry.get("total_ms"):
            meta_badges.append(
                badge_html(
                    f"total {_fmt_seconds(entry.get('total_ms') or 0)} · "
                    f"LLM {_fmt_seconds(entry.get('llm_ms', 0))} · "
                    f"tools {_fmt_seconds(entry.get('tool_ms', 0))}",
                    "neutral",
                )
            )
        if meta_badges:
            st.markdown("".join(meta_badges), unsafe_allow_html=True)

        evidence = entry.get("evidence") or []
        if evidence:
            with st.expander("Verified evidence & jump to source"):
                for e_idx, ev in enumerate(evidence[:12]):
                    fpath = ev.get("File", "")
                    line = ev.get("Line", "—")
                    sym = ev.get("Symbol", "—")
                    c_txt, c_btn = st.columns([4, 1])
                    c_txt.caption(f"`{fpath}:{line}` · **{sym}** — {ev.get('Detail', '')}")
                    if fpath and c_btn.button(
                        "Open", key=f"ev_jump_{msg_idx}_{e_idx}_{fpath}_{line}"
                    ):
                        open_in_code_explorer(fpath)

        if entry.get("steps"):
            with st.expander(f"Investigation trace ({len(entry['steps'])} steps)"):
                st.dataframe(entry["steps"], use_container_width=True, hide_index=True)

        if entry.get("investigation_summary"):
            st.caption(f"Trace summary: {entry['investigation_summary']}")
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
        "retrieval_ms": run_result.retrieval_ms,
        "total_ms": run_result.total_ms,
        "limitations": run_result.answer.limitations,
    }


def _fmt_seconds(ms: float) -> str:
    """Format a millisecond duration as a short human-readable string."""
    return f"{ms / 1000:.1f}s" if ms >= 1000 else f"{ms:.0f}ms"
