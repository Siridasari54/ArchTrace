"""Symbol search, reference inspection, and AI explanation helpers."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    AgentConfigurationError,
    CodeIntelligenceService,
    DependencyService,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
    SymbolMatch,
)
from repository_intelligence.explainer import explain_symbol

from ui.common import get_or_build_graphs, get_or_run_analysis


def iter_symbol_matches(
    analysis: RepositoryAnalysisResult,
) -> list[SymbolMatch]:
    """Collect functions, methods, and classes as selectable SymbolMatches."""
    matches: list[SymbolMatch] = []
    for parsed in analysis.files:
        for fn in parsed.functions:
            matches.append(
                SymbolMatch(
                    name=fn.name,
                    symbol_type="function",
                    file_path=fn.file_path,
                    start_line=fn.start_line,
                    end_line=fn.end_line,
                    class_name=fn.class_name,
                    signature=fn.signature,
                )
            )
        for cls in parsed.classes:
            matches.append(
                SymbolMatch(
                    name=cls.name,
                    symbol_type="class",
                    file_path=cls.file_path,
                    start_line=cls.start_line,
                    end_line=cls.end_line,
                    signature=f"class {cls.name}",
                )
            )
            for method in cls.methods:
                matches.append(
                    SymbolMatch(
                        name=method.name,
                        symbol_type="method",
                        file_path=method.file_path,
                        start_line=method.start_line,
                        end_line=method.end_line,
                        class_name=cls.name,
                        signature=method.signature,
                    )
                )
    return matches


def render_reference_panel(
    code_service: CodeIntelligenceService,
    repo_result: RepositoryIngestionResult,
    symbol_name: str,
    *,
    key_prefix: str,
    class_name: str | None = None,
) -> None:
    """Show best-effort static AST references for a symbol (cached per session)."""
    cache: dict[str, object] = st.session_state.setdefault("symbol_ref_cache", {})
    qualified_name = f"{class_name}.{symbol_name}" if class_name else symbol_name
    cache_key = f"{key_prefix}:{qualified_name}"
    if cache_key not in cache:
        with st.spinner("Finding references..."):
            cache[cache_key] = code_service.find_references(
                repo_result.local_path,
                symbol_name,
                file_paths=repo_result.file_paths,
                class_name=class_name,
            )
    references = cache[cache_key]
    st.caption(f"Found {len(references)} static reference(s).")
    if references:
        for idx, ref in enumerate(references):
            context = ref.context or "View source location"
            label = (
                f"{ref.file_path}:{ref.line_number} "
                f"[{ref.reference_kind}] {context}"
            )
            if st.button(
                label,
                key=f"{key_prefix}_ref_{idx}_{ref.file_path}_{ref.line_number}",
                use_container_width=True,
            ):
                st.session_state["explorer_file"] = ref.file_path
                st.session_state["explorer_target_file"] = ref.file_path
                st.session_state["explorer_target_line"] = ref.line_number
                st.session_state.pop("explorer_show_full_file", None)
                st.rerun()


def render_symbol_explanation(
    code_service: CodeIntelligenceService,
    dep_service: DependencyService,
    repo_result: RepositoryIngestionResult,
    match: SymbolMatch,
    *,
    key_prefix: str,
) -> None:
    """Generate and display an AI explanation for the selected symbol."""
    cache: dict[str, str] = st.session_state.setdefault("symbol_explain_cache", {})
    slug = repo_result.repository.slug
    qname = (
        f"{match.class_name}.{match.name}" if match.class_name else match.name
    )
    cache_key = f"{slug}:{key_prefix}:{qname}"
    go_key = f"{cache_key}_go"

    label = (
        "Regenerate AI explanation" if cache_key in cache
        else "Explain this symbol with AI"
    )
    if st.button(label, key=f"{key_prefix}_btn"):
        st.session_state.pop(cache_key, None)
        st.session_state[go_key] = True

    if go_key in st.session_state and cache_key not in cache:
        try:
            analysis = get_or_run_analysis(code_service, repo_result)
            _, _, call_graph, _ = get_or_build_graphs(
                code_service, dep_service, repo_result
            )
            callers = _format_relations(
                dep_service.get_callers(call_graph, qname)
            )
            callees = _format_relations(
                dep_service.get_callees(call_graph, qname)
            )
            with st.spinner("Generating AI explanation..."):
                cache[cache_key] = explain_symbol(
                    match,
                    repo_path=repo_result.local_path,
                    analysis=analysis,
                    code_service=code_service,
                    file_paths=repo_result.file_paths,
                    callers=callers,
                    callees=callees,
                )
        except AgentConfigurationError as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001 - surface gracefully in UI
            st.error(f"AI explanation failed: {exc}")
        finally:
            st.session_state.pop(go_key, None)

    if cache_key in cache:
        with st.expander("AI Explanation", expanded=True):
            st.markdown(cache[cache_key])


def _format_relations(relations) -> list[str]:
    """Format call-graph relations as 'name (file:line)' strings."""
    return [
        f"{rel.name} ({rel.file_path}:{rel.call_line})"
        for rel in relations[:20]
    ]
