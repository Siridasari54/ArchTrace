"""Orchestration service for Phase 5 change impact analysis."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx
from langchain_core.messages import HumanMessage, SystemMessage

from repository_intelligence.agent.llm import create_groq_llm, invoke_with_retry
from repository_intelligence.analysis.ast_parser import PythonASTParser
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import (
    AgentConfigurationError,
    FileReadError,
    RepositoryNotFoundError,
)
from repository_intelligence.core.models import (
    FunctionCallRelation,
    RepositoryAnalysisResult,
)
from repository_intelligence.impact.git_diff import (
    detect_git_changes,
    parse_unified_diff,
)
from repository_intelligence.impact.impact_analyzer import (
    assess_change_risk,
    check_caller_compatibility,
    detect_changed_functions,
    identify_affected_files_and_tests,
)
from repository_intelligence.impact.models import (
    ChangeImpactReport,
    ChangedFunctionInfo,
    GitDiffEntry,
)
from repository_intelligence.ingestion.file_reader import SafeFileReader
from repository_intelligence.services.dependency_service import DependencyService

logger = logging.getLogger(__name__)


class ChangeImpactService:
    """Coordinate Git diff detection, AST change analysis, graph impact, and Groq explanation."""

    def __init__(
        self,
        settings: RepositorySettings | None = None,
        *,
        file_reader: SafeFileReader | None = None,
        dependency_service: DependencyService | None = None,
        ast_parser: PythonASTParser | None = None,
        llm: Any | None = None,
    ) -> None:
        self._settings = settings or RepositorySettings()
        self._file_reader = file_reader or SafeFileReader(self._settings)
        self._dependency_service = dependency_service or DependencyService(
            self._settings, file_reader=self._file_reader
        )
        self._ast_parser = ast_parser or PythonASTParser()
        self._llm = llm

    def analyze_git_changes(
        self,
        repo_path: Path | str,
        analysis: RepositoryAnalysisResult,
        file_graph: nx.DiGraph,
        call_graph: nx.DiGraph,
        *,
        base_ref: str | None = None,
        head_ref: str | None = None,
        include_ai_explanation: bool = False,
    ) -> ChangeImpactReport:
        """Detect changed files via Git diff and compute full impact report."""
        root = self._validate_repo_path(repo_path)
        diff_report = detect_git_changes(
            root,
            settings=self._settings,
            file_reader=self._file_reader,
            base_ref=base_ref,
            head_ref=head_ref,
        )
        if not diff_report.entries:
            return ChangeImpactReport(
                baseline_source=diff_report.baseline_source,
                baseline_note=diff_report.note,
            )

        changed_functions = detect_changed_functions(
            diff_report.entries, parser=self._ast_parser
        )
        changed_files = tuple(entry.file_path for entry in diff_report.entries)
        return self._build_impact_report(
            repo_root=root,
            baseline_source=diff_report.baseline_source,
            baseline_note=diff_report.note,
            changed_files=changed_files,
            changed_functions=changed_functions,
            analysis=analysis,
            file_graph=file_graph,
            call_graph=call_graph,
            include_ai_explanation=include_ai_explanation,
        )

    def analyze_unified_diff(
        self,
        repo_path: Path | str,
        analysis: RepositoryAnalysisResult,
        file_graph: nx.DiGraph,
        call_graph: nx.DiGraph,
        *,
        diff_text: str,
        include_ai_explanation: bool = False,
    ) -> ChangeImpactReport:
        """Parse a pasted unified PR/git diff in memory and compute full impact report."""
        root = self._validate_repo_path(repo_path)
        diff_report = parse_unified_diff(
            diff_text,
            root,
            settings=self._settings,
            file_reader=self._file_reader,
        )
        if not diff_report.entries:
            return ChangeImpactReport(
                baseline_source=diff_report.baseline_source,
                baseline_note=diff_report.note,
            )

        changed_functions = detect_changed_functions(
            diff_report.entries, parser=self._ast_parser
        )
        changed_files = tuple(entry.file_path for entry in diff_report.entries)
        return self._build_impact_report(
            repo_root=root,
            baseline_source=diff_report.baseline_source,
            baseline_note=diff_report.note,
            changed_files=changed_files,
            changed_functions=changed_functions,
            analysis=analysis,
            file_graph=file_graph,
            call_graph=call_graph,
            include_ai_explanation=include_ai_explanation,
        )

    def analyze_manual_selection(
        self,
        repo_path: Path | str,
        analysis: RepositoryAnalysisResult,
        file_graph: nx.DiGraph,
        call_graph: nx.DiGraph,
        *,
        file_path: str,
        function_qnames: Sequence[str] | None = None,
        baseline_source_code: str | None = None,
        modified_source_code: str | None = None,
        include_ai_explanation: bool = False,
    ) -> ChangeImpactReport:
        """Analyze change impact for a selected file/functions or custom source comparison."""
        root = self._validate_repo_path(repo_path)
        current_content = self._read_safe(root, file_path)

        if baseline_source_code is not None or modified_source_code is not None:
            old_src = (
                baseline_source_code
                if baseline_source_code is not None
                else current_content
            )
            new_src = (
                modified_source_code
                if modified_source_code is not None
                else current_content
            )
            entry = GitDiffEntry(
                file_path=file_path,
                status="modified",
                old_content=old_src,
                new_content=new_src,
            )
            changed_functions = detect_changed_functions(
                (entry,), parser=self._ast_parser
            )
            note = f"Compared provided baseline and modified source for '{file_path}'."
            source_label = "manual_comparison"
        else:
            changed_functions = self._functions_for_selection(
                analysis, file_path=file_path, function_qnames=function_qnames
            )
            note = (
                f"Static impact simulation for selected file '{file_path}' "
                f"({len(changed_functions)} symbol(s) selected)."
            )
            source_label = "manual_selection"

        return self._build_impact_report(
            repo_root=root,
            baseline_source=source_label,
            baseline_note=note,
            changed_files=(file_path,),
            changed_functions=changed_functions,
            analysis=analysis,
            file_graph=file_graph,
            call_graph=call_graph,
            include_ai_explanation=include_ai_explanation,
        )

    def _build_impact_report(
        self,
        *,
        repo_root: Path,
        baseline_source: str,
        baseline_note: str,
        changed_files: tuple[str, ...],
        changed_functions: list[ChangedFunctionInfo],
        analysis: RepositoryAnalysisResult,
        file_graph: nx.DiGraph,
        call_graph: nx.DiGraph,
        include_ai_explanation: bool,
    ) -> ChangeImpactReport:
        sources_by_file = self._load_sources(repo_root, analysis)
        direct_callers_by_fn: dict[str, list[FunctionCallRelation]] = {}
        direct_callers: list[FunctionCallRelation] = []
        indirect_callers: list[FunctionCallRelation] = []

        seen_direct: set[tuple[str, int]] = set()
        seen_indirect: set[str] = set()

        for chg in changed_functions:
            node_id = f"{chg.file_path}::{chg.qualified_name}"
            callers = self._dependency_service.get_callers(call_graph, node_id)
            direct_callers_by_fn[node_id] = callers
            direct_ids = {c.function_id for c in callers}

            for c in callers:
                key = (c.function_id, c.call_line)
                if key not in seen_direct:
                    seen_direct.add(key)
                    direct_callers.append(c)

            if node_id in call_graph:
                # nx.ancestors handles cycles safely
                for ancestor_id in sorted(nx.ancestors(call_graph, node_id)):
                    if ancestor_id in direct_ids or ancestor_id == node_id:
                        continue
                    if ancestor_id in seen_indirect:
                        continue
                    seen_indirect.add(ancestor_id)
                    data = call_graph.nodes[ancestor_id]
                    indirect_callers.append(
                        FunctionCallRelation(
                            function_id=ancestor_id,
                            name=str(data.get("qualified_name", ancestor_id)),
                            file_path=str(data.get("file_path", "")),
                            start_line=int(data.get("start_line", 1)),
                            call_line=int(data.get("start_line", 1)),
                            class_name=data.get("class_name"),
                        )
                    )

        caller_warnings = check_caller_compatibility(
            changed_functions, direct_callers_by_fn, sources_by_file
        )
        breaking_changes: list[str] = []
        for chg in changed_functions:
            for sig_change in chg.signature_changes:
                if sig_change.is_breaking:
                    breaking_changes.append(
                        f"{chg.file_path}::{chg.qualified_name}: {sig_change.detail}"
                    )
        for warn in caller_warnings:
            if not warn.verified:
                continue
            breaking_changes.append(
                f"{warn.caller_file}:{warn.call_line} ({warn.callee_name}): {warn.reason}"
            )
        breaking_changes = list(dict.fromkeys(breaking_changes))

        affected_files, recommended_tests = identify_affected_files_and_tests(
            changed_files=changed_files,
            changed_functions=changed_functions,
            direct_callers=direct_callers,
            indirect_callers=indirect_callers,
            file_graph=file_graph,
            analysis=analysis,
            sources_by_file=sources_by_file,
        )

        risk = assess_change_risk(
            changed_functions=changed_functions,
            direct_callers=direct_callers,
            indirect_callers=indirect_callers,
            breaking_changes=breaking_changes,
            recommended_tests=recommended_tests,
        )

        preliminary_report = ChangeImpactReport(
            baseline_source=baseline_source,
            baseline_note=baseline_note,
            changed_files=changed_files,
            changed_functions=tuple(changed_functions),
            direct_callers=tuple(direct_callers),
            indirect_callers=tuple(indirect_callers),
            affected_files=tuple(affected_files),
            breaking_changes=tuple(breaking_changes),
            caller_warnings=tuple(caller_warnings),
            risk=risk,
            recommended_tests=tuple(recommended_tests),
        )

        explanation = self.generate_explanation(
            preliminary_report, use_llm=include_ai_explanation
        )
        return ChangeImpactReport(
            baseline_source=preliminary_report.baseline_source,
            baseline_note=preliminary_report.baseline_note,
            changed_files=preliminary_report.changed_files,
            changed_functions=preliminary_report.changed_functions,
            direct_callers=preliminary_report.direct_callers,
            indirect_callers=preliminary_report.indirect_callers,
            affected_files=preliminary_report.affected_files,
            breaking_changes=preliminary_report.breaking_changes,
            caller_warnings=preliminary_report.caller_warnings,
            risk=preliminary_report.risk,
            recommended_tests=preliminary_report.recommended_tests,
            ai_explanation=explanation,
        )

    def generate_explanation(
        self,
        report: ChangeImpactReport,
        *,
        use_llm: bool = True,
    ) -> str:
        """Generate an evidence-backed impact explanation using Groq or static fallback."""
        fallback = self._format_static_explanation(report)
        if not use_llm:
            return fallback

        try:
            llm = self._llm if self._llm is not None else create_groq_llm(self._settings)
        except AgentConfigurationError as exc:
            return f"{fallback}\n\n_Groq AI explanation unavailable: {exc}_"

        evidence_payload = {
            "changed_files": list(report.changed_files),
            "changed_functions": [
                {
                    "qualified_name": c.qualified_name,
                    "file_path": c.file_path,
                    "change_type": c.change_type,
                    "signature_changes": [s.detail for s in c.signature_changes],
                }
                for c in report.changed_functions
            ],
            "affected_files": [
                {
                    "file_path": f.file_path,
                    "impact_level": f.impact_level,
                    "reasons": list(f.reasons),
                }
                for f in report.affected_files
            ],
            "breaking_changes": list(report.breaking_changes),
            "risk": {
                "score": report.risk.score,
                "level": report.risk.level,
                "reasons": list(report.risk.reasons),
            },
            "recommended_tests": [
                {"test_file": t.test_file, "reasons": list(t.reasons)}
                for t in report.recommended_tests
            ],
        }
        messages = [
            SystemMessage(
                content=(
                    "You are ArchTrace Change Impact Analyst. Explain the static analysis "
                    "impact report in clear developer language. Cite ONLY files, functions, "
                    "line numbers, and issues present in the JSON evidence. Clearly label "
                    "uncertain conclusions as static best-effort estimates."
                )
            ),
            HumanMessage(
                content=(
                    "Summarize the change impact using sections: Changed Symbols, "
                    "Potentially Affected Files, Potential Breaking Issues, Risk Assessment, "
                    "and Recommended Tests.\n\nEvidence JSON:\n"
                    f"{json.dumps(evidence_payload, indent=2)}"
                )
            ),
        ]
        try:
            response = invoke_with_retry(lambda: llm.invoke(messages))
            content = getattr(response, "content", str(response)).strip()
            return content or fallback
        except Exception as exc:
            logger.warning("Groq impact explanation failed: %s", exc)
            return f"{fallback}\n\n_Groq AI explanation failed: {exc}_"

    @staticmethod
    def _format_static_explanation(report: ChangeImpactReport) -> str:
        lines: list[str] = []
        if report.changed_functions:
            fn_list = ", ".join(f"`{c.qualified_name}`" for c in report.changed_functions[:5])
            lines.append(f"**Changed Function(s):** {fn_list}")
        else:
            lines.append(
                f"**Changed File(s):** {', '.join(f'`{f}`' for f in report.changed_files)}"
            )

        if report.affected_files:
            lines.append("\n**Potentially Affected Files (static best-effort):**")
            for item in report.affected_files[:10]:
                lines.append(
                    f"- `{item.file_path}` ({item.impact_level}): {'; '.join(item.reasons)}"
                )
        else:
            lines.append("\n**Potentially Affected Files:** None detected statically.")

        if report.breaking_changes:
            lines.append("\n**Potential Breaking Issues:**")
            for issue in report.breaking_changes:
                lines.append(f"- {issue}")

        lines.append(
            f"\n**Risk Level:** {report.risk.level} ({report.risk.score}/100) — "
            f"{report.risk.disclaimer}"
        )
        if report.recommended_tests:
            lines.append("\n**Recommended Tests:**")
            for rec in report.recommended_tests:
                lines.append(f"- `{rec.test_file}`: {'; '.join(rec.reasons)}")
            lines.append(f"\nSuggested command: `{report.recommended_tests[0].suggested_command}`")
        else:
            lines.append("\n**Recommended Tests:** No evidence-backed test files identified.")
        return "\n".join(lines)

    @staticmethod
    def _validate_repo_path(repo_path: Path | str) -> Path:
        root = Path(repo_path)
        if not root.exists() or not root.is_dir():
            raise RepositoryNotFoundError(
                f"Repository directory does not exist: {root}"
            )
        return root.resolve()

    def _read_safe(self, repo_root: Path, rel_path: str) -> str:
        try:
            return self._file_reader.read_file(repo_root, rel_path).content
        except FileReadError:
            return ""

    def _load_sources(
        self, repo_root: Path, analysis: RepositoryAnalysisResult
    ) -> dict[str, str]:
        sources: dict[str, str] = {}
        for parsed in analysis.files:
            content = self._read_safe(repo_root, parsed.file_path)
            if content:
                sources[parsed.file_path] = content
        return sources

    @staticmethod
    def _functions_for_selection(
        analysis: RepositoryAnalysisResult,
        *,
        file_path: str,
        function_qnames: Sequence[str] | None,
    ) -> list[ChangedFunctionInfo]:
        selected = set(function_qnames) if function_qnames else None
        results: list[ChangedFunctionInfo] = []
        for parsed in analysis.files:
            if parsed.file_path != file_path:
                continue
            for fn in parsed.functions:
                if selected is None or fn.name in selected:
                    results.append(
                        ChangedFunctionInfo(
                            name=fn.name,
                            qualified_name=fn.name,
                            file_path=file_path,
                            change_type="modified",
                            new_start_line=fn.start_line,
                            new_parameters=fn.parameters,
                        )
                    )
            for cls in parsed.classes:
                for method in cls.methods:
                    qname = f"{cls.name}.{method.name}"
                    if selected is None or qname in selected or method.name in selected:
                        results.append(
                            ChangedFunctionInfo(
                                name=method.name,
                                qualified_name=qname,
                                file_path=file_path,
                                change_type="modified",
                                new_start_line=method.start_line,
                                new_parameters=method.parameters,
                            )
                        )
        return results
