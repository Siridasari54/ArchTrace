"""On-demand AI explanation of a single function, method, or class."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from repository_intelligence.agent.llm import create_groq_llm, invoke_with_retry
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.models import (
    RepositoryAnalysisResult,
    SymbolMatch,
)
from repository_intelligence.ingestion.file_reader import SafeFileReader
from repository_intelligence.services.code_intelligence_service import (
    CodeIntelligenceService,
)

_SNIPPET_CONTEXT_LINES = 15
_MAX_REFERENCES = 20

_GUIDANCE = """You are RepoMind's code explainer. Explain the selected symbol using
ONLY the evidence provided (signature, location, source snippet, static
references, file imports). Cover:

1. What it does and why it is used.
2. How it works, step by step, based on the source snippet.
3. Inputs (parameters) and outputs (return value/annotation).
4. Which functions call it and which it calls, based on references.
5. Related files and dependencies.

Rules:
- Cite `file_path:line_number` for every claim about code.
- References are best-effort static AST findings, not proof of runtime
  behavior; say so when relevant.
- If callers/callees cannot be determined, state that limitation explicitly.
- Never invent line numbers, callers, or behavior not visible in the evidence.
- Keep the explanation concise and readable."""


def explain_symbol(
    match: SymbolMatch,
    *,
    repo_path: Path | str,
    analysis: RepositoryAnalysisResult,
    code_service: CodeIntelligenceService,
    file_paths: Sequence[str],
    settings: RepositorySettings | None = None,
    llm: Any | None = None,
    callers: Sequence[str] = (),
    callees: Sequence[str] = (),
) -> str:
    """Generate a grounded Markdown explanation for one symbol via Groq."""
    cfg = settings or RepositorySettings()
    llm_client = llm if llm is not None else create_groq_llm(cfg)

    evidence = _build_evidence(
        match,
        repo_path=Path(repo_path),
        analysis=analysis,
        code_service=code_service,
        file_paths=file_paths,
        settings=cfg,
        callers=callers,
        callees=callees,
    )
    prompt = (
        f"{_GUIDANCE}\n\nSymbol evidence (JSON):\n"
        f"{json.dumps(evidence, indent=2)}"
    )
    response = invoke_with_retry(lambda: llm_client.invoke(prompt))
    content = getattr(response, "content", response)
    text = str(content).strip()
    if not text:
        raise ValueError("LLM returned an empty symbol explanation.")
    return text


def _build_evidence(
    match: SymbolMatch,
    *,
    repo_path: Path,
    analysis: RepositoryAnalysisResult,
    code_service: CodeIntelligenceService,
    file_paths: Sequence[str],
    settings: RepositorySettings,
    callers: Sequence[str],
    callees: Sequence[str],
) -> dict[str, object]:
    """Assemble verified facts about the symbol for the prompt."""
    references = code_service.find_references(
        repo_path,
        match.name,
        file_paths=list(file_paths),
        class_name=match.class_name,
    )
    snippet = _read_snippet(repo_path, match, settings)
    return {
        "symbol": {
            "name": match.name,
            "type": match.symbol_type,
            "class_name": match.class_name,
            "signature": match.signature,
            "file_path": match.file_path,
            "start_line": match.start_line,
            "end_line": match.end_line,
        },
        "source_snippet": snippet,
        "static_references": [
            {
                "file_path": r.file_path,
                "line_number": r.line_number,
                "kind": r.reference_kind,
                "context": r.context,
            }
            for r in references[:_MAX_REFERENCES]
        ],
        "reference_count": len(references),
        "call_graph_callers": list(callers[:_MAX_REFERENCES]),
        "call_graph_callees": list(callees[:_MAX_REFERENCES]),
        "file_imports": _file_imports(analysis, match.file_path),
    }


def _read_snippet(
    repo_path: Path, match: SymbolMatch, settings: RepositorySettings
) -> str:
    """Return numbered source lines around the symbol definition."""
    reader = SafeFileReader(settings)
    try:
        data = reader.read_file(repo_path, match.file_path)
    except Exception:
        return ""
    lines = data.content.splitlines()
    start = max(0, match.start_line - 1 - _SNIPPET_CONTEXT_LINES)
    end = min(len(lines), match.end_line + _SNIPPET_CONTEXT_LINES)
    return "\n".join(
        f"{idx}: {lines[idx - 1]}" for idx in range(start + 1, end + 1)
    )


def _file_imports(
    analysis: RepositoryAnalysisResult, file_path: str
) -> list[str]:
    """Return the import statements of the file containing the symbol."""
    for parsed in analysis.files:
        if parsed.file_path == file_path:
            return [imp.display_statement for imp in parsed.imports]
    return []
