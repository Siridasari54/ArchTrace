"""Fast heuristic question classification for Ask ArchTrace.

Decides whether a question can be answered directly from cached
repository knowledge (one LLM call) or needs the multi-step tool
investigation loop, and which tool subset is relevant. Purely lexical —
no LLM call, microseconds per question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Tool subsets keep prompts small and prevent irrelevant investigations.
_ALL_TOOLS = frozenset(
    {
        "get_repo_overview",
        "list_entry_points",
        "search_code",
        "search_symbol",
        "find_references",
        "get_file_content",
        "get_function_details",
        "get_callers",
        "get_callees",
        "get_dependencies",
        "trace_execution_flow",
        "read_documentation",
    }
)

_SYMBOL_TOOLS = frozenset(
    {
        "search_symbol",
        "find_references",
        "get_function_details",
        "get_file_content",
        "get_callers",
        "get_callees",
        "get_dependencies",
        "search_code",
    }
)

_WORKFLOW_TOOLS = frozenset(
    {
        "list_entry_points",
        "search_code",
        "get_file_content",
        "trace_execution_flow",
        "get_function_details",
        "search_symbol",
        "get_callers",
        "get_callees",
    }
)

_DOC_TOOLS = frozenset({"read_documentation", "get_repo_overview", "search_code"})

_OVERVIEW_RE = re.compile(
    r"\b(architecture|overview|modules?|project|repo(sitory)?|codebase|"
    r"what does (this|the) (project|repo|app|application) do|"
    r"main (features|components|parts)|technology stack|"
    r"how (is|are) (this|the) (project|repo|app) (built|organized|structured)|"
    r"explain (the )?(whole|entire|overall))\b",
    re.IGNORECASE,
)

_WORKFLOW_RE = re.compile(
    r"\b(workflow|langgraph|execution flow|what happens when|"
    r"step[- ]by[- ]step|pipeline|end[- ]to[- ]end|"
    r"how does .* (work|run|execute)|trace|flow of|"
    r"fallback|confidence|router|node)\b",
    re.IGNORECASE,
)

# Case-sensitive: actual symbol-looking tokens (CamelCase, snake_case,
# dotted names, backticks). Kept separate from keyword matching because
# IGNORECASE would make the capital-letter class match every word.
_SYMBOL_NAME_RE = re.compile(
    r"`[^`\s][^`]*`|"
    r"\b[A-Z][a-z0-9]+(?:[A-Z][a-zA-Z0-9]*)+\b|"
    r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b|"
    r"\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\b"
)

_SYMBOL_KEYWORD_RE = re.compile(
    r"\b(function|method|class|symbol|def |calls?|callers?|callees?|"
    r"imports?|depend|references?|implements?|defined in|"
    r"where is|which file)\b",
    re.IGNORECASE,
)

_DOC_RE = re.compile(
    r"\b(readme|documentation|docs?|setup|install|contribute|license|"
    r"getting started|requirements)\b",
    re.IGNORECASE,
)

_FOLLOWUP_RE = re.compile(
    r"\b(that|this|it|its|they|them|those|these|previous|above|"
    r"earlier|the (same|first|second|last|next|other) (stage|step|part|module|file)|"
    r"explain (it|that|this|them) (more|in detail|further)|"
    r"\b(in more detail|in detail|in depth|further|more specifically)\b|"
    r"what about|and (the|its|their)|why is (it|that|this))\b",
    re.IGNORECASE,
)

_SHORT_QUESTION_MAX = 90
_DETAIL_RE = re.compile(
    r"\b(which|where|why|how|specific|change|impact|implement|compare|"
    r"depends?|imported by|callers?|callees?|bug|test|breaks?|broken|"
    r"breaking|modif\w*|affect\w*|refactor\w*|regression|downstream|"
    r"ripples?)\b",
    re.IGNORECASE,
)

# Fine-grained presentation-type detectors (Part 1 #7).
_UNUSED_RE = re.compile(
    r"\b(unused|dead code|unreferenced|orphan(?:ed)?|inactive modules?|"
    r"not used|never called)\b",
    re.IGNORECASE,
)
_IMPACT_TYPE_RE = re.compile(
    r"\b(change impact|impact\w*|breaks?|breaking|broken|affected|"
    r"modif\w*|refactor\w*|regression|downstream|ripples?|"
    r"what (?:would|will|could) happen if|what happens if)\b",
    re.IGNORECASE,
)
_TECH_STACK_RE = re.compile(
    r"\b(tech(?:nology)? stack|libraries|frameworks?|packages?|dependencies|"
    r"what (?:languages?|frameworks?|libraries|stack) (?:is|are|does))\b",
    re.IGNORECASE,
)
_TOOLS_RE = re.compile(
    r"\b(what tools|which tools|tools (?:are )?used|available tools|"
    r"list (?:the )?tools|tool[s]? in this (?:project|repo|codebase|app))\b",
    re.IGNORECASE,
)
_ARCHITECTURE_RE = re.compile(
    r"\b(architecture|architectural|system design|layers?|components?|"
    r"how (?:is|are) (?:this|the) (?:project|repo|app) (?:built|organized|structured))\b",
    re.IGNORECASE,
)


def detect_question_type(question: str, *, fallback_category: str = "general") -> str:
    """Classify a question into a presentation type without extra LLM calls.

    Returns one of: ``overview``, ``tech_stack``, ``tools``, ``symbol``,
    ``architecture``, ``workflow``, ``impact``, ``unused_modules``,
    ``documentation``, or ``general``.
    """
    lowered = question.strip().lower()
    if not lowered:
        return "general"
    if _UNUSED_RE.search(lowered):
        return "unused_modules"
    if _IMPACT_TYPE_RE.search(lowered):
        return "impact"
    if _TOOLS_RE.search(lowered):
        return "tools"
    if _TECH_STACK_RE.search(lowered):
        return "tech_stack"
    if _ARCHITECTURE_RE.search(lowered):
        return "architecture"
    if fallback_category in {"overview", "workflow", "documentation", "symbol"}:
        return fallback_category
    return "general"


@dataclass(frozen=True, slots=True)
class QuestionPlan:
    """Routing decision for one user question."""

    category: str
    direct: bool
    tools: frozenset[str] = field(default_factory=lambda: _ALL_TOOLS)
    symbol_hints: tuple[str, ...] = ()
    is_followup: bool = False
    question_type: str = "general"


def classify_question(
    question: str,
    *,
    chat_history: list[dict[str, str]] | tuple[dict[str, str], ...] | None = None,
) -> QuestionPlan:
    """Classify a question into a retrieval strategy.

    ``direct=True`` means the question is broad enough that cached
    repository knowledge (snapshot, module/feature digests, docs) can
    answer it in a single LLM call. Everything else goes through the
    tool-using investigation loop with a scoped tool subset.
    """
    text = question.strip()
    lowered = text.lower()
    is_followup = bool(chat_history) and bool(_FOLLOWUP_RE.search(lowered))

    symbol_hints = _extract_symbol_hints(text)
    has_symbol = bool(
        _SYMBOL_NAME_RE.search(text) or _SYMBOL_KEYWORD_RE.search(lowered)
    )

    question_type = detect_question_type(text, fallback_category="overview")
    if (
        _OVERVIEW_RE.search(lowered)
        and not has_symbol
        and not _DETAIL_RE.search(lowered)
        and question_type not in {"tools", "tech_stack", "unused_modules"}
    ):
        return QuestionPlan(
            category="overview",
            direct=True,
            tools=_DOC_TOOLS,
            is_followup=is_followup,
            question_type=question_type,
        )
    if _WORKFLOW_RE.search(lowered):
        return QuestionPlan(
            category="workflow",
            direct=False,
            tools=_WORKFLOW_TOOLS,
            symbol_hints=symbol_hints,
            is_followup=is_followup,
            question_type=detect_question_type(text, fallback_category="workflow"),
        )
    if _DOC_RE.search(lowered) and len(lowered) < _SHORT_QUESTION_MAX:
        return QuestionPlan(
            category="documentation",
            direct=False,
            tools=_DOC_TOOLS,
            is_followup=is_followup,
            question_type=detect_question_type(text, fallback_category="documentation"),
        )
    if has_symbol or symbol_hints:
        return QuestionPlan(
            category="symbol",
            direct=False,
            tools=_SYMBOL_TOOLS,
            symbol_hints=symbol_hints,
            is_followup=is_followup,
            question_type=detect_question_type(text, fallback_category="symbol"),
        )
    # Broad but ambiguous questions still benefit from tools; short
    # follow-ups reuse conversation context with the full toolset.
    return QuestionPlan(
        category="general",
        direct=False,
        tools=_ALL_TOOLS,
        symbol_hints=symbol_hints,
        is_followup=is_followup,
        question_type=detect_question_type(text, fallback_category="general"),
    )


def _extract_symbol_hints(text: str) -> tuple[str, ...]:
    """Pull likely symbol names out of the question for retrieval hints."""
    hints: list[str] = []
    for match in re.finditer(r"`([^`\s][^`]*)`", text):
        candidate = match.group(1).strip()
        if candidate and candidate not in hints:
            hints.append(candidate)
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)\b", text):
        candidate = match.group(1)
        if candidate not in hints:
            hints.append(candidate)
    return tuple(hints[:6])
