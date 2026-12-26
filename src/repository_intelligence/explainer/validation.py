"""Deterministic validation of Project Guide claims against evidence.

The guide prompt forbids invented technologies, but prompts are not
guarantees. This module performs cheap, deterministic checks on the
generated Markdown:

- Technology claims: a well-known technology name mentioned in the guide
  must be backed by evidence — an import reachable from a detected entry
  point through the call graph, a classified integration call, or a
  manifest that actually ships with the repo (Dockerfile etc.). Claims
  that fail are marked ``*(unverified)*`` rather than silently kept or
  silently dropped.

Reachability matters: a LangGraph graph that exists in the repo but is
never invoked from any entry point is NOT "used" by the application.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import networkx as nx

from repository_intelligence.analysis.entry_points import (
    EntryPointReport,
    detect_entry_points,
)
from repository_intelligence.explainer.reachability import (
    _all_import_roots,
    _reachable_import_roots,
)
from repository_intelligence.core.models import (
    FunctionCallSite,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)

# Maps a technology name (as it may appear in prose) to import-module
# roots that evidence real usage. Stdlib roots (sqlite3) are allowed —
# they still must appear in reachable code.
_TECH_IMPORT_ROOTS: dict[str, frozenset[str]] = {
    "fastapi": frozenset({"fastapi"}),
    "flask": frozenset({"flask"}),
    "django": frozenset({"django"}),
    "streamlit": frozenset({"streamlit"}),
    "gradio": frozenset({"gradio"}),
    "langgraph": frozenset({"langgraph"}),
    "langchain": frozenset(
        {"langchain", "langchain_core", "langchain_openai",
         "langchain_anthropic", "langchain_groq", "langchain_community"}
    ),
    "openai": frozenset({"openai"}),
    "anthropic": frozenset({"anthropic"}),
    "groq": frozenset({"groq"}),
    "cohere": frozenset({"cohere"}),
    "mistral": frozenset({"mistralai"}),
    "together ai": frozenset({"together"}),
    "replicate": frozenset({"replicate"}),
    "ollama": frozenset({"ollama"}),
    "hugging face": frozenset({"huggingface_hub", "transformers"}),
    "transformers": frozenset({"transformers"}),
    "sentence-transformers": frozenset({"sentence_transformers"}),
    "sentence transformers": frozenset({"sentence_transformers"}),
    "spacy": frozenset({"spacy"}),
    "sqlite": frozenset({"sqlite3", "sqlite"}),
    "postgresql": frozenset({"psycopg2", "psycopg", "asyncpg"}),
    "postgres": frozenset({"psycopg2", "psycopg", "asyncpg"}),
    "mysql": frozenset({"pymysql", "aiomysql"}),
    "mongodb": frozenset({"pymongo", "motor", "mongo"}),
    "mongo": frozenset({"pymongo", "motor", "mongo"}),
    "redis": frozenset({"redis", "aioredis"}),
    "elasticsearch": frozenset({"elasticsearch", "opensearchpy"}),
    "chromadb": frozenset({"chromadb"}),
    "chroma": frozenset({"chromadb"}),
    "pinecone": frozenset({"pinecone"}),
    "qdrant": frozenset({"qdrant_client"}),
    "weaviate": frozenset({"weaviate"}),
    "faiss": frozenset({"faiss", "faiss_cpu"}),
    "numpy": frozenset({"numpy"}),
    "pandas": frozenset({"pandas"}),
    "scikit-learn": frozenset({"sklearn"}),
    "sklearn": frozenset({"sklearn"}),
    "pytorch": frozenset({"torch"}),
    "tensorflow": frozenset({"tensorflow"}),
    "mlflow": frozenset({"mlflow"}),
    "wandb": frozenset({"wandb"}),
    "celery": frozenset({"celery"}),
    "httpx": frozenset({"httpx"}),
    "requests": frozenset({"requests"}),
    "aiohttp": frozenset({"aiohttp"}),
    "urllib3": frozenset({"urllib3"}),
    "sqlalchemy": frozenset({"sqlalchemy"}),
    "alembic": frozenset({"alembic"}),
    "pydantic": frozenset({"pydantic"}),
    "uvicorn": frozenset({"uvicorn"}),
    "gunicorn": frozenset({"gunicorn"}),
    "pytest": frozenset({"pytest"}),
    "grpc": frozenset({"grpc"}),
    "docker": frozenset({"docker"}),
    "kubernetes": frozenset({"kubernetes"}),
    "boto3": frozenset({"boto3", "botocore"}),
    "stripe": frozenset({"stripe"}),
    "twilio": frozenset({"twilio"}),
    "sendgrid": frozenset({"sendgrid"}),
    "slack": frozenset({"slack_sdk", "slack"}),
    "discord": frozenset({"discord"}),
    "supabase": frozenset({"supabase"}),
    "firebase": frozenset({"firebase", "firebase_admin"}),
    "neo4j": frozenset({"neo4j"}),
    "duckdb": frozenset({"duckdb"}),
    "pypdf": frozenset({"pypdf", "pypdf2", "PyPDF2"}),
    "pdfplumber": frozenset({"pdfplumber"}),
    "docling": frozenset({"docling"}),
    "pymupdf": frozenset({"fitz"}),
    "unstructured": frozenset({"unstructured"}),
    "docx2txt": frozenset({"docx2txt"}),
    "bm25": frozenset({"rank_bm25"}),
    "pytesseract": frozenset({"pytesseract"}),
    "easyocr": frozenset({"easyocr"}),
    "influxdb": frozenset({"influxdb"}),
}

# Terms whose evidence is a shipped manifest rather than a Python import.
_MANIFEST_TERMS = {
    "docker": ("dockerfile", "docker-compose"),
    "node": ("package.json",),
    "npm": ("package.json",),
    "react": ("package.json",),
    "vue": ("package.json",),
    "angular": ("package.json",),
}

# Technology names that are also ordinary English words. For these, only
# capitalized or code-formatted mentions count — "user requests" must not
# be read as a claim about the Requests library.
_AMBIGUOUS_TERMS = frozenset(
    {
        "requests",
        "transformers",
        "pandas",
        "numpy",
        "mongo",
        "chroma",
        "slack",
        "stripe",
        "discord",
        "docker",
        "celery",
        "replicate",
        "spacy",
        "node",
        "npm",
        "react",
        "vue",
        "angular",
        "mistral",
        "together ai",
    }
)


_UNVERIFIED_MARK = "*(unverified)*"

_DISABLED_SIGNAL_RE = re.compile(
    r"NotImplementedError|not implemented|placeholder|disabled due to|"
    r"is disabled|#\s*disabled|\bdisabled\b",
    re.IGNORECASE,
)
_QUALIFIED_PROSE_RE = re.compile(
    r"unverified|disabled|placeholder|not implemented|not yet|stub|"
    r"unavailable|fallback|never called|unused|unreachable|not reachable|"
    r"not functional|not active|does not run|not wired|not currently|"
    r"do not contribute|does not contribute",
    re.IGNORECASE,
)
_HYPHEN_CHARS = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_BOUNDARY = rf"[\w{_HYPHEN_CHARS}-]"
_LIMITATIONS_HEADING_RE = re.compile(
    r"^##\s+.*(?:limitation|unfinished|caveat|gap|known issue)",
    re.IGNORECASE | re.MULTILINE,
)
_COMPONENT_CHECK_TERMS: tuple[str, ...] = (
    "crossencoder",
    "cross-encoder",
    "cross encoder",
    "reranker",
    "ocr",
    "pdf parser",
    "pdf extraction",
    *tuple(_TECH_IMPORT_ROOTS.keys()),
)


def validate_guide_technologies(
    markdown: str,
    *,
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
    call_graph: nx.DiGraph | None,
    entry_report: EntryPointReport | None = None,
    dependency_files: Iterable[tuple[str, str]] = (),
    file_graph: nx.DiGraph | None = None,
    call_sites: Iterable[FunctionCallSite] = (),
) -> tuple[str, tuple[str, ...]]:
    """Mark technology claims that lack reachable-code evidence.

    Returns ``(validated_markdown, unverified_terms)``. Claims already
    marked ``*(unverified)*`` are not marked again.
    """
    report = entry_report or detect_entry_points(repo_result)
    reachable = _reachable_import_roots(
        analysis, call_graph, report, file_graph=file_graph, call_sites=call_sites
    )
    known_roots = reachable if reachable is not None else _all_import_roots(
        analysis
    )
    manifest_paths = {path.lower() for path, _ in dependency_files}
    manifest_text = "\n".join(
        content.lower() for _, content in dependency_files
    )

    unverified: list[str] = []
    for term, roots in _TECH_IMPORT_ROOTS.items():
        if not _mentions_term(markdown, term):
            continue
        evidenced = bool(roots & known_roots)
        if not evidenced and term in _MANIFEST_TERMS:
            evidenced = any(
                hint in manifest_paths or hint in manifest_text
                for hint in _MANIFEST_TERMS[term]
            )
        if not evidenced:
            unverified.append(term)

    if not unverified:
        return markdown, ()

    split_match = _LIMITATIONS_HEADING_RE.search(markdown)
    if split_match is not None:
        body = markdown[: split_match.start()]
        tail = markdown[split_match.start() :]
    else:
        body, tail = markdown, ""

    still_flagged: list[str] = []
    for term in unverified:
        updated = _mark_first_mention(body, term)
        if updated != body:
            body = updated
            still_flagged.append(term)
    return body + tail, tuple(still_flagged)


def validate_guide_disabled_claims(
    markdown: str,
    *,
    placeholder_signals: Iterable[str] = (),
    disabled_terms: Iterable[str] = (),
) -> tuple[str, tuple[str, ...]]:
    """Flag disabled/placeholder components presented as active outside Limitations.

    Scans ``placeholder_signals`` for strong disabled/placeholder markers
    referencing known components (e.g. CrossEncoder, reranker, OCR, PDF
    parser). Any mention of that component in sections before/other than
    ``## Limitations...`` that lacks an honesty qualifier in the same
    sentence is marked ``*(unverified)*``.

    ``disabled_terms`` carries feature-level terms derived from the
    enclosing functions of strong placeholder signals (e.g. the function
    ``run_evaluation`` containing a dummy-response stub yields the term
    ``evaluation``). These are matched by stem so inflections
    ("evaluating", "parser", "parsing") are covered without matching
    unrelated words.
    """
    flagged_terms: list[str] = []
    seen_terms: set[str] = set()
    for signal in placeholder_signals:
        if not _DISABLED_SIGNAL_RE.search(signal):
            continue
        # Only scan the subject before "due to ..." / "because of ..." so the
        # *reason* something is disabled (e.g. "numpy error") isn't flagged as
        # disabled itself.
        low = re.split(r"\b(?:due to|because of|because)\b", signal.lower(), maxsplit=1)[0]
        for term in _COMPONENT_CHECK_TERMS:
            if term in seen_terms:
                continue
            if re.search(rf"(?<!{_BOUNDARY}){re.escape(term)}(?!{_BOUNDARY})", low):
                seen_terms.add(term)
                flagged_terms.append(term)

    stem_terms: dict[str, str] = {}
    for term in disabled_terms:
        stem = _stem_feature_term(str(term))
        if stem:
            stem_terms.setdefault(stem, str(term))
    if not flagged_terms and not stem_terms:
        return markdown, ()

    split_match = _LIMITATIONS_HEADING_RE.search(markdown)
    if split_match is not None:
        body = markdown[: split_match.start()]
        tail = markdown[split_match.start() :]
    else:
        body, tail = markdown, ""

    # Collect mark positions first, then apply right-to-left. Checking
    # qualifiers against the pre-mark body prevents one inserted
    # ``*(unverified)*`` from qualifying (and thus sparing) a second
    # stubbed feature mentioned in the same sentence.
    scan_body = body
    pending_marks: list[tuple[int, str]] = []
    marked_positions: set[int] = set()
    unqualified: list[str] = []

    def _queue_mark(pos: int, term: str) -> None:
        if pos in marked_positions:
            return
        marked_positions.add(pos)
        pending_marks.append((pos, term))
        unqualified.append(term)

    for term in flagged_terms:
        pattern = re.compile(
            rf"(?<![\w-]){re.escape(term)}(?![\w-])", re.IGNORECASE
        )
        for match in pattern.finditer(scan_body):
            if _already_marked(scan_body, match.end()):
                continue
            if term in _AMBIGUOUS_TERMS and not _is_tech_form(scan_body, match):
                continue
            if _mention_is_qualified(scan_body, match.start(), match.end()):
                continue
            _queue_mark(match.end(), term)
            break

    for stem, term in sorted(stem_terms.items()):
        for match in _GUIDE_WORD_RE.finditer(scan_body):
            word_stem = _stem_feature_term(match.group(0))
            if not _stems_match(word_stem, stem):
                continue
            if _already_marked(scan_body, match.end()):
                continue
            if _mention_is_qualified(scan_body, match.start(), match.end()):
                continue
            _queue_mark(match.end(), term)
            break

    for pos, _term in sorted(pending_marks, key=lambda item: -item[0]):
        body = body[:pos] + f" {_UNVERIFIED_MARK}" + body[pos:]

    return body + tail, tuple(unqualified)


def _term_matches(markdown: str, term: str) -> list[re.Match[str]]:
    """Find term mentions; ambiguous terms need capital/backtick form."""
    pattern = re.compile(
        rf"(?<!{_BOUNDARY}){re.escape(term)}(?!{_BOUNDARY})", re.IGNORECASE
    )
    matches = []
    for match in pattern.finditer(markdown):
        if _already_marked(markdown, match.end()):
            continue
        if term in _AMBIGUOUS_TERMS and not _is_tech_form(markdown, match):
            continue
        matches.append(match)
    return matches


def _is_tech_form(markdown: str, match: re.Match[str]) -> bool:
    """True when the mention is capitalized or inside backticks."""
    surface = match.group(0)
    if surface[:1].isupper():
        return True
    return markdown[max(0, match.start() - 1) : match.start()] == "`" and (
        markdown[match.end() : match.end() + 1] == "`"
    )


def _already_marked(markdown: str, end: int) -> bool:
    tail = markdown[end : end + len(_UNVERIFIED_MARK) + 2]
    return tail.lstrip().startswith(_UNVERIFIED_MARK)


def _mentions_term(markdown: str, term: str) -> bool:
    """Case-insensitive whole-term search honoring ambiguity rules."""
    return bool(_term_matches(markdown, term))


def _mark_first_mention(markdown: str, term: str) -> str:
    """Append the unverified marker after the first unmarked mention."""
    matches = _term_matches(markdown, term)
    if not matches:
        return markdown
    insert_at = matches[0].end()
    return markdown[:insert_at] + f" {_UNVERIFIED_MARK}" + markdown[insert_at:]




def _mention_is_qualified(body: str, start: int, end: int) -> bool:
    """True when the sentence containing ``body[start:end]`` already carries
    an honesty qualifier (disabled, placeholder, unverified, ...)."""
    sent_start = max(
        body.rfind(".", 0, start),
        body.rfind("\n", 0, start),
    )
    sent_end_dot = body.find(".", end)
    sent_end_nl = body.find("\n", end)
    candidates = [i for i in (sent_end_dot, sent_end_nl) if i != -1]
    sent_end = min(candidates) if candidates else len(body)
    sentence = body[sent_start + 1 : sent_end]
    return bool(_QUALIFIED_PROSE_RE.search(sentence))


# --- Feature-term stemming -------------------------------------------------
#
# Placeholder signals are anchored to enclosing function names
# (``run_evaluation``, ``_parse_pdf``, ``rerank``). Guide prose uses
# inflections of those names, so terms are reduced to a crude stem and
# matched by stem equality or prefix.

_GUIDE_WORD_RE = re.compile(r"[A-Za-z]+")
_STEM_SUFFIXES = (
    "ization",
    "isation",
    "ation",
    "ition",
    "tion",
    "sion",
    "ment",
    "ness",
    "ity",
    "ing",
    "ers",
    "er",
    "ies",
    "es",
    "ed",
    "e",
    "s",
)


def _stem_feature_term(word: str) -> str:
    """Crude iterative suffix-strip stem for feature-term matching.

    Strips suffixes until stable so plural/inflected forms converge
    (``evaluations`` → ``evaluation`` → ``evalu``), maps ``ies`` → ``y``
    (``queries`` → ``query``), and collapses a doubled final consonant
    left by ``-ing``/``-ed`` stripping (``stepping`` → ``stepp`` → ``step``).
    """
    w = word.lower()
    if w.endswith("ies") and len(w) - 3 >= 3:
        w = w[:-3] + "y"
    else:
        prev: str | None = None
        while prev != w:
            prev = w
            for suffix in _STEM_SUFFIXES:
                if w.endswith(suffix) and len(w) - len(suffix) >= 4:
                    w = w[: -len(suffix)]
                    break
            else:
                break
    if len(w) >= 4 and w[-1] == w[-2] and w[-1] not in "aeiou":
        w = w[:-1]
    return w


def _stems_match(word_stem: str, term_stem: str) -> bool:
    """Stem equality, or a bounded prefix relation between stems.

    A prefix match requires the shorter stem to be at least 5 chars and
    the longer stem to extend it by at most 3 chars — enough for partial
    inflections (``evaluat`` ~ ``evalu``) while rejecting unrelated
    longer words (``handlebar`` must not match a ``handle`` term).
    """
    if word_stem == term_stem:
        return True
    shorter, longer = sorted((word_stem, term_stem), key=len)
    return (
        len(shorter) >= 5
        and 0 < len(longer) - len(shorter) <= 3
        and longer.startswith(shorter)
    )


# --- Canonical five-section Project Guide contract -------------------------

GUIDE_REQUIRED_SECTIONS: tuple[str, ...] = (
    "What is this project?",
    "Who uses it and what can they do?",
    "How does it work?",
    "Technologies and why they are used",
    "Limitations and unfinished parts",
)

_GUIDE_PLACEHOLDER_BODIES = frozenset(
    {
        "",
        "na",
        "tbd",
        "todo",
        "none",
        "unknown",
        "placeholder",
        "comingsoon",
        "loremipsum",
        "dummy",
        "sample",
        "yes",
        "no",
        "ok",
        "section",
        "content",
        "text",
        "untitled",
        "inserttext",
        "here",
        "details",
        "information",
        "description",
        "summary",
    }
)


def _normalized_section_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _guide_sections(markdown: str) -> dict[str, str]:
    """Map normalized ``##`` heading keys to their section bodies."""
    sections: dict[str, str] = {}
    current_key: str | None = None
    buf: list[str] = []
    for line in markdown.splitlines():
        if line.startswith("## "):
            if current_key is not None:
                sections[current_key] = "\n".join(buf).strip()
            current_key = _normalized_section_key(line[3:].strip())
            buf = []
        elif current_key is not None:
            buf.append(line)
    if current_key is not None:
        sections[current_key] = "\n".join(buf).strip()
    return sections


def is_placeholder_only_guide_body(body: str) -> bool:
    """True when a section body carries no substantive prose."""
    if not re.search(r"[a-zA-Z]", body):
        return True
    return _normalized_section_key(body) in _GUIDE_PLACEHOLDER_BODIES


def guide_structure_problems(markdown: str) -> tuple[str, ...]:
    """Return problems for the canonical five-section Project Guide.

    Every required section must be present with a non-placeholder body.
    Section headings are matched on normalized text so emphasis or
    casing differences do not matter, but the five canonical titles are
    required — legacy numbered/renamed layouts are rejected.
    """
    sections = _guide_sections(markdown)
    problems: list[str] = []
    for required in GUIDE_REQUIRED_SECTIONS:
        key = _normalized_section_key(required)
        body = sections.get(key)
        if body is None:
            problems.append(f"missing section: {required}")
        elif is_placeholder_only_guide_body(body):
            problems.append(f"empty or placeholder section: {required}")
    return tuple(problems)
