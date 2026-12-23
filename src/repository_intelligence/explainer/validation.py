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
    EntryPoint,
    EntryPointReport,
    detect_entry_points,
)
from repository_intelligence.analysis.walkthrough import (
    resolve_entry_point_nodes,
)
from repository_intelligence.core.models import (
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

_MAX_ENTRY_SEEDS = 12
_MAX_REACHABLE_NODES = 1200
_MAX_REACHABLE_DEPTH = 8

_UNVERIFIED_MARK = "*(unverified)*"


def validate_guide_technologies(
    markdown: str,
    *,
    repo_result: RepositoryIngestionResult,
    analysis: RepositoryAnalysisResult,
    call_graph: nx.DiGraph | None,
    entry_report: EntryPointReport | None = None,
    dependency_files: Iterable[tuple[str, str]] = (),
) -> tuple[str, tuple[str, ...]]:
    """Mark technology claims that lack reachable-code evidence.

    Returns ``(validated_markdown, unverified_terms)``. Claims already
    marked ``*(unverified)*`` are not marked again.
    """
    report = entry_report or detect_entry_points(repo_result)
    reachable = _reachable_import_roots(analysis, call_graph, report)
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

    validated = markdown
    for term in unverified:
        validated = _mark_first_mention(validated, term)
    return validated, tuple(unverified)


def _term_matches(markdown: str, term: str) -> list[re.Match[str]]:
    """Find term mentions; ambiguous terms need capital/backtick form."""
    pattern = re.compile(rf"(?<![\w-]){re.escape(term)}(?![\w-])", re.IGNORECASE)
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


def _reachable_import_roots(
    analysis: RepositoryAnalysisResult,
    call_graph: nx.DiGraph | None,
    entry_report: EntryPointReport,
) -> set[str] | None:
    """Import roots (dotted module first segments) used by reachable code.

    Returns ``None`` when reachability cannot be determined (no call
    graph) — callers then fall back to weaker evidence.
    """
    if call_graph is None or call_graph.number_of_nodes() == 0:
        return None

    seeds: list[str] = []
    for entry in _seed_entries(entry_report):
        for node_id in resolve_entry_point_nodes(entry, call_graph):
            clean = node_id.removesuffix(" (cycle)")
            if clean in call_graph:
                seeds.append(clean)
    if not seeds:
        return None

    visited: set[str] = set()
    queue: list[tuple[str, int]] = [(s, 0) for s in seeds]
    while queue and len(visited) < _MAX_REACHABLE_NODES:
        node_id, depth = queue.pop(0)
        if node_id in visited or depth > _MAX_REACHABLE_DEPTH:
            continue
        visited.add(node_id)
        for nxt in call_graph.successors(node_id):
            clean = nxt.removesuffix(" (cycle)")
            if clean in call_graph and clean not in visited:
                queue.append((clean, depth + 1))

    reachable_files = {
        str(call_graph.nodes[nid].get("file_path", ""))
        for nid in visited
        if str(call_graph.nodes[nid].get("file_path", ""))
    }
    if not reachable_files:
        return None

    roots: set[str] = set()
    for parsed in analysis.files:
        if parsed.file_path not in reachable_files:
            continue
        for imp in parsed.imports:
            if imp.module:
                roots.add(imp.module.split(".", 1)[0])
    return roots


def _all_import_roots(analysis: RepositoryAnalysisResult) -> set[str]:
    """Every import root in the repo, reachable or not."""
    roots: set[str] = set()
    for parsed in analysis.files:
        for imp in parsed.imports:
            if imp.module:
                roots.add(imp.module.split(".", 1)[0])
    return roots


def _seed_entries(report: EntryPointReport) -> list[EntryPoint]:
    """Entry points most likely to anchor real application workflows."""
    priority = {
        "route_handler": 0,
        "streamlit_app": 1,
        "framework_app": 1,
        "wsgi_app": 2,
        "asgi_app": 2,
        "langgraph_workflow": 3,
        "cli_command": 4,
        "script_main": 5,
        "django_management": 6,
    }
    entries = [
        e
        for e in report.entries
        if e.kind != "script_candidate"
    ]
    entries.sort(key=lambda e: (priority.get(e.kind, 9), e.file_path))
    return entries[:_MAX_ENTRY_SEEDS]
