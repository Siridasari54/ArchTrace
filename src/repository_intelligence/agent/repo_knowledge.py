"""Cached repository knowledge for fast Ask ArchTrace answers.

Builds a deterministic, LLM-free digest of the connected repository —
snapshot stats, module layout, detected features, entry points, and
documentation listing — once per repository state, then reuses it for
every question. The cache key includes the analysis stats so re-ingested
repositories automatically get fresh knowledge.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from repository_intelligence.agent.tools import RepositoryToolContext, _minimal_ingestion
from repository_intelligence.analysis.entry_points import EntryPointReport, detect_entry_points
from repository_intelligence.analysis.user_features import FeatureEvidence, discover_user_features

logger = logging.getLogger(__name__)

_MAX_MODULES_IN_DIGEST = 24
_MAX_FEATURES_IN_DIGEST = 12
_MAX_DOCS_IN_DIGEST = 12


@dataclass(frozen=True, slots=True)
class RepoKnowledge:
    """Deterministic repository digest reused across questions."""

    snapshot: str
    module_digest: str
    feature_digest: str
    entry_report: EntryPointReport | None
    features: tuple[FeatureEvidence, ...] = field(default_factory=tuple)
    doc_files: tuple[str, ...] = field(default_factory=tuple)
    build_ms: float = 0.0

    def combined_context(self) -> str:
        """Render all digests as prompt-ready context."""
        parts = [self.snapshot]
        if self.module_digest:
            parts.append(self.module_digest)
        if self.feature_digest:
            parts.append(self.feature_digest)
        if self.doc_files:
            docs = ", ".join(self.doc_files)
            parts.append(f"Documentation files in repo: {docs}")
        return "\n\n".join(parts)


# Module-level cache: key -> (stats token, RepoKnowledge). Bounded so a
# long Streamlit session cannot grow it without limit.
_KNOWLEDGE_CACHE: dict[tuple[str, str, tuple[int, ...]], RepoKnowledge] = {}
_MAX_CACHE_ENTRIES = 8


def _cache_key(context: RepositoryToolContext) -> tuple[str, str, tuple[int, ...]]:
    stats = context.analysis.stats
    token = (
        stats.total_files,
        stats.total_functions,
        stats.total_classes,
        stats.total_imports,
        stats.parsed_files,
    )
    return (context.repository_slug, str(context.repo_path.resolve()), token)


def get_repo_knowledge(
    context: RepositoryToolContext,
    *,
    force_refresh: bool = False,
) -> RepoKnowledge:
    """Return cached repository knowledge, building it on first use."""
    key = _cache_key(context)
    if not force_refresh and key in _KNOWLEDGE_CACHE:
        return _KNOWLEDGE_CACHE[key]

    started = time.perf_counter()
    knowledge = _build_knowledge(context)
    build_ms = (time.perf_counter() - started) * 1000
    knowledge = RepoKnowledge(
        snapshot=knowledge.snapshot,
        module_digest=knowledge.module_digest,
        feature_digest=knowledge.feature_digest,
        entry_report=knowledge.entry_report,
        features=knowledge.features,
        doc_files=knowledge.doc_files,
        build_ms=build_ms,
    )
    if len(_KNOWLEDGE_CACHE) >= _MAX_CACHE_ENTRIES:
        _KNOWLEDGE_CACHE.pop(next(iter(_KNOWLEDGE_CACHE)))
    _KNOWLEDGE_CACHE[key] = knowledge
    return knowledge


def clear_repo_knowledge_cache() -> None:
    """Drop all cached knowledge (used by tests and cache-invalidation UI)."""
    _KNOWLEDGE_CACHE.clear()


def _build_knowledge(context: RepositoryToolContext) -> RepoKnowledge:
    """Assemble the deterministic repository digest."""
    from repository_intelligence.agent.repo_agent import _build_repo_snapshot

    snapshot = _build_repo_snapshot(context)

    entry_report: EntryPointReport | None = None
    try:
        entry_report = detect_entry_points(
            _minimal_ingestion(context), settings=context.code_service.settings
        )
    except Exception:  # noqa: BLE001 - digests are best-effort
        logger.debug("entry-point detection failed for knowledge digest", exc_info=True)

    module_digest = _build_module_digest(context)
    features, feature_digest = _build_feature_digest(context, entry_report)
    doc_files = _list_doc_files(context.repo_path)

    return RepoKnowledge(
        snapshot=snapshot,
        module_digest=module_digest,
        feature_digest=feature_digest,
        entry_report=entry_report,
        features=features,
        doc_files=doc_files,
    )


def _build_module_digest(context: RepositoryToolContext) -> str:
    """Per-module responsibility hints derived from analysis results."""
    # Group parsed files by package (first path segment for nested pkgs).
    module_files: dict[str, list[str]] = {}
    module_stats: dict[str, Counter[str]] = {}
    for parsed in context.analysis.files:
        parts = PurePosixPath(parsed.file_path).parts
        if len(parts) < 2 or parts[0] in {"tests", "test", "docs", "scripts"}:
            continue
        module = parts[0] if len(parts) == 2 else "/".join(parts[:2])
        module_files.setdefault(module, []).append(parsed.file_path)
        bucket = module_stats.setdefault(module, Counter())
        bucket["files"] += 1
        bucket["functions"] += len(getattr(parsed, "functions", ()) or ())
        bucket["classes"] += len(getattr(parsed, "classes", ()) or ())

    if not module_stats:
        return ""

    lines = ["Repository modules (file counts / functions / classes):"]
    for module, counts in sorted(
        module_stats.items(), key=lambda kv: -kv[1]["files"]
    )[:_MAX_MODULES_IN_DIGEST]:
        files = module_files.get(module, [])
        sample = ", ".join(sorted(files)[:3])
        more = f" (+{len(files) - 3} more)" if len(files) > 3 else ""
        lines.append(
            f"- {module}: {counts['files']} file(s), "
            f"{counts['functions']} function(s), {counts['classes']} class(es) "
            f"— e.g. {sample}{more}"
        )
    return "\n".join(lines)


def _build_feature_digest(
    context: RepositoryToolContext,
    entry_report: EntryPointReport | None,
) -> tuple[tuple[FeatureEvidence, ...], str]:
    """Discover user-facing features and render a compact digest."""
    if entry_report is None or not entry_report.entries:
        return (), ""
    try:
        features = discover_user_features(
            _minimal_ingestion(context),
            context.analysis,
            call_graph=context.call_graph,
            call_sites=tuple(context.call_sites or ()),
            entry_report=entry_report,
        )
    except Exception:  # noqa: BLE001 - feature digest is best-effort
        logger.debug("feature discovery failed for knowledge digest", exc_info=True)
        return (), ""
    if not features:
        return (), ""

    lines = ["Detected application features:"]
    for feature in features[:_MAX_FEATURES_IN_DIGEST]:
        entry_desc = ", ".join(feature.entry_points[:3]) or "unknown entry"
        steps = " -> ".join(feature.steps[:6]) if feature.steps else "untraced"
        lines.append(
            f"- {feature.title_hint} [{feature.confidence}]: entry {entry_desc}; "
            f"chain: {steps}"
        )
    return features[:_MAX_FEATURES_IN_DIGEST], "\n".join(lines)


def _list_doc_files(repo_path: Path) -> tuple[str, ...]:
    """List documentation files at the repository root (bounded walk)."""
    docs: list[str] = []
    try:
        for path in sorted(repo_path.rglob("*.md")):
            rel = path.relative_to(repo_path).as_posix()
            if rel.startswith((".", "node_modules/", ".venv/")):
                continue
            docs.append(rel)
            if len(docs) >= _MAX_DOCS_IN_DIGEST:
                break
    except OSError:
        return ()
    return tuple(docs)
