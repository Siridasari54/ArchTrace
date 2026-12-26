"""Orchestration service for the AI Project Explainer with fingerprint caching."""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import networkx as nx

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import AgentConfigurationError
from repository_intelligence.analysis.entry_points import (
    EntryPointReport,
    detect_entry_points,
)
from repository_intelligence.core.models import (
    CollectedFile,
    FunctionCallSite,
    RepositoryAnalysisResult,
    RepositoryIngestionResult,
)
from repository_intelligence.agent.citations import sanitize_answer_text
from repository_intelligence.analysis.user_features import (
    FeatureEvidence,
)
from repository_intelligence.explainer.evidence import (
    collect_project_evidence,
    scan_placeholder_files,
)
from repository_intelligence.explainer.module_evidence import (
    collect_module_evidence,
)
from repository_intelligence.explainer.explainer import (
    _FEATURE_GUIDANCE,
    ProjectExplainer,
    _PROJECT_GUIDE_GUIDANCE,
)
from repository_intelligence.explainer.models import (
    ProjectEvidence,
    ProjectExplanation,
)
from repository_intelligence.explainer.reachability import (
    compute_reachable_files,
    compute_reachable_functions,
)
from repository_intelligence.explainer.validation import (
    guide_structure_problems,
    validate_guide_disabled_claims,
    validate_guide_technologies,
)
from repository_intelligence.insights.architecture import choose_module_key_fn
from repository_intelligence.ingestion.file_collector import FileCollector
from repository_intelligence.ingestion.file_reader import SafeFileReader
from repository_intelligence.storage.analysis_cache import (
    compute_analysis_fingerprint,
)
from repository_intelligence.storage.explanation_store import (
    SQLiteExplanationStore,
)

logger = logging.getLogger(__name__)

# Bump whenever the guide evidence schema or validation contract changes so
# pre-existing SQLite rows generated under older formats are never served.
PROJECT_GUIDE_CACHE_VERSION = "v3-5section-strict"
FEATURE_CACHE_VERSION = "v1-evidence-selected"


def _guide_cache_fingerprint(repo_fingerprint: str) -> str:
    """Bind cached Project Guides to both repo state and guide contract."""
    prompt_digest = hashlib.sha256(
        _PROJECT_GUIDE_GUIDANCE.encode("utf-8")
    ).hexdigest()[:16]
    combined = f"{PROJECT_GUIDE_CACHE_VERSION}:{prompt_digest}:{repo_fingerprint}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def _feature_cache_fingerprint(repo_fingerprint: str) -> str:
    """Bind cached feature summaries to the structured evidence contract."""
    prompt_digest = hashlib.sha256(
        _FEATURE_GUIDANCE.encode("utf-8")
    ).hexdigest()[:16]
    combined = f"{FEATURE_CACHE_VERSION}:{prompt_digest}:{repo_fingerprint}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def _resolve_cited_path(
    cited: str,
    all_paths: set[str],
    by_name: dict[str, list[str]],
) -> str | None:
    """Resolve a cited path to a real repo-relative path, or None."""
    rel = cited.replace("\\", "/").lstrip("./")
    if rel in all_paths:
        return rel
    name = PurePosixPath(rel).name
    candidates = by_name.get(name, [])
    if len(candidates) == 1:
        return candidates[0]
    suffix = [p for p in all_paths if p.endswith("/" + rel)]
    if len(suffix) == 1:
        return suffix[0]
    return None


class ProjectExplainerService:
    """Coordinate evidence collection, LLM explanation, and result caching."""

    def __init__(
        self,
        settings: RepositorySettings | None = None,
        *,
        file_collector: FileCollector | None = None,
        explainer: ProjectExplainer | None = None,
        explanation_store: SQLiteExplanationStore | None = None,
    ) -> None:
        self._settings = settings or RepositorySettings()
        self._file_collector = file_collector or FileCollector(self._settings)
        self._explainer = explainer or ProjectExplainer(self._settings)
        self._store = explanation_store or SQLiteExplanationStore(
            self._settings.metadata_db_path
        )

    def explain_project(
        self,
        repo_result: RepositoryIngestionResult,
        analysis: RepositoryAnalysisResult,
        *,
        file_graph: nx.DiGraph | None = None,
        force_refresh: bool = False,
    ) -> ProjectExplanation:
        """Return a cached or freshly generated project overview explanation."""
        return self._generate(
            repo_result,
            analysis,
            file_graph=file_graph,
            force_refresh=force_refresh,
            kind="overview",
            generate=self._explainer.explain,
            evidence=collect_project_evidence(
                repo_result,
                analysis,
                settings=self._settings,
                file_graph=file_graph,
            ),
        )

    def explain_onboarding(
        self,
        repo_result: RepositoryIngestionResult,
        analysis: RepositoryAnalysisResult,
        *,
        file_graph: nx.DiGraph | None = None,
        force_refresh: bool = False,
    ) -> ProjectExplanation:
        """Return a cached or freshly generated onboarding guide."""
        return self._generate(
            repo_result,
            analysis,
            file_graph=file_graph,
            force_refresh=force_refresh,
            kind="onboarding",
            generate=getattr(
                self._explainer, "explain_onboarding", self._explainer.explain
            ),
            evidence=collect_project_evidence(
                repo_result,
                analysis,
                settings=self._settings,
                file_graph=file_graph,
            ),
        )

    def explain_guide(
        self,
        repo_result: RepositoryIngestionResult,
        analysis: RepositoryAnalysisResult,
        *,
        file_graph: nx.DiGraph | None = None,
        call_graph: nx.DiGraph | None = None,
        call_sites: list[FunctionCallSite] | tuple[FunctionCallSite, ...] = (),
        entry_report: EntryPointReport | None = None,
        force_refresh: bool = False,
    ) -> ProjectExplanation:
        """Return a cached or freshly generated merged project guide."""
        report = entry_report or detect_entry_points(
            repo_result, settings=self._settings
        )
        return self._generate(
            repo_result,
            analysis,
            file_graph=file_graph,
            force_refresh=force_refresh,
            kind="guide",
            generate=getattr(
                self._explainer, "explain_guide", self._explainer.explain
            ),
            evidence=collect_project_evidence(
                repo_result,
                analysis,
                settings=self._settings,
                file_graph=file_graph,
                call_graph=call_graph,
                call_sites=call_sites,
                entry_report=report,
            ),
            call_graph=call_graph,
            call_sites=call_sites,
            entry_report=report,
        )

    def explain_module_responsibilities(
        self,
        repo_result: RepositoryIngestionResult,
        analysis: RepositoryAnalysisResult,
        *,
        file_graph: nx.DiGraph | None = None,
        call_graph: nx.DiGraph | None = None,
        call_sites: list[FunctionCallSite] | tuple[FunctionCallSite, ...] = (),
        entry_report: EntryPointReport | None = None,
        force_refresh: bool = False,
    ) -> ProjectExplanation:
        """Return cached or freshly generated per-module responsibility text."""
        file_paths = (
            [str(n) for n in file_graph.nodes()]
            if file_graph is not None and file_graph.number_of_nodes()
            else [p.file_path for p in analysis.files]
        )
        key_fn = choose_module_key_fn(file_paths)
        reachable_files = (
            compute_reachable_files(
                call_graph,
                entry_report,
                file_graph=file_graph,
                call_sites=call_sites,
            )
            if call_graph is not None and entry_report is not None
            else None
        )
        reachable_functions = (
            compute_reachable_functions(
                call_graph,
                entry_report,
                file_graph=file_graph,
                call_sites=call_sites,
            )
            if call_graph is not None and entry_report is not None
            else None
        )
        placeholder_files = scan_placeholder_files(
            repo_result,
            analysis,
            settings=self._settings,
            reachable_files=reachable_files,
        )
        modules = collect_module_evidence(
            analysis,
            key_fn=key_fn,
            call_graph=call_graph,
            call_sites=call_sites,
            entry_report=entry_report,
            reachable_files=reachable_files,
            placeholder_files=placeholder_files,
            reachable_functions=reachable_functions,
        )
        return self._generate(
            repo_result,
            analysis,
            file_graph=file_graph,
            force_refresh=force_refresh,
            kind="modules",
            generate=self._explainer.explain_modules,
            evidence=modules,
        )

    def explain_user_features(
        self,
        repo_result: RepositoryIngestionResult,
        analysis: RepositoryAnalysisResult,
        *,
        features: tuple[FeatureEvidence, ...],
        force_refresh: bool = False,
    ) -> ProjectExplanation:
        """Return cached or generated feature summaries for shared evidence."""
        return self._generate(
            repo_result,
            analysis,
            file_graph=None,
            force_refresh=force_refresh,
            kind="features",
            generate=lambda _: self._explainer.explain_user_features(
                features
            ),
            evidence=features,
        )

    def _generate(
        self,
        repo_result: RepositoryIngestionResult,
        analysis: RepositoryAnalysisResult,
        *,
        file_graph: nx.DiGraph | None,
        force_refresh: bool,
        kind: str,
        generate: Callable[[object], str],
        evidence: object,
        call_graph: nx.DiGraph | None = None,
        call_sites: list[FunctionCallSite] | tuple[FunctionCallSite, ...] = (),
        entry_report: EntryPointReport | None = None,
    ) -> ProjectExplanation:
        """Shared cache-check → evidence → LLM → store pipeline."""
        root = Path(repo_result.local_path).resolve()
        collected = self._collect_files(root)
        fingerprint = compute_analysis_fingerprint(root, collected)
        cache_key = (
            _guide_cache_fingerprint(fingerprint)
            if kind == "guide"
            else _feature_cache_fingerprint(fingerprint)
            if kind == "features"
            else fingerprint
        )
        slug = repo_result.repository.slug
        details = _guide_details_markdown(evidence) if kind == "guide" else ""

        if not force_refresh:
            cached = self._store.get(slug, cache_key, kind=kind)
            if cached is not None and (
                kind != "guide" or not guide_structure_problems(cached)
            ):
                gen_id = f"cache-{cache_key[:12]}"
                logger.info(
                    "Reusing cached %s for %s (generation_id=%s)",
                    kind,
                    slug,
                    gen_id,
                )
                return ProjectExplanation(
                    markdown=(
                        cached
                        if kind == "features"
                        else self._verify_citations(cached, root)
                    ),
                    from_cache=True,
                    details_markdown=details,
                    generation_id=gen_id,
                )

        gen_id = uuid.uuid4().hex[:12]
        try:
            markdown = generate(evidence)
        except AgentConfigurationError as exc:
            return ProjectExplanation(
                error=str(exc), details_markdown=details, generation_id=gen_id
            )
        except Exception as exc:
            logger.warning("%s generation failed: %s", kind, exc)
            return ProjectExplanation(
                error=f"Generation failed: {exc}",
                details_markdown=details,
                generation_id=gen_id,
            )

        if kind == "guide":
            problems = guide_structure_problems(markdown)
            if problems:
                logger.warning(
                    "Guide generation %s for %s failed structure validation: %s",
                    gen_id,
                    slug,
                    "; ".join(problems),
                )
                return ProjectExplanation(
                    error="Generated project guide is incomplete: "
                    + "; ".join(problems),
                    details_markdown=details,
                    generation_id=gen_id,
                )

        if kind == "guide" and isinstance(evidence, ProjectEvidence):
            markdown, unverified = validate_guide_technologies(
                markdown,
                repo_result=repo_result,
                analysis=analysis,
                call_graph=call_graph,
                entry_report=entry_report,
                dependency_files=evidence.dependency_files,
                file_graph=file_graph,
                call_sites=call_sites,
            )
            markdown, disabled_flagged = validate_guide_disabled_claims(
                markdown,
                placeholder_signals=evidence.placeholder_signals,
                disabled_terms=evidence.disabled_feature_terms,
            )
            if unverified:
                logger.info(
                    "Guide for %s marked unverified technologies: %s",
                    slug,
                    ", ".join(unverified),
                )
            if disabled_flagged:
                logger.info(
                    "Guide for %s marked disabled/placeholder claims: %s",
                    slug,
                    ", ".join(disabled_flagged),
                )

        if kind != "features":
            markdown = self._verify_citations(markdown, root)
        self._store.save(slug, cache_key, markdown, kind=kind)
        logger.info(
            "Saved fresh %s for %s (generation_id=%s)", kind, slug, gen_id
        )
        return ProjectExplanation(
            markdown=markdown,
            details_markdown=details,
            generation_id=gen_id,
        )

    def _verify_citations(self, markdown: str, root: Path) -> str:
        """Mark ``file:line`` citations that cannot be verified in the repo.

        Resolves citations against every file in the repository (including
        non-Python manifests), so a bare ``graph.py`` still verifies when it
        is the only file with that name. Unverifiable citations are marked
        ``(unverified)`` — never presented as verified sources.
        """
        all_paths, by_name = self._repo_file_index(root)
        reader = SafeFileReader(self._settings)
        counts: dict[str, int | None] = {}

        def line_count(cited: str) -> int | None:
            rel = _resolve_cited_path(cited, all_paths, by_name)
            if rel is None or rel not in counts:
                try:
                    counts[rel or cited] = (
                        reader.read_file(root, rel).line_count
                        if rel is not None
                        else None
                    )
                except Exception:  # noqa: BLE001 - unverifiable citation
                    counts[rel or cited] = None
            return counts[rel or cited]

        cleaned, _, _ = sanitize_answer_text(
            markdown, line_count=line_count, tidy_whitespace=False
        )
        if markdown.endswith("\n") and not cleaned.endswith("\n"):
            cleaned += "\n"
        return cleaned

    def _repo_file_index(self, root: Path) -> tuple[set[str], dict[str, list[str]]]:
        """Index every repository file path for citation resolution."""
        all_paths: set[str] = set()
        by_name: dict[str, list[str]] = {}
        ignored = self._settings.ignored_dirs
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames if d not in ignored and not d.startswith(".")
            ]
            rel_dir = Path(dirpath).relative_to(root)
            for name in filenames:
                rel = (rel_dir / name).as_posix() if str(rel_dir) != "." else name
                all_paths.add(rel)
                by_name.setdefault(name, []).append(rel)
        return all_paths, by_name

    def _collect_files(self, root: Path) -> list[CollectedFile]:
        """Collect repository files for fingerprint computation."""
        return self._file_collector.collect(root)


def _guide_details_markdown(evidence: object) -> str:
    """Build the collapsed 'Technical details' section deterministically.

    Uses only verified evidence (entry points, important files, key
    functions/classes, module connections) — no LLM call, so file:line
    references are exact and cost nothing extra.
    """
    if not isinstance(evidence, ProjectEvidence):
        return ""
    parts: list[str] = ["### Entry points"]
    if evidence.entry_points:
        for entry in evidence.entry_points[:8]:
            parts.append(f"- `{entry}`")
    else:
        parts.append("- Not identified from static analysis.")

    if evidence.important_files:
        parts.append("\n### Important files")
        for item in evidence.important_files:
            parts.append(f"- `{item.file_path}` — {item.reason}")

    if evidence.key_functions:
        parts.append("\n### Key functions")
        for fn in evidence.key_functions[:10]:
            sig = f" `{fn.signature}`" if fn.signature else ""
            parts.append(
                f"- `{fn.file_path}:{fn.line_number}` {fn.name}{sig}"
            )

    if evidence.key_classes:
        parts.append("\n### Key classes")
        for cls in evidence.key_classes[:8]:
            parts.append(
                f"- `{cls.file_path}:{cls.line_number}` {cls.name} "
                f"({cls.method_count} methods)"
            )

    if evidence.module_connections:
        parts.append("\n### Module dependencies")
        for conn in evidence.module_connections[:10]:
            parts.append(f"- {conn}")

    if evidence.top_level_dirs:
        parts.append("\n### Top-level folders")
        for name, count in evidence.top_level_dirs[:10]:
            parts.append(f"- `{name}/` — {count} file(s)")

    return "\n".join(parts)
