"""Groq-backed project explanation generation from collected evidence."""

from __future__ import annotations

import json
import logging
from typing import Any

from repository_intelligence.agent.llm import (
    create_groq_llm,
    invoke_with_retry,
    is_truncated_llm_response,
    llm_finish_reason,
)
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.analysis.user_features import FeatureEvidence
from repository_intelligence.explainer.models import (
    ModuleEvidence,
    ProjectEvidence,
)
from repository_intelligence.explainer.validation import (
    guide_structure_problems,
)

logger = logging.getLogger(__name__)

_SYSTEM_GUIDANCE = """You are RepoMind's Project Explainer. You will receive a JSON
object of verified facts collected from a Python repository (file counts,
imports, folder structure, README excerpts, dependency files, entry-point
candidates, important files, and module dependency counts).

Write a clear Markdown explanation for a developer seeing this repository
for the first time. Use EXACTLY these sections:

## A. Project Overview
What the project is, its main purpose, and the problem it solves.

## B. Main Features
Major functionalities, each with the source files that implement them.

## C. Technology Stack
Languages, frameworks, libraries, databases, and tools — ONLY those
supported by the provided imports and dependency/config file evidence.

## D. Folder Structure
Important folders and their responsibilities. Do not list every file.

## E. Important Files
For each important file: path, responsibility, and why it matters.

## F. Architecture Overview
How major modules relate, based on the dependency evidence.

## G. Problem and Purpose Summary
A concise plain-language summary.

Rules:
- Base every claim on the provided evidence. Never invent features,
  technologies, modules, or file paths.
- If something cannot be determined, write "Not identified from the
  available code."
- Cite file paths with line numbers in `path:line` format whenever the
  evidence provides them (entry points, key functions, important files).
- Separate verified facts from reasonable interpretation."""

_ONBOARDING_GUIDANCE = """You are RepoMind's onboarding guide writer. You will
receive a JSON object of verified facts collected from a Python repository
(file counts, imports, folder structure, README excerpts, dependency files,
detected entry points, key functions, and important files).

Write a concise Markdown onboarding guide for a developer joining this
project for the first time. Use EXACTLY these sections:

## 1. What This Project Does
Purpose and the problem it solves, in plain language.

## 2. Main Features
Major functionalities with the source files that implement them.

## 3. Technology Stack
Only technologies supported by imports and dependency/config evidence.

## 4. Important Folders & Files
What each important folder/file is responsible for.

## 5. Where To Start Reading
The single best file to read first and why, based on detected entry points.

## 6. Recommended Reading Order
An ordered list of files a new developer should read, each with `path:line`
where available and a one-line reason.

## 7. Key Functions to Understand
Important functions/methods, what they do, and why they matter.

Rules:
- Base every claim on the provided evidence. Never invent files, functions,
  features, or technologies.
- If the entry point cannot be determined, say "Not identified from the
  available code" in section 5.
- Cite `file_path:line_number` for every file and function you mention.
- Keep it concise — a guide, not a full documentation page.
- Distinguish confirmed entry points from best-effort guesses when the
  evidence marks them."""


_PROJECT_GUIDE_GUIDANCE = """You are RepoMind's project guide writer. You
will receive a JSON object of verified facts collected by STATIC ANALYSIS
of a Python repository: detected entry points, traced execution flows,
module dependency connections, key functions and classes, third-party
imports split into reachable (`reachable_technology_usage`) vs
unreachable-only (`unreachable_technologies`), classified external and
storage integration call sites, discovered user-facing features with
traced steps, dependency manifests, README excerpts, concise docstrings,
real code excerpts, and detected placeholder/disabled-code signals.

Write a project guide for a smart NON-EXPERT reader — someone with no
technical background who wants to understand what this software is and
why it exists. Imagine explaining it to a curious colleague over coffee.
The whole guide should take about 3-5 minutes to read.

Adapt the explanation to what this repository actually is (web app,
API service, AI application, developer tool, automation script, data
pipeline, library, or framework). Do NOT force a RAG, agent, or web app
template — describe the real workflows that exist.

If the repository is a LIBRARY or FRAMEWORK rather than a runnable
application, its "users" are developers who import it. Explain what the
library provides — its main capabilities and typical usage patterns —
in plain words. Do NOT describe bundled example programs, demos,
documentation snippets, or tests as the product's capabilities; mention
examples only briefly as illustrations.

Use EXACTLY these sections, in this order:

## What is this project?
What the software is, the real-world problem it solves and why it was
needed, who it is for, and the value it gives them. Be concrete and
specific to THIS repository — a description that could fit any project
is a failure. Write connected paragraphs.

## Who uses it and what can they do?
The real user-facing capabilities, based on the `user_features` evidence
and confirmed entry points. For EACH capability explain in plain words:
what the user can do, why it is useful, and how the app handles it —
with one short concrete example (for instance, a user uploads a
document, the software reads it, and moments later answers questions
about what it contains). Do NOT list internal libraries, classes,
developer scripts, data-seeding scripts, mock-data generators, bundled
example programs, demos, or tests as capabilities — only things a real
user of the product can do.

## How does it work?
Explain each important user workflow SEPARATELY, one after another. For
each: the trigger (what starts it), the main processing steps in order,
any decisions or branches, external services it talks to, and the final
output the user sees. Write connected paragraphs a non-expert can
follow. Do NOT present developer scripts, mock-data scripts, maintenance
utilities, evaluation scripts, or tests as user workflows.

## Technologies and why they are used
Group technologies by role — only the groups that apply: interface,
application logic, AI, data processing, storage, integrations. For each
technology say what it does for THIS app and why it is used (only when
the evidence supports the reason; otherwise just say what it does).
Call a technology "used" ONLY if it appears in
`reachable_technology_usage` (or `integration_calls` when reachability
is unavailable). Do NOT present anything from `unreachable_technologies`,
a README mention, a dependency manifest, or disabled/placeholder code
as actively used.

## Limitations and unfinished parts
Be honest and specific about what is partial, disabled, placeholder,
unused, or unverified. Use `placeholder_signals`, `code_excerpts`, and
`unreachable_technologies`: if a component is explicitly disabled,
returns dummy/placeholder content, raises a not-implemented error, or
exists in code that is never called by the app, say so plainly and
explain what that means for the user. If a detected capability could not
be confirmed as reachable, say it "appears to exist but is not
confirmed". If nothing is found, write one sentence saying no
limitations were detected in the analyzed code.

Rules:
- SIMPLE ENGLISH. Explain any technical term (such as API, embedding,
  chunking, orchestration, pipeline, vector store, decorator, or OCR)
  in plain words the first time you use it.
- NO file paths, line numbers, function names, class names, command
  names in backticks, code snippets, metrics, or large tables anywhere
  in the main guide. Describe behavior, not identifiers.
- NEVER invent features, workflows, technologies, integrations, or
  behaviors. Every claim must be supported by the evidence.
- Distinguish confirmed facts from inference: use "the code shows",
  "appears to", or "may" appropriately. Never present uncertain evidence
  as fact.
- Keep paragraphs short and connected. Avoid bullet-point dumps.
- The guide must let a non-technical reader explain back what the
  project does, who it serves, and how it works end-to-end."""

_GUIDE_REPAIR_NOTE = """

Your previous response was incomplete, truncated, or did not contain all
five required sections. Return the COMPLETE guide again with EXACTLY the
five required sections, each with a substantive non-empty body. Do not use
placeholders, section stubs, or partial output."""


_MODULE_GUIDANCE = """You are RepoMind's module analyst. You will receive a
JSON array of repository modules, each with verified facts collected by
STATIC ANALYSIS: file lists, key functions with signatures and locations,
class names, third-party imports, detected entry points inside the module
(with their kinds and an inferred structural role), external/storage call
sites, a reachability ``status``, and caution ``flags``.

``status`` meanings:
- ``active`` — at least one file is reachable from a real application
  entry point through the static call graph.
- ``unreachable`` — reachability was computed and NO file in the module
  is reachable from an active application entry point.
- ``unverified`` — reachability could not be determined.

``flags`` meanings:
- ``dev_tooling`` — development scripts, benchmarks, or maintenance code.
- ``test_only`` — every file is a test file.
- ``placeholder_or_disabled`` — files contain strong stub signals
  (NotImplementedError, placeholder, disabled).
- ``partially_unreachable`` — the module is active, but some of its
  files are NOT reachable from an active application entry point; those
  files are listed in ``unreachable_files`` and must not be described as
  part of the active flow.

``unreachable_files`` lists member files not confirmed reachable, and
``placeholder_paths`` lists member files containing stub signals.

For EACH module write a Markdown section using EXACTLY this heading format:

## <module name>

Followed by connected paragraphs covering, in this order:

- **Purpose:** what this module is responsible for in the application.
- **Why it exists:** why the application needs it.
- **Internal working:** what happens inside it, based on its functions
  and classes.
- **Important files:** which files matter and what they contain.
- **Important functions:** key functions/classes and what they do.
- **Inputs / Outputs:** what information flows in and what it produces.
- **Interactions:** which other components or external services it
  communicates with and why.
- **Role in the application:** how it contributes to the overall
  execution flow.

Rules:
- Use the EXACT module name from the evidence as the heading text.
- Clearly label module status: "Implemented and application-reachable",
  "Implemented but unreachable", "Disabled or placeholder", or
  "Unverified". Use reachability evidence rather than intended architecture.
- Do not present unreachable LangGraph nodes, disabled reranking, placeholder
  PDF parsing, or unreachable vector stores as active functionality.
- Do not claim that every user request passes through RAGPipeline.query.
  Routes can bypass retrieval; describe RAG only on routes/function paths
  confirmed by the evidence.
- DESCRIPTION STRATEGY: lead with what the evidence CONFIRMS, then note
  what exists but is not confirmed. Write concise, readable paragraphs —
  a few sentences per aspect, not an essay. Example of the required
  style: "The retrieval package contains several vector-store
  implementations. The traced application flow confirms usage of
  VectorStoreManager; the other store implementations are not confirmed
  as part of the active flow."
- NEVER describe a module's entire intended architecture as its current
  working behavior. A function or file is "active" ONLY when the
  evidence marks it reachable — ``status`` is ``active``, its file is
  not in ``unreachable_files``/``placeholder_paths``, and (for functions)
  ``reachable`` is ``true``. ``reachable: false`` or ``null`` means NOT
  confirmed — describe it as "appears designed to" or "not confirmed as
  part of the active application flow".
- Do not invent connections between modules just because they import one
  another. Only claim an interaction when call-site or entry-point
  evidence supports it; otherwise say the relationship is unverified.
- If evidence is insufficient to say what a module does at runtime, say
  so explicitly ("Not identifiable from static analysis") rather than
  guessing.
- For ``unreachable`` modules write "The code contains..." or "This
  component appears designed to..." and state that it is NOT confirmed
  as part of the active application flow. For ``placeholder_or_disabled``
  flags describe the intended capability as unimplemented or placeholder.
  For ``dev_tooling``/``test_only`` flags describe the module as
  development or test support, never as a user feature. For ``unverified``
  status say reachability is unconfirmed. When a module is ``active`` but
  has ``partially_unreachable`` files, describe only the reachable files
  as active and explicitly name which files are not confirmed.
- Cite `file_path:line_number` for functions, classes, entry points, and
  call sites you mention.
- Keep each module section focused and concise."""


_FEATURE_GUIDANCE = """Select only source-backed descriptions for the supplied
features. Return ONLY a JSON array of objects with exactly these keys:
{"feature_id": "<the supplied stable ID>", "summary": null or "<exact source docstring>"}.

The summary must be copied exactly from that feature's `description_evidence`.
If none is suitable, use null. Never paraphrase, add behavior, infer output,
change feature IDs, or create workflow steps. Workflow steps, conditional
paths, integrations, outputs, reachability status, and source locations are
rendered directly from the supplied static evidence by the application.
Include at most one object per supplied feature. No Markdown or code fences."""


class ProjectExplainer:
    """Generate a grounded Markdown project explanation via Groq."""

    def __init__(
        self,
        settings: RepositorySettings | None = None,
        *,
        llm: Any | None = None,
    ) -> None:
        self._settings = settings or RepositorySettings()
        self._llm = llm

    def explain(self, evidence: ProjectEvidence) -> str:
        """Return a Markdown project explanation grounded in the evidence."""
        llm = self._llm if self._llm is not None else create_groq_llm(self._settings)
        prompt = (
            f"{_SYSTEM_GUIDANCE}\n\n"
            f"Repository evidence (JSON):\n{json.dumps(_evidence_payload(evidence), indent=2)}"
        )
        response = llm.invoke(prompt)
        content = getattr(response, "content", response)
        text = str(content).strip()
        if not text:
            raise ValueError("LLM returned an empty project explanation.")
        return text

    def explain_onboarding(self, evidence: ProjectEvidence) -> str:
        """Return a Markdown onboarding guide grounded in the evidence."""
        llm = self._llm if self._llm is not None else create_groq_llm(self._settings)
        prompt = (
            f"{_ONBOARDING_GUIDANCE}\n\n"
            f"Repository evidence (JSON):\n{json.dumps(_evidence_payload(evidence), indent=2)}"
        )
        response = llm.invoke(prompt)
        content = getattr(response, "content", response)
        text = str(content).strip()
        if not text:
            raise ValueError("LLM returned an empty onboarding guide.")
        return text

    def explain_guide(self, evidence: ProjectEvidence) -> str:
        """Return a single merged Markdown project guide grounded in evidence.

        The guide must satisfy the canonical five-section contract. A
        truncated (``finish_reason=length``) or structurally invalid
        response gets at most one bounded repair attempt; if it still fails,
        a ``ValueError`` is raised so callers surface an honest error rather
        than an incomplete guide.
        """
        llm = self._llm if self._llm is not None else create_groq_llm(self._settings)
        # Compact, deduplicated JSON payload keeps the request well under
        # Groq's 8,000 TPM limit while preserving all grounded facts.
        payload = json.dumps(
            _guide_evidence_payload(evidence), separators=(",", ":")
        )
        base_prompt = (
            f"{_PROJECT_GUIDE_GUIDANCE}\n\n"
            f"Repository evidence (JSON):\n{payload}"
        )
        problems: tuple[str, ...] = ()
        for attempt in range(2):
            prompt = base_prompt
            if attempt:
                prompt += _GUIDE_REPAIR_NOTE
            response = invoke_with_retry(lambda: llm.invoke(prompt))
            if is_truncated_llm_response(response):
                problems = ("response was truncated by the token limit",)
                logger.warning(
                    "Project guide attempt %d truncated (finish_reason=%s)",
                    attempt + 1,
                    llm_finish_reason(response),
                )
                continue
            content = getattr(response, "content", response)
            text = str(content).strip()
            if not text:
                problems = ("empty response",)
                continue
            problems = guide_structure_problems(text)
            if not problems:
                return text
            logger.warning(
                "Project guide attempt %d failed structure validation: %s",
                attempt + 1,
                "; ".join(problems),
            )
        raise ValueError(
            "LLM returned an incomplete project guide after a repair "
            f"attempt: {'; '.join(problems) or 'unknown problem'}"
        )

    def explain_modules(
        self, modules: tuple[ModuleEvidence, ...] | list[ModuleEvidence]
    ) -> str:
        """Return Markdown responsibility explanations for each module."""
        llm = self._llm if self._llm is not None else create_groq_llm(self._settings)
        payload = [
            {
                "name": mod.name,
                "files": list(mod.files),
                "functions": [
                    {
                        "name": fn.name,
                        "signature": fn.signature,
                        "file_path": fn.file_path,
                        "line_number": fn.line_number,
                        "reachable": fn.reachable,
                    }
                    for fn in mod.functions
                ],
                "classes": list(mod.classes),
                "imports": list(mod.imports),
                "entry_points": list(mod.entry_points),
                "entry_kinds": list(mod.entry_kinds),
                "role": mod.role,
                "status": mod.status,
                "flags": list(mod.flags),
                "unreachable_files": list(mod.unreachable_files),
                "placeholder_paths": list(mod.placeholder_paths),
                "external_calls": list(mod.external_calls),
            }
            for mod in modules
        ]
        prompt = (
            f"{_MODULE_GUIDANCE}\n\n"
            f"Module evidence (JSON):\n{json.dumps(payload, indent=2)}"
        )
        response = invoke_with_retry(lambda: llm.invoke(prompt))
        content = getattr(response, "content", response)
        text = str(content).strip()
        if not text:
            raise ValueError("LLM returned an empty module explanation.")
        return text

    def explain_user_features(
        self,
        features: tuple[FeatureEvidence, ...] | list[FeatureEvidence],
    ) -> str:
        """Return validated, source-exact summaries keyed by feature ID."""
        llm = self._llm if self._llm is not None else create_groq_llm(self._settings)
        payload = [
            {
                "feature_id": f.feature_id,
                "title_hint": f.title_hint,
                "description_evidence": list(f.description_evidence),
            }
            for f in features
        ]
        prompt = (
            f"{_FEATURE_GUIDANCE}\n\n"
            f"Feature evidence (JSON):\n{json.dumps(payload, indent=2)}"
        )
        response = invoke_with_retry(lambda: llm.invoke(prompt))
        content = getattr(response, "content", response)
        text = str(content).strip()
        if not text:
            raise ValueError("LLM returned an empty feature explanation.")
        try:
            records = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("LLM returned invalid feature-summary JSON.") from exc
        if not isinstance(records, list):
            raise ValueError("LLM feature summaries must be a JSON list.")

        by_id = {feature.feature_id: feature for feature in features}
        validated: dict[str, str | None] = {}
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("LLM feature summary must be a JSON object.")
            feature_id = record.get("feature_id")
            if not isinstance(feature_id, str) or feature_id not in by_id:
                continue
            if feature_id in validated:
                raise ValueError(f"Duplicate feature summary ID: {feature_id}")
            summary = record.get("summary")
            if summary is not None and (
                not isinstance(summary, str)
                or summary not in by_id[feature_id].description_evidence
            ):
                summary = None
            validated[feature_id] = summary
        return json.dumps(
            [
                {"feature_id": feature_id, "summary": summary}
                for feature_id, summary in validated.items()
            ],
            ensure_ascii=False,
        )


def _evidence_payload(evidence: ProjectEvidence) -> dict[str, object]:
    """Serialize ProjectEvidence into a compact JSON-safe dict for the prompt."""
    return {
        "repository": evidence.repository_slug,
        "repo_url": evidence.repo_url,
        "python_files": evidence.total_files,
        "functions": evidence.total_functions,
        "classes": evidence.total_classes,
        "methods": evidence.total_methods,
        "imports": evidence.total_imports,
        "top_level_dirs": dict(evidence.top_level_dirs),
        "top_imported_modules": dict(evidence.top_imports),
        "dependency_files": {
            path: content for path, content in evidence.dependency_files
        },
        "readme_excerpt": evidence.readme_excerpt,
        "entry_point_candidates": list(evidence.entry_point_candidates),
        "detected_entry_points": list(evidence.entry_points),
        "key_functions": [
            {
                "name": fn.name,
                "file_path": fn.file_path,
                "line_number": fn.line_number,
                "signature": fn.signature,
            }
            for fn in evidence.key_functions
        ],
        "important_files": [
            {"path": item.file_path, "reason": item.reason}
            for item in evidence.important_files
        ],
        "module_dependency_edges": evidence.module_dependency_edges,
        "key_classes": [
            {
                "name": cls.name,
                "file_path": cls.file_path,
                "line_number": cls.line_number,
                "method_count": cls.method_count,
            }
            for cls in evidence.key_classes
        ],
        "execution_flows": list(evidence.execution_flows),
        "module_connections": list(evidence.module_connections),
        "notable_imports": dict(evidence.notable_imports),
        "user_features": [
            {
                "feature_id": f.feature_id,
                "title_hint": f.title_hint,
                "entry_kinds": list(f.entry_kinds),
                "entry_points": list(f.entry_points[:6]),
                "execution_steps": list(f.steps[:8]),
                "external_calls": list(f.external_calls),
                "storage_calls": list(f.storage_calls),
                "confidence": f.confidence,
            }
            for f in evidence.user_features
        ],
        "technology_usage": {
            module: list(files) for module, files in evidence.technology_usage
        },
        "reachable_technology_usage": {
            module: list(files)
            for module, files in evidence.reachable_technology_usage
        },
        "unreachable_technologies": {
            module: list(files)
            for module, files in evidence.unreachable_technologies
        },
        "integration_calls": list(evidence.integration_calls),
        "docstrings": [
            {"location": loc, "summary": text}
            for loc, text in evidence.docstrings
        ],
        "code_excerpts": [
            {"location": label, "code": text}
            for label, text in evidence.code_excerpts
        ],
        "placeholder_signals": list(evidence.placeholder_signals),
    }


def _strip_comment_banners(text: str) -> str:
    """Drop blank lines and decorative comment separators from manifests."""
    lines: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or (s.startswith("#") and ("─" in s or "---" in s or "===" in s)):
            continue
        lines.append(s)
    return "\n".join(lines)[:450]


def _is_dev_or_unused_entry_text(
    text: str, unreachable_entry_keys: tuple[str, ...] | set[str]
) -> bool:
    """True when an entry/flow line belongs to a dev script, test, or code
    that reachability analysis proved is never executed by the app.

    Matching is evidence-based: only entry points whose ``file:line`` key
    was computed unreachable are filtered — a LangGraph workflow that IS
    reachable stays eligible.
    """
    low = text.lower()
    if any(tok in low for tok in ("scripts/", "tools/", "test_", "_test.py", "tests/")):
        return True
    # Keys are "file:line"; entry strings are "file:line [kind] ...".
    # Require an exact key match followed by a space or end-of-string so
    # "app.py:5" never matches "app.py:50" or "app.py:500".
    return any(
        text == key or text.startswith(key + " ")
        for key in unreachable_entry_keys
    )


def _guide_evidence_payload(evidence: ProjectEvidence) -> dict[str, object]:
    """Lean, filtered JSON payload for the non-expert Project Guide.

    Filters out developer scripts, tests, and unreachable workflow entries
    from user-facing features and flows, drops duplicate/stdlib fields so
    requests fit comfortably under Groq's 8,000 TPM limit, and keeps
    signal-centered code excerpts and docstrings intact.
    """
    unreachable_keys = set(evidence.unreachable_entry_points)
    has_reachability = bool(
        evidence.reachable_technology_usage or evidence.unreachable_technologies
    )

    real_features = [
        f
        for f in evidence.user_features
        if not any(
            _is_dev_or_unused_entry_text(ep, unreachable_keys)
            for ep in f.entry_points
        )
        and not (
            f.entry_kinds == ("streamlit_app",) and not f.steps
        )
    ]
    real_flows = [
        flow
        for flow in evidence.execution_flows
        if not _is_dev_or_unused_entry_text(flow, unreachable_keys)
    ]
    real_entry_points = [
        ep
        for ep in evidence.entry_points
        if not _is_dev_or_unused_entry_text(ep, unreachable_keys)
    ]

    payload: dict[str, object] = {
        "repository": evidence.repository_slug,
        "repo_url": evidence.repo_url,
        "python_files": evidence.total_files,
        "top_level_dirs": dict(evidence.top_level_dirs),
        "readme_excerpt": evidence.readme_excerpt[:550],
        "dependency_files": {
            path: _strip_comment_banners(content)
            for path, content in evidence.dependency_files
        },
        "detected_entry_points": real_entry_points[:6],
        "user_features": [
            {
                "title_hint": f.title_hint,
                "entry_kinds": list(f.entry_kinds),
                "execution_steps": list(f.steps[:6]),
                "external_calls": list(f.external_calls[:4]),
                "storage_calls": list(f.storage_calls[:4]),
                "confidence": f.confidence,
            }
            for f in real_features[:6]
        ],
        "execution_flows": real_flows[:5],
        "module_connections": list(evidence.module_connections[:8]),
        "reachable_technology_usage": {
            module: list(files)
            for module, files in evidence.reachable_technology_usage
        },
        "unreachable_technologies": {
            module: list(files)
            for module, files in evidence.unreachable_technologies
        },
        "integration_calls": list(evidence.integration_calls[:10]),
        "docstrings": [
            {"location": loc, "summary": text}
            for loc, text in evidence.docstrings[:8]
        ],
        "code_excerpts": [
            {"location": label, "code": text}
            for label, text in evidence.code_excerpts
        ],
        "placeholder_signals": list(evidence.placeholder_signals[:12]),
    }
    if not has_reachability:
        payload["technology_usage"] = {
            module: list(files) for module, files in evidence.technology_usage
        }
        payload["key_functions"] = [
            {
                "name": fn.name,
                "file_path": fn.file_path,
                "signature": fn.signature,
            }
            for fn in evidence.key_functions[:6]
        ]
    return payload
