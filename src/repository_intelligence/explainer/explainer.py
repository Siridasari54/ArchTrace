"""Groq-backed project explanation generation from collected evidence."""

from __future__ import annotations

import json
import logging
from typing import Any

from repository_intelligence.agent.llm import create_groq_llm, invoke_with_retry
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.analysis.user_features import FeatureEvidence
from repository_intelligence.explainer.models import (
    ModuleEvidence,
    ProjectEvidence,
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
imports with the files that use them, classified external/storage
integration call sites, discovered user-facing features with traced
steps, dependency manifests, README excerpts, real code excerpts, and
detected placeholder/disabled-code signals.

Write a project guide for a smart NON-EXPERT reader — someone with no
technical background who wants to understand what this software is and
why it exists. Imagine explaining it to a curious colleague over coffee.
The whole guide should take about 3-5 minutes to read.

Adapt the explanation to what this repository actually is (web app,
API service, AI application, developer tool, automation script, data
pipeline, library, or framework). Do NOT force a template — describe
the real workflows that exist.

If the repository is a LIBRARY or FRAMEWORK rather than a runnable
application, its "users" are developers who import it. Explain what the
library provides — its main API, decorators, base classes, and typical
usage patterns — using the key_functions/key_classes evidence. Do NOT
describe bundled example programs, demos, documentation snippets, or
tests as the product's capabilities; mention examples only as
illustrations of how the library is used.

Use EXACTLY these sections, in this order:

## What is this project?
What the software is, the real-world problem it solves and why it was
needed, who it is for, and the value it gives them. Be concrete and
specific to THIS repository — a description that could fit any project
is a failure. Several connected paragraphs.

## Who uses it and what can they do?
The real user-facing capabilities, based on the `user_features` evidence
and detected entry points. For EACH capability explain in plain words:
what the user can do, why it is useful, and how the app handles it —
with one short concrete example (e.g. "a user uploads a PDF, the app
extracts the text, and a few seconds later answers questions about it").
Do NOT list internal libraries, classes, scripts, utilities, bundled
example programs, demos, or tests as capabilities — only things a real
user of the product can do.

## How does it work?
Explain each important workflow SEPARATELY, one after another. For each:
the trigger (what starts it), the main processing steps in order,
any decisions or branches, external services it talks to, and the final
output the user sees. Write connected paragraphs a non-expert can
follow. Do NOT present developer scripts, maintenance utilities, or
tests as user workflows.

## Technologies and why they are used
Group technologies by role — only the groups that apply: interface,
application logic, AI/ML, data processing, storage, integrations. For
each technology say what it does for THIS app and why it was chosen
(only when the evidence supports the reason; otherwise just say what it
does). Mention a technology ONLY if the evidence shows it is actually
used by the application — an import sitting in unused code, a README
mention, or a dependency that is never reached does not count.

## Limitations and unfinished parts
Be honest about what is partial, disabled, placeholder, or unverified.
Use the `placeholder_signals` and `code_excerpts` evidence: if code is
explicitly disabled, a stub, a placeholder, or raises "not implemented",
say so plainly and explain the consequence for the user. If a detected
capability could not be confirmed as reachable, say it "appears to exist
but is not confirmed". If nothing is found, write one sentence saying no
limitations were detected in the analyzed code.

Rules:
- SIMPLE ENGLISH. Explain any technical term (API, embedding, chunking,
  orchestration, pipeline) in plain words the first time you use it.
- NO file paths, line numbers, function names, class names, code
  snippets, metrics, or tables anywhere in the guide. Describe behavior,
  not identifiers.
- NEVER invent features, workflows, technologies, integrations, or
  behaviors. Every claim must be supported by the evidence.
- Distinguish confirmed facts from inference: use "the code shows",
  "appears to", "may" appropriately. Never present uncertain evidence
  as fact.
- Keep paragraphs short and connected. No bullet-point dumps except
  where a short list genuinely helps readability.
- The guide must let a non-technical reader explain back what the
  project does, who it serves, and how it works end-to-end."""


_MODULE_GUIDANCE = """You are RepoMind's module analyst. You will receive a
JSON array of repository modules, each with verified facts collected by
STATIC ANALYSIS: file lists, key functions with signatures and locations,
class names, third-party imports, detected entry points inside the module,
and external/storage call sites.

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
- Base every claim on the provided evidence. NEVER invent files,
  functions, integrations, or behaviors.
- If a module's role cannot be determined, say "Not identifiable from
  static analysis" explicitly.
- Cite `file_path:line_number` for functions, classes, entry points, and
  call sites you mention.
- Write in natural, beginner-friendly paragraphs — no bullet dumps.
- Keep each module section focused and concise."""


_FEATURE_GUIDANCE = """You are RepoMind's feature analyst. You will receive
a JSON array of user-facing features discovered by STATIC ANALYSIS of a
repository. Each feature already groups related routes, workflows, or
scripts into one capability, with verified evidence: entry-point
locations, traced execution steps (`name (file:line)` in call order),
touched files, and detected external/storage call sites.

For EACH feature write a Markdown section using EXACTLY this heading:

## <short human-friendly feature name>

Then write connected paragraphs covering, in this order:

1. **What it does** — what a user can accomplish with this feature and
   the problem it solves. First paragraph, no label.
2. **How it works** — a short understandable summary of the internal
   process, based only on the traced steps.
3. **Execution:** — a single line `A → B → C → Response` summarizing the
   verified flow from user input to final output. Use ONLY stages that
   appear in the traced steps; you may group consecutive internal
   helpers into one stage label but never invent a stage.
4. **Dependencies and integrations** — internal modules, databases,
   APIs, external services, or LLMs, ONLY when present in the evidence.
5. **Output** — what the application produces or returns.
6. **Source code** — the key `file_path:line` references.
7. **Limitations** — only if the trace is partial; otherwise omit.

Rules:
- Use the feature's evidence; NEVER invent functionality, integrations,
  or workflow stages.
- Name features by what users DO (e.g. "Ask Placement Questions",
  "Document Ingestion"), not by file or route names.
- If a feature's purpose cannot be determined, say "Not identifiable
  from static analysis".
- Keep each section concise and readable for a developer new to the repo.
- Distinguish confirmed evidence from best-effort guesses."""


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
        """Return a single merged Markdown project guide grounded in evidence."""
        llm = self._llm if self._llm is not None else create_groq_llm(self._settings)
        # Compact JSON: indent=2 whitespace costs thousands of tokens on
        # large evidence payloads and can exceed per-minute TPM limits.
        payload = json.dumps(
            _evidence_payload(evidence), separators=(",", ":")
        )
        prompt = f"{_PROJECT_GUIDE_GUIDANCE}\n\nRepository evidence (JSON):\n{payload}"
        response = invoke_with_retry(lambda: llm.invoke(prompt))
        content = getattr(response, "content", response)
        text = str(content).strip()
        if not text:
            raise ValueError("LLM returned an empty project guide.")
        return text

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
                    }
                    for fn in mod.functions
                ],
                "classes": list(mod.classes),
                "imports": list(mod.imports),
                "entry_points": list(mod.entry_points),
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
        """Return Markdown feature explanations grounded in evidence."""
        llm = self._llm if self._llm is not None else create_groq_llm(self._settings)
        payload = [
            {
                "feature_id": f.feature_id,
                "title_hint": f.title_hint,
                "entry_kinds": list(f.entry_kinds),
                "entry_points": list(f.entry_points),
                "execution_steps": list(f.steps),
                "files": list(f.files),
                "external_calls": list(f.external_calls),
                "storage_calls": list(f.storage_calls),
                "confidence": f.confidence,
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
        return text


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
        "integration_calls": list(evidence.integration_calls),
        "code_excerpts": [
            {"location": label, "code": text}
            for label, text in evidence.code_excerpts
        ],
        "placeholder_signals": list(evidence.placeholder_signals),
    }
