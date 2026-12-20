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
of a Python repository: detected entry points, traced execution flows
(entry point -> functions it calls, in order), module dependency
connections, key functions and classes with locations, third-party
imports, dependency manifests, and README excerpts.

Your job is to make a developer understand this project as deeply as an
experienced teammate onboarding them — WITHOUT reading every file. Treat
the README as a supporting hint only; ground every claim in the code
evidence (imports, entry points, execution flows, module connections,
key functions/classes), never in documentation alone.

Write ONE comprehensive, detailed Markdown guide that reads like an
experienced developer onboarding a new teammate. Use EXACTLY these
sections:

## 1. About the Project
What this software actually is, what it does, why it exists, who uses
it and how they use it, and what problem it solves — inferred from
code behavior, not just the README.

## 2. How the Application Works
The complete lifecycle: what happens when a user first interacts with
the application, through every processing stage, to how the final
result is generated and presented. Follow the actual execution order
shown in the execution_flows evidence.

## 3. Step-by-Step Internal Workflow
Every major processing stage IN EXECUTION ORDER. For each stage write
a connected paragraph covering: what happens inside it, why it is
needed, which components/functions handle it (with `file_path:line`
citations), and how data moves to the next stage. Use the traced
execution flows as your backbone — do not invent stages that are not
evidenced, and do not skip stages that are.

## 4. Core Functionality
The real capabilities users get, each explained with a practical
example of how it is used end-to-end (e.g. "a user submits a document,
it is parsed and chunked, embedded and stored, and a later question
retrieves the relevant chunks to generate an answer").

## 5. Architecture Explanation
How the important components, services, modules, and external
dependencies work together — based on module_connections and detected
entry points, not guesswork.

## 6. Technology Explanation
Where and why each major technology is used, based ONLY on
notable_imports and dependency_files evidence (e.g. FastAPI serves
routes, LangGraph orchestrates agents, httpx calls external APIs).

## 7. Complete Understanding
The important internal logic a developer must grasp — data flow from
input to processing to output, key classes and their roles, error
handling or fallback paths where visible in the evidence.

Rules:
- Base every claim on the provided evidence. NEVER invent features,
  workflows, technologies, files, or behaviors.
- If a workflow stage or integration cannot be verified from the
  evidence, say "Not identifiable from static analysis" explicitly.
- Cite `file_path:line_number` for every file, function, class, or route
  you mention. Prefer the exact locations given in the evidence.
- Write in detailed, connected PARAGRAPHS in a logical sequence — not
  bullet lists or headings with empty descriptions. Explain technical
  terms (e.g. embedding, chunking, orchestration) in plain language the
  first time they appear.
- The guide must be detailed enough that a reader understands what the
  project does and how it works without opening every source file.
- Do NOT dump raw metrics, file counts, or entry-point lists — explain
  what they mean instead.
- Distinguish confirmed detections from best-effort guesses when the
  evidence marks them."""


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
        prompt = (
            f"{_PROJECT_GUIDE_GUIDANCE}\n\n"
            f"Repository evidence (JSON):\n{json.dumps(_evidence_payload(evidence), indent=2)}"
        )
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
    }
