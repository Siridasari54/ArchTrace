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
imports with the files that use them, classified external/storage
integration call sites, discovered user-facing features with their
traced steps, dependency manifests, and README excerpts.

Your job is to make a developer understand this project as deeply as an
experienced teammate onboarding them — WITHOUT reading every file. Treat
the README as a supporting hint only; ground every claim in the code
evidence (imports, entry points, execution flows, module connections,
key functions/classes, features, integration calls), never in
documentation alone.

Write ONE comprehensive, detailed Markdown guide that reads like an
experienced developer onboarding a new teammate. Use EXACTLY these
sections, in this order:

## 1. What This Project Does
A detailed project introduction: what the software is, the problem it
solves and why it is needed, who the intended users are and what they
can do with it, its main capabilities, and how it works at a high
level. Be specific to THIS repository — several connected paragraphs,
not a one-line summary.

## 2. Features — What Users Can Do
The actual user-facing features, derived from the `user_features`
evidence (ignore it only if the list is empty). For EACH feature
explain: what it does, why it is useful, how a user interacts with it,
what happens internally at a high level, and the relevant source files.
Do NOT present internal scripts, utilities, or every function as a
feature — only real user-facing capabilities. Use the feature's traced
`execution_steps` and `files` as evidence.

## 3. Technologies Used
The actual technologies detected in the code. For EACH technology
explain: what it is, where it is used (cite the importing files from
`technology_usage`), why it is used, and which part of the application
depends on it. Verify usage from `notable_imports`, `technology_usage`,
and `integration_calls` — do NOT list a technology merely because it
appears in a README or dependency manifest without code evidence.

## 4. How the Complete Project Works — From Start to End
THIS IS THE MOST IMPORTANT SECTION. Provide a detailed, sequential
explanation of the complete application lifecycle, starting from the
application entry point and continuing until the final output reaches
the user. Cover, wherever the evidence supports it: application
startup and entry point, configuration and dependency initialization,
user interaction, input processing, routing, business logic execution,
internal service calls, database or external service interactions,
AI/ML/RAG processing, response generation, and the final output.

For every important step write a connected paragraph covering: what
happens, why it happens, which file/function implements it (with
`file_path:line` citations), what data enters and what output is
produced, and what the next step is. Use the traced `execution_flows`
as your backbone — do not invent stages that are not evidenced, and do
not skip stages that are.

If the evidence shows a RAG-based application (document ingestion,
chunking, embeddings, vector storage, retrieval, LLM answering),
describe TWO separate workflows in detail:
- **Document Ingestion Pipeline**: document input, reading and text
  extraction, cleaning, chunking, metadata, embedding generation,
  vector/keyword indexing and storage.
- **User Query Pipeline**: question input, query processing/intent
  detection, retrieval, reranking, context preparation, LLM processing,
  answer and citation generation.
For non-RAG projects, explain their actual processing lifecycle
instead — never force RAG steps into unrelated projects.

## 5. Important Files and Folders
Explain the important project files and folders (draw on
`important_files`, `key_functions`, `key_classes`, `entry_points`,
`top_level_dirs`, and `module_connections`). For each one show: name,
responsibility, important functions/classes where applicable, and how
it connects to other components. Focus on core application files — do
not list every file in the repository.

## 6. How to Start Understanding This Codebase
A beginner-friendly developer reading guide based on the actual
project structure: which file to open first (use the detected entry
points), which files to read next and why, where the main workflow is
defined, where core business logic lives, where configuration is
handled, and where tests are located (look for test directories and
files in the evidence). Give a logical reading order.

Rules:
- Base every claim on the provided evidence. NEVER invent features,
  workflows, technologies, files, functions, routes, or behaviors.
- If a detail cannot be verified from the evidence, write "Not
  identifiable from static analysis" explicitly — never guess.
- Cite `file_path:line_number` for every file, function, class, route,
  or integration you mention. Prefer the exact locations given in the
  evidence.
- Write in detailed, connected PARAGRAPHS in a logical sequence.
  Explain technical terms (e.g. embedding, chunking, orchestration,
  reranking) in plain language the first time they appear. Numbered or
  bulleted lists are acceptable only for reading orders and per-feature
  file references.
- Distinguish confirmed detections from best-effort guesses when the
  evidence marks them (entry-point confidence, feature confidence).
- Do NOT dump raw metrics, file counts, or entry-point lists — explain
  what they mean instead.
- The guide must be detailed enough that a reader understands what the
  project does and how it works end-to-end without opening every source
  file."""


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
        "user_features": [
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
            for f in evidence.user_features
        ],
        "technology_usage": {
            module: list(files) for module, files in evidence.technology_usage
        },
        "integration_calls": list(evidence.integration_calls),
    }
