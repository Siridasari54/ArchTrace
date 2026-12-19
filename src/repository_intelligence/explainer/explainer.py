"""Groq-backed project explanation generation from collected evidence."""

from __future__ import annotations

import json
import logging
from typing import Any

from repository_intelligence.agent.llm import create_groq_llm
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.explainer.models import ProjectEvidence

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
will receive a JSON object of verified facts collected from a Python
repository (file counts, imports, folder structure, README excerpts,
dependency files, detected entry points, key functions, and important
files).

Write ONE concise Markdown guide for a developer seeing this repository
for the first time. Cover each topic exactly once — do not repeat the
same information across sections. Use EXACTLY these sections:

## 1. What This Project Does
Purpose and the problem it solves, in plain language.

## 2. Main Features
Major functionalities with the source files that implement them.

## 3. Technology Stack
Only technologies supported by imports and dependency/config evidence.

## 4. Important Folders & Files
What each important folder/file is responsible for.

## 5. How It Works
Brief explanation of how the major parts connect, based on detected
entry points and module dependencies.

## 6. Where To Start Reading
The single best file to read first and why, based on detected entry
points.

## 7. Recommended Reading Order
An ordered list of files a new developer should read, each with
`path:line` where available and a one-line reason.

## 8. Key Functions to Understand
Important functions/methods, what they do, and why they matter.

Rules:
- Base every claim on the provided evidence. Never invent files,
  functions, features, or technologies.
- If the entry point cannot be determined, say "Not identified from the
  available code" in section 6.
- Cite `file_path:line_number` for every file and function you mention.
- Keep it concise — a guide, not a full documentation page.
- Distinguish confirmed entry points from best-effort guesses when the
  evidence marks them."""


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
        response = llm.invoke(prompt)
        content = getattr(response, "content", response)
        text = str(content).strip()
        if not text:
            raise ValueError("LLM returned an empty project guide.")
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
    }
