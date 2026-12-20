"""Benchmark Ask ArchTrace latency on the placement repo."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from repository_intelligence.agent.repo_agent import RepositoryInvestigationAgent
from repository_intelligence.agent.tools import RepositoryToolContext
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.ingestion.file_reader import SafeFileReader
from repository_intelligence.services.code_intelligence_service import (
    CodeIntelligenceService,
)
from repository_intelligence.services.dependency_service import DependencyService

REPO_DIR = Path("data/repositories/Siridasari54__placement_intelligence_ass")
SLUG = "Siridasari54__placement_intelligence_ass"

QUESTIONS = [
    "Explain the overall architecture and key modules.",
    "How does document ingestion work?",
    "What happens when confidence is low?",
    "Explain SemanticCache.get.",
]


def main() -> None:
    settings = RepositorySettings()
    code = CodeIntelligenceService(settings=settings)
    dep = DependencyService(settings=settings)
    t0 = time.perf_counter()
    analysis = code.analyze_repository(REPO_DIR, repository_slug=SLUG)
    file_graph = dep.build_file_dependency_graph(analysis)
    call_graph, call_sites = dep.build_call_graph(REPO_DIR, analysis)
    print(f"analysis+graphs: {time.perf_counter()-t0:.1f}s")

    context = RepositoryToolContext(
        repo_path=REPO_DIR,
        repository_slug=SLUG,
        analysis=analysis,
        file_graph=file_graph,
        call_graph=call_graph,
        code_service=code,
        dependency_service=dep,
        file_reader=SafeFileReader(settings),
    )
    agent = RepositoryInvestigationAgent(settings)
    history: list[dict] = []
    for q in QUESTIONS:
        t = time.perf_counter()
        try:
            result = agent.ask(q, context=context, chat_history=history)
            dt = time.perf_counter() - t
            print(
                f"\nQ: {q}\n  total={dt:.1f}s llm={result.llm_ms/1000:.1f}s "
                f"tools={result.tool_ms/1000:.1f}s steps={len(result.steps)}"
            )
            for s in result.steps:
                print(f"    - {s.tool_name} {s.arguments} ({s.duration_ms:.0f}ms)")
            history.append({"role": "user", "content": q})
            history.append({"role": "assistant", "content": result.answer.direct_answer[:400]})
        except Exception as exc:  # noqa: BLE001
            print(f"\nQ: {q}\n  FAILED after {time.perf_counter()-t:.1f}s: {exc}")


if __name__ == "__main__":
    sys.exit(main())
