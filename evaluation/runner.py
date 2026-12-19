"""Evaluation runner: executes the fixed dataset against RepoMind's agent.

Usage::

    python -m evaluation.runner --repo evaluation/fixtures/sample_repo

Requires GROQ_API_KEY for live runs (the agent uses the real Groq LLM).
The runner builds the same services the Streamlit app uses, so results
reflect the real pipeline. Scores are heuristic — see scorer.py.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from repository_intelligence.agent.repo_agent import RepositoryInvestigationAgent
from repository_intelligence.agent.tools import RepositoryToolContext
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.models import (
    RepositoryIngestionResult,
    RepositoryRef,
)
from repository_intelligence.ingestion.file_collector import FileCollector
from repository_intelligence.ingestion.file_reader import SafeFileReader
from repository_intelligence.ingestion.repository_tree import RepositoryTreeGenerator
from repository_intelligence.services.code_intelligence_service import (
    CodeIntelligenceService,
)
from repository_intelligence.services.dependency_service import DependencyService

from evaluation.dataset import QUESTIONS, EvalQuestion
from evaluation.scorer import AnswerScore, score_answer, summarize

DEFAULT_REPO = (
    Path(__file__).resolve().parent / "fixtures" / "sample_repo"
)


@dataclass(frozen=True, slots=True)
class EvalRow:
    """One evaluated question with its score and answer preview."""

    question: EvalQuestion
    score: AnswerScore
    answer_preview: str
    error: str = ""


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Full evaluation output: rows plus aggregate metrics."""

    rows: tuple[EvalRow, ...]
    metrics: dict[str, float]
    repository_slug: str

    def to_markdown(self) -> str:
        """Render the report as a simple Markdown summary."""
        lines = [
            f"# RepoMind Agent Evaluation — {self.repository_slug}",
            "",
            "Dataset: 24 fixed questions targeting the bundled sample_repo fixture.",
            "Scores are heuristic (keyword coverage, citation validity, evidence",
            "support, honesty). They measure grounding on one known codebase and",
            "do not prove general accuracy.",
            "",
            "| Metric | Value |",
            "|---|---:|",
        ]
        for key, value in self.metrics.items():
            lines.append(f"| {key} | {value:.1f} |")
        lines.extend(["", "| ID | Category | Overall | Citations | Answer |", "|---|---|---:|---|---|"])
        for row in self.rows:
            preview = row.answer_preview.replace("|", "\\|")[:80]
            cite = f"{row.score.citations_valid}/{row.score.citations_total}"
            lines.append(
                f"| {row.question.id} | {row.question.category} "
                f"| {row.score.overall:.2f} | {cite} | {preview} |"
            )
        return "\n".join(lines) + "\n"


def build_ingestion_result(repo_path: Path) -> RepositoryIngestionResult:
    """Build a minimal ingestion result for a local repository path."""
    settings = RepositorySettings()
    files = tuple(FileCollector(settings).collect(repo_path))
    tree = RepositoryTreeGenerator().build_from_paths(
        repo_path.name, [f.relative_path for f in files]
    )
    return RepositoryIngestionResult(
        repository=RepositoryRef(
            raw_url=f"local://{repo_path.name}",
            normalized_url=f"local://{repo_path.name}",
            owner="local",
            name=repo_path.name,
        ),
        local_path=repo_path.resolve(),
        files=files,
        tree=tree,
    )


def run_evaluation(
    repo_path: Path | str,
    *,
    agent: object | None = None,
    limit: int | None = None,
) -> EvalReport:
    """Run the question dataset against the agent and score the answers."""
    root = Path(repo_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Repository path does not exist: {root}")

    settings = RepositorySettings(
        metadata_db_path=Path(tempfile.mkdtemp()) / "eval-meta.db"
    )
    ingestion = build_ingestion_result(root)
    code_service = CodeIntelligenceService(settings=settings)
    dep_service = DependencyService(settings=settings)
    analysis = code_service.analyze_repository(
        root, repository_slug=ingestion.repository.slug
    )
    file_graph = dep_service.build_file_dependency_graph(analysis)
    call_graph, _ = dep_service.build_call_graph(root, analysis)
    context = RepositoryToolContext(
        repo_path=root,
        repository_slug=ingestion.repository.slug,
        analysis=analysis,
        file_graph=file_graph,
        call_graph=call_graph,
        code_service=code_service,
        dependency_service=dep_service,
        file_reader=SafeFileReader(settings),
    )
    agent_impl = agent or RepositoryInvestigationAgent(settings)

    repo_files = {
        f.relative_path: _line_count(root / f.relative_path)
        for f in ingestion.files
    }
    questions = QUESTIONS[:limit] if limit else QUESTIONS
    rows: list[EvalRow] = []
    for question in questions:
        rows.append(_evaluate_one(agent_impl, question, context, repo_files))

    scored = [(row.question, row.score) for row in rows]
    return EvalReport(
        rows=tuple(rows),
        metrics=summarize(scored),
        repository_slug=ingestion.repository.slug,
    )


def _evaluate_one(agent, question, context, repo_files) -> EvalRow:
    """Ask one question and score the resulting answer."""
    try:
        result = agent.ask(question.question, context=context)
    except Exception as exc:  # noqa: BLE001 - record and continue evaluation
        return EvalRow(
            question=question,
            score=AnswerScore(0, 0, 0, 0, 0, 0, 0),
            answer_preview="",
            error=str(exc),
        )
    answer_text = result.answer.direct_answer
    score = score_answer(
        question,
        answer_text,
        evidence_count=len(result.answer.evidence),
        repo_files=repo_files,
    )
    return EvalRow(
        question=question,
        score=score,
        answer_preview=answer_text[:120].replace("\n", " "),
    )


def _line_count(path: Path) -> int:
    """Return the line count of a file, or 1 for unreadable files."""
    try:
        return len(path.read_text(encoding="utf-8").splitlines()) or 1
    except OSError:
        return 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the evaluation runner."""
    parser = argparse.ArgumentParser(description="Run the RepoMind agent evaluation.")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_evaluation(args.repo, limit=args.limit)
    markdown = report.to_markdown()
    if args.output:
        args.output.write_text(markdown, encoding="utf-8")
        print(f"Report written to {args.output}")
    else:
        print(markdown)
    print(
        f"Overall: {report.metrics.get('overall_pct', 0):.1f}% "
        f"across {int(report.metrics.get('questions', 0))} questions",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
