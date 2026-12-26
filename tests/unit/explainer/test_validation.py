"""Tests for deterministic guide-claim validation."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.analysis.entry_points import detect_entry_points
from repository_intelligence.explainer.validation import (
    validate_guide_technologies,
)
from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.services.dependency_service import DependencyService

from tests.unit.explainer.conftest import (
    build_analysis,
    build_ingestion_result,
)


def _repo_with_dead_langgraph(tmp_path: Path):
    """App entry that never calls the LangGraph module."""
    repo_dir = tmp_path / "dead-graph-app"
    (repo_dir / "dead").mkdir(parents=True)
    (repo_dir / "dead" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "dead" / "agent.py").write_text(
        "from langgraph.graph import StateGraph, END\n\n"
        "def build() -> object:\n"
        "    g = StateGraph(dict)\n"
        "    return g\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text(
        "def main() -> None:\n"
        "    print('hello')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    return repo_dir


def _analyze(repo_dir: Path, slug: str, tmp_path: Path):
    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug=slug)
    settings = RepositorySettings(metadata_db_path=tmp_path / f"{slug}.db")
    dep = DependencyService(settings=settings)
    call_graph, _ = dep.build_call_graph(repo_dir, analysis)
    report = detect_entry_points(ingestion, settings=settings)
    return ingestion, analysis, call_graph, report


def test_unreachable_langgraph_claim_marked_unverified(tmp_path: Path) -> None:
    repo_dir = _repo_with_dead_langgraph(tmp_path)
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__dead-graph", tmp_path
    )
    guide = "This app uses LangGraph to orchestrate agents.\n"

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert "langgraph" in unverified
    assert "*(unverified)*" in validated


def test_reachable_technology_claim_not_marked(tmp_path: Path) -> None:
    repo_dir = tmp_path / "api-app"
    repo_dir.mkdir()
    (repo_dir / "routes.py").write_text(
        "from fastapi import FastAPI\n\n"
        "app = FastAPI()\n\n"
        "@app.get('/health')\n"
        "def health() -> dict:\n"
        "    return {'ok': True}\n",
        encoding="utf-8",
    )
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__api-app", tmp_path
    )
    guide = "This service is built with FastAPI.\n"

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert "fastapi" not in unverified
    assert "*(unverified)*" not in validated


def test_common_noun_requests_not_flagged(tmp_path: Path) -> None:
    repo_dir = _repo_with_dead_langgraph(tmp_path / "nouns")
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__dead-graph2", tmp_path
    )
    guide = "Users can send requests and the app answers them.\n"

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert "requests" not in unverified
    assert "*(unverified)*" not in validated


def test_capitalized_requests_flagged_when_unevidenced(tmp_path: Path) -> None:
    repo_dir = _repo_with_dead_langgraph(tmp_path / "nouns2")
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__dead-graph3", tmp_path
    )
    guide = "It uses the Requests library for HTTP calls.\n"

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert "requests" in unverified
    assert "*(unverified)*" in validated


def test_already_marked_claim_not_remarked(tmp_path: Path) -> None:
    repo_dir = _repo_with_dead_langgraph(tmp_path / "nouns3")
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__dead-graph4", tmp_path
    )
    guide = "It uses LangGraph *(unverified)* for agents.\n"

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert validated.count("*(unverified)*") == 1


def _analyze_with_graphs(repo_dir: Path, slug: str, tmp_path: Path):
    """Like ``_analyze`` but also returns file/call graphs and call sites."""
    from repository_intelligence.services.dependency_service import (
        DependencyService,
    )

    ingestion = build_ingestion_result(repo_dir)
    analysis = build_analysis(repo_dir, slug=slug)
    settings = RepositorySettings(metadata_db_path=tmp_path / f"{slug}.db")
    dep = DependencyService(settings=settings)
    file_graph = dep.build_file_dependency_graph(analysis)
    call_graph, call_sites = dep.build_call_graph(repo_dir, analysis)
    report = detect_entry_points(ingestion, settings=settings)
    return ingestion, analysis, file_graph, call_graph, call_sites, report


def test_imported_but_uncalled_module_tech_stays_unverified(
    tmp_path: Path,
) -> None:
    """``import torch`` inside a never-called function must not verify."""
    repo_dir = tmp_path / "imported-dead"
    repo_dir.mkdir()
    (repo_dir / "helpers.py").write_text(
        "def unused_model() -> object:\n"
        "    import torch\n"
        "    return torch\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text(
        "import helpers\n\n"
        "def main() -> None:\n"
        "    print('hi')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (
        ingestion,
        analysis,
        file_graph,
        call_graph,
        call_sites,
        report,
    ) = _analyze_with_graphs(repo_dir, "octocat__imported-dead", tmp_path)
    guide = "This app uses PyTorch for neural inference.\n"

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        call_sites=call_sites,
        entry_report=report,
        file_graph=file_graph,
    )

    assert "pytorch" in unverified
    assert "PyTorch *(unverified)*" in validated


def test_benchmark_script_does_not_verify_its_dependencies(
    tmp_path: Path,
) -> None:
    """A benchmarks/ script must not seed application reachability."""
    repo_dir = tmp_path / "bench-app"
    (repo_dir / "benchmarks").mkdir(parents=True)
    (repo_dir / "bench_helper.py").write_text(
        "import tensorflow as tf\n\n"
        "def run() -> None:\n"
        "    print(tf.__name__)\n",
        encoding="utf-8",
    )
    (repo_dir / "benchmarks" / "score.py").write_text(
        "import bench_helper\n\n"
        "def main() -> None:\n"
        "    bench_helper.run()\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text(
        "def main() -> None:\n"
        "    print('hi')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (
        ingestion,
        analysis,
        file_graph,
        call_graph,
        call_sites,
        report,
    ) = _analyze_with_graphs(repo_dir, "octocat__bench-app", tmp_path)
    guide = "This service is built with TensorFlow.\n"

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        call_sites=call_sites,
        entry_report=report,
        file_graph=file_graph,
    )

    assert "tensorflow" in unverified
    assert "TensorFlow *(unverified)*" in validated


def _write_langgraph_agent(repo_dir: Path) -> None:
    """LangGraph workflow module with a compiled ``app`` object."""
    (repo_dir / "agent").mkdir(parents=True, exist_ok=True)
    (repo_dir / "agent" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "agent" / "graph.py").write_text(
        "from langgraph.graph import StateGraph, START, END\n\n"
        "def step(state):\n"
        "    return state\n\n"
        "builder = StateGraph(dict)\n"
        "builder.add_node('step', step)\n"
        "builder.add_edge(START, 'step')\n"
        "builder.add_edge('step', END)\n"
        "app = builder.compile()\n",
        encoding="utf-8",
    )


def test_imported_but_never_invoked_langgraph_stays_unreachable(
    tmp_path: Path,
) -> None:
    """Importing a workflow module is not proof the workflow runs."""
    from repository_intelligence.explainer.reachability import (
        compute_reachable_files,
        compute_unreachable_entry_points,
    )

    repo_dir = tmp_path / "imported-dead-wf"
    _write_langgraph_agent(repo_dir)
    (repo_dir / "main.py").write_text(
        "from agent.graph import app\n\n"
        "def main() -> None:\n"
        "    print('hi')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (
        ingestion,
        analysis,
        file_graph,
        call_graph,
        call_sites,
        report,
    ) = _analyze_with_graphs(repo_dir, "octocat__imported-dead-wf", tmp_path)

    reachable = compute_reachable_files(
        call_graph, report, file_graph=file_graph, call_sites=call_sites
    )
    unreachable = compute_unreachable_entry_points(report, reachable)
    assert any(
        key.startswith("agent/graph.py:") for key in unreachable or ()
    )

    guide = "This app is built with LangGraph.\n"
    _validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        call_sites=call_sites,
        entry_report=report,
        file_graph=file_graph,
    )
    assert "langgraph" in unverified


def test_invoked_langgraph_workflow_in_other_file_stays_reachable(
    tmp_path: Path,
) -> None:
    """A compiled graph invoked from reachable code keeps its evidence."""
    from repository_intelligence.explainer.reachability import (
        compute_reachable_files,
        compute_unreachable_entry_points,
    )

    repo_dir = tmp_path / "invoked-wf"
    _write_langgraph_agent(repo_dir)
    (repo_dir / "main.py").write_text(
        "from agent.graph import app\n\n"
        "def main() -> None:\n"
        "    app.invoke({'q': 'hi'})\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (
        ingestion,
        analysis,
        file_graph,
        call_graph,
        call_sites,
        report,
    ) = _analyze_with_graphs(repo_dir, "octocat__invoked-wf", tmp_path)

    reachable = compute_reachable_files(
        call_graph, report, file_graph=file_graph, call_sites=call_sites
    )
    unreachable = compute_unreachable_entry_points(report, reachable)
    assert not any(
        key.startswith("agent/graph.py:") for key in unreachable or ()
    )

    guide = "This app is built with LangGraph.\n"
    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        call_sites=call_sites,
        entry_report=report,
        file_graph=file_graph,
    )
    assert "langgraph" not in unverified
    assert "*(unverified)*" not in validated


def test_compiled_langgraph_workflow_never_called_by_app_is_unverified(
    tmp_path: Path,
) -> None:
    """A compiled StateGraph that no app entry invokes must not self-verify."""
    repo_dir = tmp_path / "compiled-dead-graph"
    (repo_dir / "graph").mkdir(parents=True)
    (repo_dir / "graph" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "graph" / "workflow.py").write_text(
        "from langgraph.graph import StateGraph, END\n\n"
        "def step(state: dict) -> dict:\n"
        "    return state\n\n"
        "builder = StateGraph(dict)\n"
        "builder.add_node('step', step)\n"
        "builder.set_entry_point('step')\n"
        "builder.add_edge('step', END)\n"
        "graph = builder.compile()\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text(
        "from fastapi import FastAPI\n\n"
        "app = FastAPI()\n\n"
        "@app.get('/ask')\n"
        "def ask() -> dict:\n"
        "    return {'answer': 'hi'}\n",
        encoding="utf-8",
    )
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__compiled-dead-graph", tmp_path
    )
    guide = (
        "## How does it work?\n"
        "The app runs a FastAPI service backed by LangGraph.\n"
    )

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert "langgraph" in unverified
    assert "fastapi" not in unverified
    assert "LangGraph *(unverified)*" in validated


def test_disabled_component_flagged_outside_limitations_only() -> None:
    from repository_intelligence.explainer.validation import (
        validate_guide_disabled_claims,
    )

    guide = (
        "## How does it work?\n"
        "Search results are refined by the CrossEncoder reranker for precision.\n\n"
        "## Limitations and unfinished parts\n"
        "The CrossEncoder reranker is currently disabled and falls back to simple scoring.\n"
    )
    signals = (
        "retrieval/reranker.py:26 — self.model = None  # Disabled CrossEncoder due to numpy error",
    )

    validated, flagged = validate_guide_disabled_claims(
        guide, placeholder_signals=signals
    )

    assert "crossencoder" in flagged
    head, tail = validated.split("## Limitations")
    assert "*(unverified)*" in head
    assert "*(unverified)*" not in tail


def test_qualified_disabled_mention_not_double_marked() -> None:
    from repository_intelligence.explainer.validation import (
        validate_guide_disabled_claims,
    )

    guide = (
        "## How does it work?\n"
        "The CrossEncoder reranker is disabled in this version and uses a simple fallback.\n\n"
        "## Limitations and unfinished parts\n"
        "PDF parsing is currently a placeholder.\n"
    )
    signals = (
        "retrieval/reranker.py:26 — self.model = None  # Disabled CrossEncoder",
        "ingestion/parser.py:58 — # Placeholder: Extract text from PDF",
    )

    validated, flagged = validate_guide_disabled_claims(
        guide, placeholder_signals=signals
    )

    assert flagged == ()
    assert "*(unverified)*" not in validated


def test_placeholder_pdf_parser_flagged_when_claimed_working() -> None:
    from repository_intelligence.explainer.validation import (
        validate_guide_disabled_claims,
    )

    guide = (
        "## How does it work?\n"
        "The PDF parser extracts tables and layouts from uploaded files.\n\n"
        "## Limitations and unfinished parts\n"
        "Some advanced features are unfinished.\n"
    )
    signals = (
        "ingestion/parser.py:58 — # Placeholder: pdf parser extract text from PDF",
    )

    validated, flagged = validate_guide_disabled_claims(
        guide, placeholder_signals=signals
    )

    assert "pdf parser" in flagged
    assert "PDF parser *(unverified)*" in validated


def test_due_to_reason_in_disabled_signal_does_not_flag_dependency() -> None:
    from repository_intelligence.explainer.validation import (
        validate_guide_disabled_claims,
    )

    guide = (
        "## Technologies and why they are used\n"
        "- **NumPy** supports numerical operations for embeddings.\n\n"
        "## Limitations and unfinished parts\n"
        "The CrossEncoder reranker is disabled due to a NumPy error.\n"
    )
    signals = (
        "retrieval/reranker.py:26 — self.model = None  # Disabled CrossEncoder due to numpy array comparison error",
    )

    validated, flagged = validate_guide_disabled_claims(
        guide, placeholder_signals=signals
    )

    assert "numpy" not in flagged
    assert "NumPy *(unverified)*" not in validated


def test_unicode_hyphen_in_sentence_transformers_not_split(tmp_path: Path) -> None:
    repo_dir = tmp_path / "st-app"
    repo_dir.mkdir()
    (repo_dir / "app.py").write_text(
        "from sentence_transformers import SentenceTransformer\n\n"
        "def main() -> None:\n"
        "    SentenceTransformer('all-MiniLM-L6-v2')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__st-app", tmp_path
    )
    guide = (
        "## Technologies and why they are used\n"
        "- **Sentence\u2011Transformers** creates embeddings from text.\n"
    )

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert "transformers" not in unverified
    assert "*(unverified)*" not in validated


def test_unreachable_tech_in_limitations_not_double_marked(tmp_path: Path) -> None:
    repo_dir = _repo_with_dead_langgraph(tmp_path / "lim")
    ingestion, analysis, call_graph, report = _analyze(
        repo_dir, "octocat__lim", tmp_path
    )
    guide = (
        "## What is this project?\n"
        "A simple CLI script.\n\n"
        "## Limitations and unfinished parts\n"
        "A LangGraph workflow exists in the repository but is never called.\n"
    )

    validated, unverified = validate_guide_technologies(
        guide,
        repo_result=ingestion,
        analysis=analysis,
        call_graph=call_graph,
        entry_report=report,
    )

    assert "langgraph" not in unverified
    assert "*(unverified)*" not in validated


def test_disabled_terms_flag_unqualified_feature_claim() -> None:
    """A stubbed feature described as working is marked unverified."""
    from repository_intelligence.explainer.validation import (
        validate_guide_disabled_claims,
    )

    guide = (
        "## What is this project?\n"
        "It scores answers by running an evaluation over them.\n\n"
        "## Limitations and unfinished parts\n"
        "None detected.\n"
    )

    validated, flagged = validate_guide_disabled_claims(
        guide, disabled_terms=("evaluation",)
    )

    assert "evaluation" in flagged
    assert "evaluation *(unverified)*" in validated


def test_disabled_terms_match_inflections() -> None:
    """Stem matching covers evaluating/parsing without new terms."""
    from repository_intelligence.explainer.validation import (
        validate_guide_disabled_claims,
    )

    guide = (
        "## How does it work?\n"
        "The system is evaluating answers and parsing uploaded PDFs.\n\n"
        "## Limitations and unfinished parts\n"
        "None detected.\n"
    )

    validated, flagged = validate_guide_disabled_claims(
        guide, disabled_terms=("evaluation", "parse")
    )

    assert "evaluation" in flagged
    assert "parse" in flagged
    assert validated.count("*(unverified)*") == 2


def test_disabled_terms_respect_honesty_qualifiers() -> None:
    """A sentence that already admits the stub is not marked."""
    from repository_intelligence.explainer.validation import (
        validate_guide_disabled_claims,
    )

    guide = (
        "## How does it work?\n"
        "The evaluation step is currently a placeholder returning dummy "
        "scores.\n\n"
        "## Limitations and unfinished parts\n"
        "None detected.\n"
    )

    validated, flagged = validate_guide_disabled_claims(
        guide, disabled_terms=("evaluation",)
    )

    assert flagged == ()
    assert "*(unverified)*" not in validated


def test_disabled_terms_do_not_flag_working_features() -> None:
    """Unrelated working features are untouched by disabled terms."""
    from repository_intelligence.explainer.validation import (
        validate_guide_disabled_claims,
    )

    guide = (
        "## How does it work?\n"
        "The assistant answers questions using retrieved context.\n\n"
        "## Limitations and unfinished parts\n"
        "None detected.\n"
    )

    validated, flagged = validate_guide_disabled_claims(
        guide, disabled_terms=("evaluation", "parse", "rerank")
    )

    assert flagged == ()
    assert validated == guide


def test_disabled_terms_do_not_match_inside_other_words() -> None:
    """Stem matching must not fire on unrelated vocabulary."""
    from repository_intelligence.explainer.validation import (
        validate_guide_disabled_claims,
    )

    guide = (
        "## How does it work?\n"
        "Documents are separated and comparative results are prepared.\n\n"
        "## Limitations and unfinished parts\n"
        "None detected.\n"
    )

    validated, flagged = validate_guide_disabled_claims(
        guide, disabled_terms=("parse",)
    )

    assert flagged == ()
    assert "*(unverified)*" not in validated


def test_guide_structure_problems_accepts_canonical_guide() -> None:
    from repository_intelligence.explainer.validation import (
        guide_structure_problems,
    )

    guide = (
        "## What is this project?\nA demo app.\n\n"
        "## Who uses it and what can they do?\nDevelopers.\n\n"
        "## How does it work?\nIt processes requests.\n\n"
        "## Technologies and why they are used\nPython.\n\n"
        "## Limitations and unfinished parts\nNone detected.\n"
    )

    assert guide_structure_problems(guide) == ()


def test_guide_structure_problems_rejects_missing_and_placeholder() -> None:
    from repository_intelligence.explainer.validation import (
        guide_structure_problems,
    )

    missing = "## What is this project?\nA demo app.\n"
    problems = guide_structure_problems(missing)
    assert len(problems) == 4
    assert any("Who uses it" in p for p in problems)

    placeholder = (
        "## What is this project?\nA demo app.\n\n"
        "## Who uses it and what can they do?\nTBD\n\n"
        "## How does it work?\nIt works.\n\n"
        "## Technologies and why they are used\nPython.\n\n"
        "## Limitations and unfinished parts\n1.\n"
    )
    problems = guide_structure_problems(placeholder)
    assert any("Who uses it" in p for p in problems)
    assert any("Limitations" in p for p in problems)


def test_guide_structure_problems_rejects_legacy_numbered_layout() -> None:
    from repository_intelligence.explainer.validation import (
        guide_structure_problems,
    )

    legacy = (
        "## 1. What This Project Does\nOld.\n"
        "## 2. Main Features\nOld.\n"
        "## 3. Technology Stack\nOld.\n"
        "## 4. Important Folders & Files\nOld.\n"
        "## 5. How It Works\nOld.\n"
        "## 6. Where To Start Reading\nOld.\n"
        "## 7. Recommended Reading Order\nOld.\n"
    )

    problems = guide_structure_problems(legacy)
    assert len(problems) == 5


def test_disabled_terms_do_not_match_similar_unrelated_words() -> None:
    """``sparse``/``compares`` must not match a ``parse`` feature term."""
    from repository_intelligence.explainer.validation import (
        validate_guide_disabled_claims,
    )

    guide = (
        "## How does it work?\n"
        "The sparse index compares passages for relevance.\n\n"
        "## Limitations and unfinished parts\n"
        "None detected.\n"
    )

    validated, flagged = validate_guide_disabled_claims(
        guide, disabled_terms=("parse",)
    )

    assert flagged == ()
    assert "*(unverified)*" not in validated


def test_compute_reachable_functions_distinguishes_sibling_functions(
    tmp_path: Path,
) -> None:
    """A reachable file does not make every function inside it active.

    Mirrors the RAGPipeline.query case: ``run`` is called by the app entry
    point while ``query`` in the same file is never invoked — function-level
    reachability must mark only ``run``.
    """
    from repository_intelligence.explainer.reachability import (
        compute_reachable_functions,
    )

    repo_dir = tmp_path / "fn-reach"
    repo_dir.mkdir()
    (repo_dir / "pipeline.py").write_text(
        "def run() -> str:\n"
        "    return 'ok'\n\n"
        "def query() -> str:\n"
        "    return 'never called'\n",
        encoding="utf-8",
    )
    (repo_dir / "main.py").write_text(
        "from pipeline import run\n\n"
        "def main() -> None:\n"
        "    run()\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (
        _ingestion,
        _analysis,
        file_graph,
        call_graph,
        call_sites,
        report,
    ) = _analyze_with_graphs(repo_dir, "octocat__fn-reach", tmp_path)

    funcs = compute_reachable_functions(
        call_graph, report, file_graph=file_graph, call_sites=call_sites
    )
    assert funcs is not None
    assert ("pipeline.py", "run") in funcs
    assert ("pipeline.py", "query") not in funcs
    assert ("main.py", "main") in funcs


def test_function_called_only_from_unreachable_code_stays_unreachable(
    tmp_path: Path,
) -> None:
    """Generation invoked only through dead nodes is not active evidence."""
    from repository_intelligence.explainer.reachability import (
        compute_reachable_functions,
    )

    repo_dir = tmp_path / "dead-caller"
    repo_dir.mkdir()
    (repo_dir / "nodes.py").write_text(
        "from generation import generate\n\n"
        "def generation_node(state):\n"
        "    return generate(state)\n",
        encoding="utf-8",
    )
    (repo_dir / "generation.py").write_text(
        "def generate(state):\n"
        "    return {'out': state}\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text(
        "def handler() -> dict:\n"
        "    return {'ok': True}\n\n"
        "def main() -> None:\n"
        "    handler()\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (
        _ingestion,
        _analysis,
        file_graph,
        call_graph,
        call_sites,
        report,
    ) = _analyze_with_graphs(repo_dir, "octocat__dead-caller", tmp_path)

    funcs = compute_reachable_functions(
        call_graph, report, file_graph=file_graph, call_sites=call_sites
    )
    assert funcs is not None
    # generation.py is only reached through the never-called nodes.py.
    assert not any(fp == "generation.py" for fp, _ in funcs)
    assert ("nodes.py", "generation_node") not in funcs


def test_invoked_langgraph_node_functions_are_reachable(
    tmp_path: Path,
) -> None:
    """Framework-invoked node functions of an ACTIVE workflow count."""
    from repository_intelligence.explainer.reachability import (
        compute_reachable_functions,
    )

    repo_dir = tmp_path / "invoked-wf-fns"
    _write_langgraph_agent(repo_dir)
    (repo_dir / "main.py").write_text(
        "from agent.graph import app\n\n"
        "def main() -> None:\n"
        "    app.invoke({'q': 'hi'})\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (
        _ingestion,
        _analysis,
        file_graph,
        call_graph,
        call_sites,
        report,
    ) = _analyze_with_graphs(repo_dir, "octocat__invoked-wf-fns", tmp_path)

    funcs = compute_reachable_functions(
        call_graph, report, file_graph=file_graph, call_sites=call_sites
    )
    assert funcs is not None
    assert ("agent/graph.py", "step") in funcs
