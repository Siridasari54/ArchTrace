# RepoMind — Repository Intelligence & Change Impact Analysis Agent

An agentic AI platform designed to help developers understand unfamiliar Python codebases, visualize internal dependencies and execution flows, investigate repositories with tool-using AI, and analyze the impact of code changes.

## Implemented Phases

- **Phase 1 — Repository Ingestion & Explorer**: Safe GitHub HTTPS URL validation, shallow cloning (`git clone --depth 1`), deterministic Python file collection, directory tree generation, and traversal-safe file reading.
- **Phase 2 — Code Intelligence**: Built-in `ast` parsing for functions, parameters, return annotations/expressions, classes, methods, and imports; SQLite metadata persistence (`sqlite3`); symbol search; and best-effort static AST reference finding.
- **Phase 3 — Dependency & Execution Flow**: Internal Python import resolution, directed file dependency and function call graphs (`NetworkX`), caller/callee inspection, cycle-safe multi-level execution flow tracing, and interactive `Plotly` visualizations.
- **Phase 4 — Agentic AI (Repository Q&A)**: Multi-step `LangGraph` investigation workflow powered by `Groq` (`langchain-groq`), `Pydantic` structured responses, scoped conversation memory, and 9 repository analysis tools (`search_symbol`, `find_references`, `get_file_content`, `get_function_details`, `get_callers`, `get_callees`, `get_dependencies`, `trace_execution_flow`, `read_documentation`).
- **Phase 5 — Change Impact Analysis**: Git diff detection (with graceful fallback and manual file/function/source comparison), AST changed-function detection, signature breaking-change & caller compatibility checks, direct/indirect impact classification, evidence-backed pytest recommendations, explainable rule-based risk scoring, and optional Groq impact explanations.
- **Phase 6 — Developer Dashboard & Reports**: Streamlit dashboard with repository overview, code statistics, Markdown report export (`st.download_button`), and navigation across all Phase 1–5 features.
- **Phase 7 — Basic Advanced Enhancements**: Git change-frequency hotspots from local history (`git log`, with bounded deepening of shallow clones), module-level architecture overview aggregated from the file dependency graph, lightweight SQLite analysis caching via content fingerprints, and an AI Project Explainer that generates a grounded Markdown overview of the connected repository.
- **Phase 8 — Repository Understanding UX**: AI Onboarding Guide (reading order + key functions, cached per repo fingerprint), framework-aware entry-point detection (Flask/FastAPI/Streamlit/Django/LangGraph, confirmed vs. best-effort), per-symbol AI code explanations for functions/methods/classes, `file_path:line` citations across AI outputs, a fixed 24-question agent evaluation suite (`python -m evaluation`), and a simplified 5-page dashboard (Dashboard, Project Architecture, Ask RepoMind, Change Impact Analysis, Reports) focused on plain-language explanations over raw metrics.

## Project Structure

```text
repository-intelligence-agent/
├── app.py                                      # RepoMind Streamlit entry point (routing + sidebar)
├── ui/                                         # Streamlit page modules (dashboard, explorer, analysis, etc.)
├── pyproject.toml                              # Project metadata and dependencies
├── .env.example                                # Environment variable template (GROQ_API_KEY)
├── src/repository_intelligence/
│   ├── __init__.py
│   ├── config/settings.py                      # Centralized ingestion, DB, and Groq settings
│   ├── core/
│   │   ├── exceptions.py                       # Domain and safety exceptions
│   │   └── models.py                           # Shared dataclasses (Phases 1-3)
│   ├── ingestion/                              # Phase 1: cloning, file collection, tree, safe reader
│   ├── analysis/                               # Phases 2-3: AST parser, references, graphs, entry points, Plotly
│   ├── storage/sqlite_store.py                 # Phase 2: SQLite metadata persistence & search
│   ├── agent/                                  # Phase 4: Groq LLM, LangGraph agent, tools, schemas
│   ├── impact/                                 # Phase 5: Git diff, signature diff, risk, test recs
│   ├── insights/                               # Phase 7: hotspots, architecture, Markdown reports
│   ├── explainer/                              # AI Project Explainer: evidence collection + Groq
│   ├── storage/                                # SQLite metadata, analysis cache, explanation cache
│   └── services/                               # Service orchestration layer across all phases
└── tests/
    ├── unit/                                   # Unit tests for ingestion, analysis, storage, agent, impact, explainer, evaluation
    └── integration/                            # Service integration tests & Streamlit AppTest suite
evaluation/                                     # Agent evaluation: fixed dataset, heuristic scorer, CLI runner
└── fixtures/sample_repo/                       # Tiny inventory CLI used as the evaluation target
```

## Installation & Environment Setup

1. Ensure **Python 3.11** (or `<3.13`) and **Git** are installed.
2. Create and activate the virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install the package and dependencies:

```powershell
python -m pip install -e ".[dev]"
```

4. Configure your Groq API key for **Phase 4 (Ask Your Codebase)** and optional **Phase 5 AI Explanations**:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your key:

```env
GROQ_API_KEY=your_groq_api_key_here
REPOMIND_GROQ_MODEL=openai/gpt-oss-120b
```

> Phases 1, 2, 3, and rule-based Phase 5 static change impact analysis all work offline without a Groq API key.

## Running the RepoMind Dashboard

From the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Or with `.venv` activated:

```powershell
streamlit run app.py
```

## Running Tests

Run the complete unit and integration test suite (uses mocked LLMs; requires no Groq API key or external GitHub network calls):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Agent Evaluation

RepoMind ships a small fixed evaluation suite that asks the Ask-Your-Codebase
agent 24 questions about the bundled `evaluation/fixtures/sample_repo` fixture
and scores answers heuristically (keyword coverage, `file:line` citation
validity, evidence support, and honesty on unanswerable questions).

```powershell
.\.venv\Scripts\python.exe -m evaluation                 # live run (needs GROQ_API_KEY)
.\.venv\Scripts\python.exe -m evaluation --limit 5       # subset
.\.venv\Scripts\python.exe -m evaluation --output report.md
```

> The scores measure grounding on ONE known codebase with heuristic checks —
> they indicate answer quality on this dataset, not universal accuracy.
