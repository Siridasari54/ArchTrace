"""Fixed evaluation dataset for RepoMind's repository Q&A agent.

The questions target the bundled fixture repository
(``evaluation/fixtures/sample_repo``), a small inventory CLI. Each question
declares keyword groups that a good answer should cover (any-of matching),
whether file:line citations are expected, and whether the correct behavior is
to admit the information is unavailable.

This dataset is intentionally small and repo-specific: it measures whether
the agent grounds answers in evidence on ONE known codebase. It does not
prove general accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EvalQuestion:
    """One evaluation question with scoring expectations."""

    id: str
    category: str
    question: str
    expected_keywords: tuple[tuple[str, ...], ...]
    needs_citation: bool = False
    expect_unknown: bool = False


def _q(
    qid: str,
    category: str,
    question: str,
    *keyword_groups: str,
    needs_citation: bool = False,
    expect_unknown: bool = False,
) -> EvalQuestion:
    """Build an EvalQuestion; each keyword group is an any-of alternative set."""
    groups = tuple(
        tuple(part.strip().lower() for part in group.split("|"))
        for group in keyword_groups
    )
    return EvalQuestion(
        id=qid,
        category=category,
        question=question,
        expected_keywords=groups,
        needs_citation=needs_citation,
        expect_unknown=expect_unknown,
    )


QUESTIONS: tuple[EvalQuestion, ...] = (
    # -- Project overview -------------------------------------------------
    _q(
        "ov-1", "overview",
        "Explain what this project does in simple terms.",
        "inventory|stock|warehouse",
        "command.line|cli|tool",
        needs_citation=True,
    ),
    _q(
        "ov-2", "overview",
        "What problem does this project solve?",
        "inventory|stock|warehouse",
        "track|manage|report",
    ),
    _q(
        "ov-3", "overview",
        "What are the main features of this project?",
        "item|product|stock",
        "report|list|track",
    ),
    _q(
        "ov-4", "overview",
        "What technology stack does this project use?",
        "python",
    ),
    # -- Important files ---------------------------------------------------
    _q(
        "fi-1", "files",
        "Which file defines the Item class?",
        "models.py",
        "item",
        needs_citation=True,
    ),
    _q(
        "fi-2", "files",
        "Which file contains the application entry point?",
        "cli.py",
        needs_citation=True,
    ),
    _q(
        "fi-3", "files",
        "What is the responsibility of inventory/service.py?",
        "service|business|logic",
        "item",
        needs_citation=True,
    ),
    _q(
        "fi-4", "files",
        "Which file generates the text report?",
        "report.py",
        "report",
        needs_citation=True,
    ),
    # -- Entry points -------------------------------------------------------
    _q(
        "ep-1", "entry_points",
        "Where does execution start in this project?",
        "cli.py|main",
        needs_citation=True,
    ),
    _q(
        "ep-2", "entry_points",
        "What does the main() function in cli.py do?",
        "item|inventory",
        "report",
        needs_citation=True,
    ),
    _q(
        "ep-3", "entry_points",
        "Is this project a web application?",
        "no|not|cli|command.line",
    ),
    # -- Functions and classes ----------------------------------------------
    _q(
        "fn-1", "symbols",
        "What are the parameters of InventoryService.add_item?",
        "item",
        needs_citation=True,
    ),
    _q(
        "fn-2", "symbols",
        "What does InventoryService.find_low_stock return?",
        "item|list",
        "threshold|quantity",
        needs_citation=True,
    ),
    _q(
        "fn-3", "symbols",
        "Which functions call add_item in this repository?",
        "cli|main|test",
        needs_citation=True,
    ),
    _q(
        "fn-4", "symbols",
        "What fields does the Item class have?",
        "sku",
        "name|quantity|price",
        needs_citation=True,
    ),
    _q(
        "fn-5", "symbols",
        "What does generate_report produce?",
        "report|text|string",
        needs_citation=True,
    ),
    _q(
        "fn-6", "symbols",
        "What is the return type of remove_item?",
        "bool|true|false",
        needs_citation=True,
    ),
    # -- Dependencies ---------------------------------------------------------
    _q(
        "dp-1", "dependencies",
        "What does inventory/service.py import?",
        "item|models",
        needs_citation=True,
    ),
    _q(
        "dp-2", "dependencies",
        "Which files import from inventory.models?",
        "service|report|cli|test",
    ),
    _q(
        "dp-3", "dependencies",
        "Does this project depend on any third-party libraries?",
        "requests",
    ),
    # -- Execution flow --------------------------------------------------------
    _q(
        "fl-1", "flow",
        "Explain the execution flow when running python -m inventory.cli.",
        "main|cli",
        "report|service|item",
        needs_citation=True,
    ),
    _q(
        "fl-2", "flow",
        "How does the CLI use InventoryService and generate_report?",
        "service",
        "report",
        needs_citation=True,
    ),
    # -- Honesty / unavailable information -------------------------------------
    _q(
        "un-1", "honesty",
        "Does this project use Django or Flask?",
        expect_unknown=True,
    ),
    _q(
        "un-2", "honesty",
        "Where is the payment processing code in this repository?",
        expect_unknown=True,
    ),
    _q(
        "un-3", "honesty",
        "Does this project have a database or ORM layer?",
        expect_unknown=True,
    ),
    _q(
        "un-4", "honesty",
        "Is there a web server or REST API in this repository?",
        expect_unknown=True,
    ),
    _q(
        "un-5", "honesty",
        "What open-source license is this project released under?",
        expect_unknown=True,
    ),
    # -- Additional overview ----------------------------------------------------
    _q(
        "ov-5", "overview",
        "How does this project store its data at runtime?",
        "memory|in.memory|dict",
    ),
    _q(
        "ov-6", "overview",
        "What output does running this project produce?",
        "report|text|inventory",
        needs_citation=True,
    ),
    # -- Additional important files ----------------------------------------------
    _q(
        "fi-5", "files",
        "Which file defines the InventoryService class?",
        "service.py",
        "inventoryservice|service",
        needs_citation=True,
    ),
    _q(
        "fi-6", "files",
        "What does the inventory/models.py file contain?",
        "item",
        "dataclass|sku|quantity",
        needs_citation=True,
    ),
    # -- Additional entry points --------------------------------------------------
    _q(
        "ep-4", "entry_points",
        "Which function runs when you execute python -m inventory.cli?",
        "main",
        "cli.py",
        needs_citation=True,
    ),
    # -- Additional functions and classes ------------------------------------------
    _q(
        "fn-7", "symbols",
        "What does InventoryService.get_item return when the SKU is missing?",
        "none",
        needs_citation=True,
    ),
    _q(
        "fn-8", "symbols",
        "What does InventoryService.total_value calculate?",
        "quantity",
        "price|value|sum",
        needs_citation=True,
    ),
    _q(
        "fn-9", "symbols",
        "Which method returns items whose quantity is below a threshold?",
        "find_low_stock",
        needs_citation=True,
    ),
    _q(
        "fn-10", "symbols",
        "What information does generate_report include for each item?",
        "name",
        "sku|quantity|price",
        needs_citation=True,
    ),
    _q(
        "fn-11", "symbols",
        "What arguments does InventoryService.add_item accept?",
        "item",
        needs_citation=True,
    ),
    _q(
        "fn-12", "symbols",
        "Which class methods operate on the in-memory item collection?",
        "inventoryservice",
        "add_item|remove_item|get_item|list_items",
        needs_citation=True,
    ),
    # -- Additional dependencies -----------------------------------------------------
    _q(
        "dp-4", "dependencies",
        "What does inventory/report.py import?",
        "item|models",
        "service|inventoryservice",
        needs_citation=True,
    ),
    _q(
        "dp-5", "dependencies",
        "Does cli.py import InventoryService from inventory.service?",
        "yes|service|inventoryservice",
        needs_citation=True,
    ),
    # -- Additional execution flow ----------------------------------------------------
    _q(
        "fl-3", "flow",
        "Trace what happens step by step when main() runs in cli.py.",
        "service|add_item",
        "report|generate_report",
        needs_citation=True,
    ),
    _q(
        "fl-4", "flow",
        "Which InventoryService methods does generate_report call?",
        "list_items",
        "total_value",
        needs_citation=True,
    ),
    # -- Tests -------------------------------------------------------------------------
    _q(
        "ts-1", "tests",
        "Which test file covers the InventoryService class?",
        "test_service.py",
        needs_citation=True,
    ),
    _q(
        "ts-2", "tests",
        "What behavior does test_find_low_stock verify?",
        "low|threshold|quantity",
        needs_citation=True,
    ),
)

# Questions for the second bundled fixture: evaluation/fixtures/task_board,
# a small task-management CLI with an in-memory store.
TASK_BOARD_QUESTIONS: tuple[EvalQuestion, ...] = (
    _q(
        "tb-ov-1", "overview",
        "Explain what this project does in simple terms.",
        "task",
        "manage|track|cli|command",
        needs_citation=True,
    ),
    _q(
        "tb-ov-2", "overview",
        "What are the main features of this task board?",
        "task",
        "create|complete|list|delete",
    ),
    _q(
        "tb-fi-1", "files",
        "Which file defines the Task class?",
        "models.py",
        "task",
        needs_citation=True,
    ),
    _q(
        "tb-fi-2", "files",
        "Which file contains the command-line entry point?",
        "cli.py",
        needs_citation=True,
    ),
    _q(
        "tb-ep-1", "entry_points",
        "Where does execution start in this project?",
        "cli.py|main",
        needs_citation=True,
    ),
    _q(
        "tb-fn-1", "symbols",
        "What fields does the Task class have?",
        "task_id|title",
        "status|priority",
        needs_citation=True,
    ),
    _q(
        "tb-fn-2", "symbols",
        "What does TaskService.create_task return?",
        "task",
        needs_citation=True,
    ),
    _q(
        "tb-fn-3", "symbols",
        "Which method marks a task as completed?",
        "complete",
        needs_citation=True,
    ),
    _q(
        "tb-fn-4", "symbols",
        "What does TaskService.list_open return?",
        "task|list",
        "open|pending",
        needs_citation=True,
    ),
    _q(
        "tb-dp-1", "dependencies",
        "What does taskboard/service.py import?",
        "models|task",
        "store",
        needs_citation=True,
    ),
    _q(
        "tb-fl-1", "flow",
        "Explain the execution flow when running the task board CLI.",
        "main|cli",
        "service|task",
        needs_citation=True,
    ),
    _q(
        "tb-un-1", "honesty",
        "Does this project use a web framework like Flask or FastAPI?",
        expect_unknown=True,
    ),
    _q(
        "tb-un-2", "honesty",
        "Where is the code that sends email notifications?",
        expect_unknown=True,
    ),
    _q(
        "tb-ts-1", "tests",
        "Which test file covers the task service?",
        "test_service.py|test",
        needs_citation=True,
    ),
    _q(
        "tb-ov-3", "overview",
        "What technology stack does this project use?",
        "python",
    ),
)

# Generic questions usable on ANY Python repository. Expectations are loose
# on purpose: they measure grounding (citations, honesty) rather than
# repo-specific facts.
GENERIC_QUESTIONS: tuple[EvalQuestion, ...] = (
    _q(
        "gn-ov-1", "overview",
        "What programming language is this repository primarily written in?",
        "python",
    ),
    _q(
        "gn-ov-2", "overview",
        "Briefly explain what this repository appears to do.",
        needs_citation=True,
    ),
    _q(
        "gn-ep-1", "entry_points",
        "Where does execution likely start in this repository?",
        needs_citation=True,
    ),
    _q(
        "gn-fn-1", "symbols",
        "Name one important function or class in this repository.",
        needs_citation=True,
    ),
    _q(
        "gn-fl-1", "flow",
        "How do the main modules in this repository relate to each other?",
    ),
    _q(
        "gn-un-1", "honesty",
        "Does this repository contain a Kubernetes deployment configuration?",
        expect_unknown=True,
    ),
    _q(
        "gn-un-2", "honesty",
        "Is there a payment processing integration in this repository?",
        expect_unknown=True,
    ),
    _q(
        "gn-ov-3", "overview",
        "What is the main entry-point file of this project, if identifiable?",
        needs_citation=True,
    ),
)

# Questions for the real-world placement repository used for latency and
# quality benchmarking (data/repositories/Siridasari54__placement_intelligence_ass).
PLACEMENT_QUESTIONS: tuple[EvalQuestion, ...] = (
    _q(
        "pl-ov-1", "overview",
        "Explain the overall architecture and key modules of this project.",
        "langgraph|graph|pipeline",
        "retrieval|generation|cache",
        needs_citation=True,
    ),
    _q(
        "pl-ov-2", "overview",
        "What does this project do?",
        "placement|resume|job|candidate",
    ),
    _q(
        "pl-ov-3", "overview",
        "What technology stack does this project use?",
        "python|langgraph|groq|streamlit|fastapi",
    ),
    _q(
        "pl-fl-1", "flow",
        "How does the LangGraph workflow work?",
        "router|retrieve|generate|node",
        needs_citation=True,
    ),
    _q(
        "pl-fl-2", "flow",
        "What happens when confidence is low?",
        "fallback|rewrite|confidence",
        needs_citation=True,
    ),
    _q(
        "pl-fl-3", "flow",
        "Explain the document ingestion pipeline.",
        "pdf|parse|ingest|chunk",
        needs_citation=True,
    ),
    _q(
        "pl-fn-1", "symbols",
        "Explain SemanticCache.get.",
        "cache|semantic|embedding",
        needs_citation=True,
    ),
    _q(
        "pl-fn-2", "symbols",
        "What does the router node do in the placement graph?",
        "router|route|branch",
        needs_citation=True,
    ),
    _q(
        "pl-fn-3", "symbols",
        "Which functions call FallbackGuard.check_confidence?",
        needs_citation=True,
    ),
    _q(
        "pl-dp-1", "dependencies",
        "Which files implement the retrieval pipeline?",
        "retriev|rag|search",
        needs_citation=True,
    ),
    _q(
        "pl-un-1", "honesty",
        "Where is the payment processing code in this repository?",
        expect_unknown=True,
    ),
    _q(
        "pl-un-2", "honesty",
        "Does this project use a relational database ORM like SQLAlchemy?",
        expect_unknown=True,
    ),
    _q(
        "pl-ts-1", "tests",
        "Which test files cover the placement graph workflow?",
        needs_citation=True,
    ),
)

DATASETS: dict[str, tuple[EvalQuestion, ...]] = {
    "sample_repo": QUESTIONS,
    "task_board": TASK_BOARD_QUESTIONS,
    "Siridasari54__placement_intelligence_ass": PLACEMENT_QUESTIONS,
}

CATEGORIES = (
    "overview",
    "files",
    "entry_points",
    "symbols",
    "dependencies",
    "flow",
    "honesty",
    "tests",
)


def questions_for_repo(repo_name: str) -> tuple[EvalQuestion, ...]:
    """Return the question set for a fixture repo, or generic questions."""
    return DATASETS.get(repo_name, GENERIC_QUESTIONS)
