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
)

CATEGORIES = ("overview", "files", "entry_points", "symbols", "dependencies", "flow", "honesty")
