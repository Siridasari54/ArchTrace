"""Tests for the fixed evaluation dataset."""

from __future__ import annotations

from evaluation.dataset import (
    CATEGORIES,
    DATASETS,
    GENERIC_QUESTIONS,
    QUESTIONS,
    TASK_BOARD_QUESTIONS,
    questions_for_repo,
)


def test_dataset_has_target_size() -> None:
    assert len(QUESTIONS) >= 40


def test_question_ids_are_unique() -> None:
    ids = [q.id for q in QUESTIONS]
    assert len(ids) == len(set(ids))


def test_categories_are_known() -> None:
    for question in QUESTIONS:
        assert question.category in CATEGORIES


def test_keyword_groups_are_non_empty() -> None:
    for question in QUESTIONS:
        if question.expect_unknown:
            continue
        assert question.expected_keywords, question.id
        for group in question.expected_keywords:
            assert all(keyword.strip() for keyword in group)


def test_honesty_questions_expect_unknown() -> None:
    honesty = [q for q in QUESTIONS if q.category == "honesty"]
    assert honesty
    assert all(q.expect_unknown for q in honesty)


def test_all_datasets_have_unique_ids_and_known_categories() -> None:
    for name, questions in DATASETS.items():
        ids = [q.id for q in questions]
        assert len(ids) == len(set(ids)), name
        for question in questions:
            assert question.category in CATEGORIES, (name, question.id)


def test_questions_for_repo_selects_dataset() -> None:
    assert questions_for_repo("sample_repo") is QUESTIONS
    assert questions_for_repo("task_board") is TASK_BOARD_QUESTIONS
    assert questions_for_repo("some-other-repo") is GENERIC_QUESTIONS
