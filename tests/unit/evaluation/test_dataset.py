"""Tests for the fixed evaluation dataset."""

from __future__ import annotations

from evaluation.dataset import CATEGORIES, QUESTIONS


def test_dataset_has_target_size() -> None:
    assert 20 <= len(QUESTIONS) <= 30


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
