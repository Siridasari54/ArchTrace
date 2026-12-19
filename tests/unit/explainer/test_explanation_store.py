"""Tests for the SQLite explanation store."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.storage.explanation_store import (
    SQLiteExplanationStore,
)


def test_save_and_get_roundtrip(tmp_path: Path) -> None:
    store = SQLiteExplanationStore(tmp_path / "expl.db")
    store.save("octocat__app", "fp1", "## Overview\nHello")

    assert store.get("octocat__app", "fp1") == "## Overview\nHello"


def test_get_returns_none_on_fingerprint_mismatch(tmp_path: Path) -> None:
    store = SQLiteExplanationStore(tmp_path / "expl.db")
    store.save("octocat__app", "fp1", "markdown")

    assert store.get("octocat__app", "fp2") is None
    assert store.get("other__repo", "fp1") is None


def test_save_replaces_existing_entry(tmp_path: Path) -> None:
    store = SQLiteExplanationStore(tmp_path / "expl.db")
    store.save("octocat__app", "fp1", "old")
    store.save("octocat__app", "fp2", "new")

    assert store.get("octocat__app", "fp1") is None
    assert store.get("octocat__app", "fp2") == "new"


def test_kinds_are_cached_independently(tmp_path: Path) -> None:
    store = SQLiteExplanationStore(tmp_path / "expl.db")
    store.save("octocat__app", "fp1", "overview text")
    store.save("octocat__app", "fp1", "guide text", kind="onboarding")

    assert store.get("octocat__app", "fp1") == "overview text"
    assert store.get("octocat__app", "fp1", kind="onboarding") == "guide text"
    assert store.get("octocat__app", "fp1", kind="other") is None


def test_legacy_schema_is_migrated(tmp_path: Path) -> None:
    """A pre-kind table (slug PRIMARY KEY) is migrated preserving rows."""
    import sqlite3

    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE project_explanations ("
            "slug TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, "
            "markdown TEXT NOT NULL, generated_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO project_explanations VALUES ('octocat__app', 'fp1', 'old md', 'now')"
        )

    store = SQLiteExplanationStore(db_path)

    assert store.get("octocat__app", "fp1") == "old md"
    store.save("octocat__app", "fp2", "guide", kind="onboarding")
    assert store.get("octocat__app", "fp2", kind="onboarding") == "guide"
