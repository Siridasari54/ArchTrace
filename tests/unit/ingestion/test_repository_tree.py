"""Unit tests for repository directory tree generation."""

from __future__ import annotations

from repository_intelligence.ingestion.repository_tree import RepositoryTreeGenerator


class TestRepositoryTreeGenerator:
    """Tests for deterministic structured and formatted repository trees."""

    def test_builds_nested_deterministic_tree(self) -> None:
        generator = RepositoryTreeGenerator()
        tree = generator.build_from_paths(
            "sample-project",
            [
                "tests/test_auth.py",
                "app.py",
                "services/auth.py",
                "models/user.py",
            ],
        )

        expected = "\n".join(
            [
                "sample-project/",
                "├── models/",
                "│   └── user.py",
                "├── services/",
                "│   └── auth.py",
                "├── tests/",
                "│   └── test_auth.py",
                "└── app.py",
            ]
        )
        assert tree.rendered == expected
        assert tree.root_name == "sample-project"
        assert tree.root.is_dir is True
        assert [child.name for child in tree.root.children] == [
            "models",
            "services",
            "tests",
            "app.py",
        ]

    def test_handles_empty_repository(self) -> None:
        generator = RepositoryTreeGenerator()
        tree = generator.build_from_paths("empty-repo", [])

        assert tree.rendered == "empty-repo/"
        assert tree.root.children == ()
