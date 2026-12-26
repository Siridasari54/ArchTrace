"""Unit tests for ReferenceFinder."""

from __future__ import annotations

from repository_intelligence.analysis.reference_finder import ReferenceFinder


class TestReferenceFinder:
    """Verify best-effort static AST reference detection."""

    def test_finds_calls_imports_base_classes_attributes_and_names(self) -> None:
        source = (
            "from models.user import User\n"
            "\n"
            "class Admin(User):\n"
            "    def promote(self, target: User) -> User:\n"
            "        return User()\n"
            "\n"
            "def make_user(factory):\n"
            "    return factory.User\n"
        )
        finder = ReferenceFinder()
        refs = finder.find_references_in_source(
            source,
            symbol_name="User",
            file_path="services/admin.py",
        )

        assert [(r.line_number, r.reference_kind) for r in refs] == [
            (1, "import"),
            (3, "base_class"),
            (4, "name"),
            (5, "call"),
            (8, "attribute"),
        ]
        assert refs[0].file_path == "services/admin.py"
        assert refs[0].context == "from models.user import User"
        assert refs[3].context == "return User()"

    def test_excludes_symbol_definition_header_but_finds_recursive_call(self) -> None:
        source = (
            "def factorial(n: int) -> int:\n"
            "    if n <= 1:\n"
            "        return 1\n"
            "    return n * factorial(n - 1)\n"
        )
        finder = ReferenceFinder()
        refs = finder.find_references_in_source(
            source,
            symbol_name="factorial",
            file_path="math_utils.py",
        )

        assert len(refs) == 1
        assert refs[0].line_number == 4
        assert refs[0].reference_kind == "call"

    def test_method_owner_filter_excludes_other_classes(self) -> None:
        source = (
            "class Alpha:\n"
            "    def save(self):\n"
            "        return self.save()\n"
            "\n"
            "class Beta:\n"
            "    def save(self):\n"
            "        return other.save()\n"
            "\n"
            "Alpha().save()\n"
        )
        finder = ReferenceFinder()
        refs = finder.find_references_in_source(
            source,
            symbol_name="save",
            class_name="Alpha",
            file_path="models.py",
        )

        assert [(r.line_number, r.reference_kind) for r in refs] == [
            (3, "call"),
            (9, "call"),
        ]

    def test_ignores_local_assignment_store_and_handles_invalid_files(self) -> None:
        finder = ReferenceFinder()

        store_only = "count = 0\n"
        assert (
            finder.find_references_in_source(
                store_only, symbol_name="count", file_path="a.py"
            )
            == []
        )
        assert (
            finder.find_references_in_source(
                "", symbol_name="count", file_path="empty.py"
            )
            == []
        )
        assert (
            finder.find_references_in_source(
                "def bad(:", symbol_name="bad", file_path="bad.py"
            )
            == []
        )
        assert (
            finder.find_references_in_source(
                "x = count()", symbol_name="   ", file_path="a.py"
            )
            == []
        )
