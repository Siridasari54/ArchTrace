"""Unit tests for PythonASTParser."""

from __future__ import annotations

from repository_intelligence.analysis.ast_parser import PythonASTParser


class TestPythonASTParser:
    """Verify AST extraction of functions, classes, methods, imports, and edge cases."""

    def test_extracts_functions_parameters_returns_and_line_numbers(self) -> None:
        source = (
            "def greet(name: str, excited: bool = False) -> str:\n"
            "    if excited:\n"
            "        return f'Hello, {name}!'\n"
            "    return f'Hello, {name}'\n"
            "\n"
            "async def fetch_items(limit: int, *args: str, verbose: bool = True, **kwargs: int) -> list:\n"
            "    def inner_helper():\n"
            "        return 'nested'\n"
            "    return [limit]\n"
        )
        parser = PythonASTParser()
        result = parser.parse_source(source, file_path="services/greeter.py")

        assert not result.is_empty
        assert result.syntax_error is None
        assert [fn.name for fn in result.functions] == [
            "greet",
            "fetch_items",
            "inner_helper",
        ]

        greet = result.functions[0]
        assert greet.file_path == "services/greeter.py"
        assert greet.start_line == 1
        assert greet.end_line == 4
        assert greet.parameters == ("name: str", "excited: bool = False")
        assert greet.return_annotation == "str"
        assert greet.return_expressions == ("f'Hello, {name}!'", "f'Hello, {name}'")
        assert greet.is_async is False
        assert greet.class_name is None

        fetch = result.functions[1]
        assert fetch.is_async is True
        assert fetch.start_line == 6
        assert fetch.end_line == 9
        assert fetch.parameters == (
            "limit: int",
            "*args: str",
            "verbose: bool = True",
            "**kwargs: int",
        )
        assert fetch.return_annotation == "list"
        # Must not leak inner_helper's return into fetch_items
        assert fetch.return_expressions == ("[limit]",)

        inner = result.functions[2]
        assert inner.start_line == 7
        assert inner.end_line == 8
        assert inner.return_expressions == ("'nested'",)

    def test_extracts_classes_bases_methods_and_locations(self) -> None:
        source = (
            "class BaseService:\n"
            "    pass\n"
            "\n"
            "class AuthService(BaseService):\n"
            "    def __init__(self, secret: str) -> None:\n"
            "        self.secret = secret\n"
            "\n"
            "    async def verify(self, token: str) -> bool:\n"
            "        return token == self.secret\n"
        )
        parser = PythonASTParser()
        result = parser.parse_source(source, file_path="services/auth.py")

        assert len(result.functions) == 0
        assert len(result.classes) == 2

        base_cls, auth_cls = result.classes
        assert base_cls.name == "BaseService"
        assert base_cls.start_line == 1
        assert base_cls.end_line == 2
        assert base_cls.bases == ()
        assert base_cls.methods == ()

        assert auth_cls.name == "AuthService"
        assert auth_cls.file_path == "services/auth.py"
        assert auth_cls.start_line == 4
        assert auth_cls.end_line == 9
        assert auth_cls.bases == ("BaseService",)
        assert [m.name for m in auth_cls.methods] == ["__init__", "verify"]

        init_method, verify_method = auth_cls.methods
        assert init_method.class_name == "AuthService"
        assert init_method.parameters == ("self", "secret: str")
        assert init_method.return_annotation == "None"
        assert init_method.start_line == 5
        assert init_method.end_line == 6

        assert verify_method.is_async is True
        assert verify_method.return_annotation == "bool"
        assert verify_method.return_expressions == ("token == self.secret",)
        assert verify_method.start_line == 8
        assert verify_method.end_line == 9

    def test_extracts_imports_and_from_imports_with_aliases(self) -> None:
        source = (
            "import os\n"
            "import json as json_lib\n"
            "from pathlib import Path, PurePosixPath as Posix\n"
            "from .models import User\n"
            "from .. import config as cfg\n"
        )
        parser = PythonASTParser()
        result = parser.parse_source(source, file_path="pkg/loader.py")

        assert len(result.imports) == 6
        imports = result.imports

        assert imports[0].module == "os"
        assert imports[0].name is None
        assert imports[0].alias is None
        assert imports[0].is_from_import is False
        assert imports[0].start_line == 1

        assert imports[1].module == "json"
        assert imports[1].alias == "json_lib"
        assert imports[1].is_from_import is False
        assert imports[1].start_line == 2

        assert imports[2].module == "pathlib"
        assert imports[2].name == "Path"
        assert imports[2].alias is None
        assert imports[2].is_from_import is True
        assert imports[2].start_line == 3

        assert imports[3].module == "pathlib"
        assert imports[3].name == "PurePosixPath"
        assert imports[3].alias == "Posix"
        assert imports[3].is_from_import is True

        assert imports[4].module == ".models"
        assert imports[4].name == "User"
        assert imports[4].start_line == 4

        assert imports[5].module == ".."
        assert imports[5].name == "config"
        assert imports[5].alias == "cfg"
        assert imports[5].start_line == 5

    def test_handles_empty_and_whitespace_files_safely(self) -> None:
        parser = PythonASTParser()

        empty = parser.parse_source("", file_path="empty.py")
        whitespace = parser.parse_source("   \n\t\n", file_path="blank.py")

        assert empty.is_empty is True
        assert empty.syntax_error is None
        assert empty.functions == ()
        assert empty.classes == ()
        assert empty.imports == ()

        assert whitespace.is_empty is True
        assert whitespace.syntax_error is None

    def test_handles_syntax_errors_safely(self) -> None:
        bad_source = "def broken(:\n    return 1\n"
        parser = PythonASTParser()

        result = parser.parse_source(bad_source, file_path="broken.py")

        assert result.is_empty is False
        assert result.syntax_error is not None
        assert "SyntaxError" in result.syntax_error
        assert "line 1" in result.syntax_error
        assert result.functions == ()
        assert result.classes == ()
        assert result.imports == ()
