"""Unit tests for CallGraphBuilder and Plotly graph visualization."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from repository_intelligence.analysis.ast_parser import PythonASTParser
from repository_intelligence.analysis.call_graph import CallGraphBuilder
from repository_intelligence.core.models import RepositoryAnalysisResult
from repository_intelligence.storage.sqlite_store import compute_repository_stats


def _build_call_graph_from_sources(
    sources: dict[str, str],
) -> tuple[CallGraphBuilder, nx.DiGraph, list]:
    parser = PythonASTParser()
    files = tuple(
        parser.parse_source(src, file_path=path)
        for path, src in sorted(sources.items())
    )
    analysis = RepositoryAnalysisResult(
        repository_slug="test__calls",
        repo_path=Path("repo"),
        files=files,
        stats=compute_repository_stats(files),
    )
    builder = CallGraphBuilder()
    graph, call_sites = builder.build_graph(analysis, sources)
    return builder, graph, call_sites


class TestCallGraphBuilder:
    """Verify call extraction, caller/callee lookup, and cycle-safe flow tracing."""

    def test_extracts_cross_file_calls_callers_callees_and_flow(self) -> None:
        sources = {
            "models/user.py": (
                "def validate_username(name: str) -> bool:\n"
                "    return bool(name.strip())\n"
            ),
            "services/auth.py": (
                "from models.user import validate_username\n\n"
                "class AuthService:\n"
                "    def login(self, name: str) -> bool:\n"
                "        return self._check(name)\n\n"
                "    def _check(self, name: str) -> bool:\n"
                "        return validate_username(name)\n"
            ),
            "app.py": (
                "from services.auth import AuthService\n\n"
                "def handle_request(name: str) -> bool:\n"
                "    svc = AuthService()\n"
                "    return svc.login(name)\n"
            ),
        }

        builder, graph, call_sites = _build_call_graph_from_sources(sources)

        assert any(
            site.caller_file == "services/auth.py"
            and site.caller_name == "AuthService._check"
            and site.callee_id == "models/user.py::validate_username"
            and site.line_number == 8
            for site in call_sites
        )

        callers_of_validate = builder.get_callers(graph, "validate_username")
        assert len(callers_of_validate) == 1
        assert callers_of_validate[0].name == "AuthService._check"
        assert callers_of_validate[0].file_path == "services/auth.py"
        assert callers_of_validate[0].call_line == 8

        callees_of_login = builder.get_callees(graph, "AuthService.login")
        assert len(callees_of_login) == 1
        assert callees_of_login[0].name == "AuthService._check"

        flow = builder.trace_execution_flow(
            graph, "services/auth.py::AuthService._check", direction="both", max_depth=3
        )
        assert not flow.has_cycles
        assert (
            "app.py::handle_request",
            "services/auth.py::AuthService.login",
            "services/auth.py::AuthService._check",
        ) in flow.caller_paths
        assert (
            "services/auth.py::AuthService._check",
            "models/user.py::validate_username",
        ) in flow.callee_paths

    def test_handles_recursive_and_mutual_cycles_without_infinite_loop(self) -> None:
        sources = {
            "rec.py": (
                "def factorial(n: int) -> int:\n"
                "    if n <= 1:\n"
                "        return 1\n"
                "    return n * factorial(n - 1)\n\n"
                "def ping(n: int) -> int:\n"
                "    return pong(n)\n\n"
                "def pong(n: int) -> int:\n"
                "    return ping(n)\n"
            ),
        }

        builder, graph, _ = _build_call_graph_from_sources(sources)

        rec_flow = builder.trace_execution_flow(
            graph, "rec.py::factorial", direction="callees", max_depth=4
        )
        assert rec_flow.has_cycles is True
        assert any(
            step.endswith("(cycle)") for path in rec_flow.callee_paths for step in path
        )

        mutual_flow = builder.trace_execution_flow(
            graph, "rec.py::ping", direction="callees", max_depth=5
        )
        assert mutual_flow.has_cycles is True
        assert any(
            "rec.py::ping (cycle)" in path for path in mutual_flow.callee_paths
        )

    def test_instance_methods_resolve_and_unrelated_get_does_not(self) -> None:
        """``var = Class()`` binds var.method(); ``dict.get`` stays unresolved.

        Regression: the old repo-wide unique-name fallback resolved
        ``mapping.get(...)`` to ``Cache.get`` — a false edge.
        """
        sources = {
            "cache.py": (
                "class Cache:\n"
                "    def get(self, key):\n"
                "        return key\n"
            ),
            "app.py": (
                "from cache import Cache\n\n"
                "def run(data):\n"
                "    cache = Cache()\n"
                "    mapping = {'a': 1}\n"
                "    return cache.get(mapping.get('a'))\n"
            ),
        }

        _builder, graph, call_sites = _build_call_graph_from_sources(sources)

        # The instance method resolves through the constructor binding.
        assert graph.has_edge("app.py::run", "cache.py::Cache.get")

        # ``mapping.get`` must NOT resolve to ``Cache.get``.
        mapping_site = next(
            s for s in call_sites if s.callee_expression == "mapping.get"
        )
        assert mapping_site.callee_id is None

    def test_resolves_method_on_unannotated_forwarded_argument(self) -> None:
        sources = {
            "generation.py": (
                "class Generator:\n"
                "    def generate(self, query):\n"
                "        return query\n"
            ),
            "pipeline.py": (
                "from generation import Generator\n\n"
                "class Verifier:\n"
                "    def verify(self, query, generator):\n"
                "        return generator.generate(query)\n\n"
                "class Pipeline:\n"
                "    def __init__(self, generator: Generator):\n"
                "        self.generator = generator\n"
                "        self.verifier = Verifier()\n\n"
                "    def query(self, question):\n"
                "        return self.verifier.verify(question, self.generator)\n"
            ),
        }

        _builder, graph, call_sites = _build_call_graph_from_sources(sources)

        assert graph.has_edge(
            "pipeline.py::Verifier.verify",
            "generation.py::Generator.generate",
        )
        generate_call = next(
            site
            for site in call_sites
            if site.caller_id == "pipeline.py::Verifier.verify"
            and site.callee_expression == "generator.generate"
        )
        assert generate_call.callee_id == "generation.py::Generator.generate"


