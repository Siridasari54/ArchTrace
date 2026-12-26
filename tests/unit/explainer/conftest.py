"""Shared fixtures/helpers for Project Explainer tests."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.models import (
    RepositoryIngestionResult,
    RepositoryRef,
    RepositoryTree,
    TreeNode,
)
from repository_intelligence.ingestion.file_collector import FileCollector
from repository_intelligence.services.code_intelligence_service import (
    CodeIntelligenceService,
)


def seed_repo(repo_dir: Path) -> None:
    """Create a small Python project with docs and a dependency file."""
    (repo_dir / "services").mkdir(parents=True)
    (repo_dir / "models").mkdir(parents=True)
    (repo_dir / "README.md").write_text(
        "# Sample App\n\nA tiny demo project for RepoMind tests.\n",
        encoding="utf-8",
    )
    (repo_dir / "requirements.txt").write_text("requests==2.31.0\n", encoding="utf-8")
    (repo_dir / "models" / "user.py").write_text(
        "class User:\n"
        "    def __init__(self, username: str) -> None:\n"
        "        self.username = username\n",
        encoding="utf-8",
    )
    (repo_dir / "services" / "auth.py").write_text(
        "from models.user import User\n\n"
        "def authenticate(username: str) -> User:\n"
        "    return User(username)\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text(
        "from services.auth import authenticate\n\n"
        "def main() -> None:\n"
        "    user = authenticate('alice')\n"
        "    print(user.username)\n",
        encoding="utf-8",
    )


def seed_dead_langgraph_repo(repo_dir: Path) -> None:
    """App entry that never imports or calls a LangGraph workflow module."""
    (repo_dir / "dead").mkdir(parents=True)
    (repo_dir / "dead" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "dead" / "graph.py").write_text(
        "from langgraph.graph import StateGraph, START, END\n\n"
        "def step(state):\n"
        "    return state\n\n"
        "builder = StateGraph(dict)\n"
        "builder.add_node('step', step)\n"
        "builder.add_edge(START, 'step')\n"
        "builder.add_edge('step', END)\n"
        "workflow = builder.compile()\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text(
        "def main() -> None:\n"
        "    print('hi')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )


def seed_live_langgraph_repo(repo_dir: Path) -> None:
    """LangGraph-primary app: main.py imports and invokes the workflow."""
    (repo_dir / "agent").mkdir(parents=True)
    (repo_dir / "agent" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "agent" / "graph.py").write_text(
        "from langgraph.graph import StateGraph, START, END\n\n"
        "def plan(state):\n"
        "    return state\n\n"
        "def act(state):\n"
        "    return state\n\n"
        "builder = StateGraph(dict)\n"
        "builder.add_node('plan', plan)\n"
        "builder.add_node('act', act)\n"
        "builder.add_edge(START, 'plan')\n"
        "builder.add_edge('plan', 'act')\n"
        "builder.add_edge('act', END)\n"
        "app = builder.compile()\n\n"
        "def run_agent(query: str) -> dict:\n"
        "    return app.invoke({'query': query})\n",
        encoding="utf-8",
    )
    (repo_dir / "main.py").write_text(
        "from agent.graph import run_agent\n\n"
        "if __name__ == '__main__':\n"
        "    print(run_agent('hi'))\n",
        encoding="utf-8",
    )


def seed_stub_feature_repo(repo_dir: Path) -> None:
    """Repo with placeholder implementations behind named features."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "main.py").write_text(
        "def main() -> None:\n"
        "    print('hi')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (repo_dir / "evaluator.py").write_text(
        "def run_evaluation() -> dict:\n"
        "    # Evaluate result (placeholder - would need ground truth)\n"
        "    return {'score': 0}\n",
        encoding="utf-8",
    )
    (repo_dir / "parser.py").write_text(
        "def _parse_pdf(path: str) -> str:\n"
        "    raise NotImplementedError('PDF parsing is not implemented')\n",
        encoding="utf-8",
    )


def build_ingestion_result(repo_dir: Path) -> RepositoryIngestionResult:
    """Build a minimal RepositoryIngestionResult for an on-disk repo."""
    collector = FileCollector(RepositorySettings())
    files = tuple(collector.collect(repo_dir))
    root = TreeNode(name=repo_dir.name, relative_path="", is_dir=True)
    tree = RepositoryTree(root_name=repo_dir.name, root=root, rendered="")
    return RepositoryIngestionResult(
        repository=RepositoryRef(
            raw_url="https://github.com/octocat/sample-app",
            normalized_url="https://github.com/octocat/sample-app",
            owner="octocat",
            name="sample-app",
        ),
        local_path=repo_dir.resolve(),
        files=files,
        tree=tree,
    )


def build_analysis(repo_dir: Path, slug: str = "octocat__sample-app"):
    """Run real AST analysis for the seeded repo."""
    service = CodeIntelligenceService(
        RepositorySettings(metadata_db_path=repo_dir.parent / "test-meta.db")
    )
    return service.analyze_repository(repo_dir, repository_slug=slug)
