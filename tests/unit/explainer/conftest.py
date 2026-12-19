"""Shared fixtures/helpers for Project Explainer tests."""

from __future__ import annotations

from pathlib import Path

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.models import (
    CollectedFile,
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
