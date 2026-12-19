"""Groq LLM configuration helper reading credentials safely from environment."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import AgentConfigurationError


def create_groq_llm(settings: RepositorySettings | None = None) -> ChatGroq:
    """Create a ChatGroq client using GROQ_API_KEY from environment or .env."""
    load_dotenv()
    cfg = settings or RepositorySettings()

    api_key = os.environ.get(cfg.groq_api_key_env, "").strip()
    if not api_key:
        raise AgentConfigurationError(
            f"Missing {cfg.groq_api_key_env}. Set {cfg.groq_api_key_env} in your "
            "environment or .env file (see .env.example) to use AI features."
        )

    model_name = os.environ.get("REPOMIND_GROQ_MODEL", "").strip() or cfg.groq_model
    return ChatGroq(
        api_key=api_key,
        model=model_name,
        temperature=0,
    )
