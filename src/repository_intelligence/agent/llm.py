"""Groq LLM configuration helper reading credentials safely from environment."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from typing import TypeVar

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from repository_intelligence.config.settings import RepositorySettings
from repository_intelligence.core.exceptions import AgentConfigurationError

T = TypeVar("T")

_RETRY_AFTER_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s|m)?", re.IGNORECASE)
_RATE_LIMIT_MARKERS = ("429", "rate limit", "rate_limit", "too many requests", "tpm", "tokens per minute")
_TRANSIENT_MARKERS = ("timeout", "timed out", "connection error", "temporarily unavailable", "502", "503", "504", "overloaded")
_SCHEMA_REJECT_MARKERS = (
    "structured",
    "json_schema",
    "response_format",
    "tool_choice",
    "failed_generation",
    "schema",
    "does not support",
    "invalid tool",
)


def is_rate_limit_error(exc: Exception) -> bool:
    """Return True when an exception indicates provider rate limiting."""
    msg = str(exc).lower()
    return any(marker in msg for marker in _RATE_LIMIT_MARKERS)


def is_transient_provider_error(exc: Exception) -> bool:
    """Return True for retryable rate-limit or temporary network/5xx errors."""
    msg = str(exc).lower()
    return is_rate_limit_error(exc) or any(marker in msg for marker in _TRANSIENT_MARKERS)


def is_schema_rejection_error(exc: Exception) -> bool:
    """Return True when the provider rejected structured-output/tool-schema formatting."""
    if is_rate_limit_error(exc):
        return False
    msg = str(exc).lower()
    return any(marker in msg for marker in _SCHEMA_REJECT_MARKERS)


def parse_retry_after_seconds(exc: Exception, *, max_wait: float = 8.0) -> float | None:
    """Extract a suggested wait duration from a Groq/HTTP rate-limit error message."""
    match = _RETRY_AFTER_RE.search(str(exc))
    if not match:
        return None
    amount = float(match.group(1))
    unit = (match.group(2) or "s").lower()
    if unit == "ms":
        amount /= 1000.0
    elif unit == "m":
        amount *= 60.0
    return max(0.25, min(max_wait, amount))


_TRUNCATED_FINISH_REASONS = frozenset(
    {"length", "max_tokens", "max_output_tokens"}
)
_FINISH_REASON_KEYS = (
    "finish_reason",
    "stop_reason",
    "finishReason",
    "stopReason",
)


def llm_finish_reason(response: object) -> str | None:
    """Extract a provider finish/stop reason from an LLM response, if present."""
    for attr in ("response_metadata", "additional_kwargs"):
        meta = getattr(response, attr, None)
        if not isinstance(meta, dict):
            continue
        for key in _FINISH_REASON_KEYS:
            value = meta.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
    return None


def is_truncated_llm_response(response: object) -> bool:
    """Return True when the provider reports the response hit its token cap.

    Returns False when no finish metadata is present — absence of metadata
    is not evidence of truncation.
    """
    return llm_finish_reason(response) in _TRUNCATED_FINISH_REASONS


def invoke_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.25,
    max_wait: float = 8.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Execute an LLM call with bounded exponential backoff on transient/429 errors."""
    attempts = max(1, int(max_attempts))
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts - 1 or not is_transient_provider_error(exc):
                raise
            suggested = parse_retry_after_seconds(exc, max_wait=max_wait)
            delay = suggested if suggested is not None else min(max_wait, base_delay * (2**attempt))
            sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


def create_groq_llm(
    settings: RepositorySettings | None = None,
    *,
    max_tokens: int | None = None,
) -> ChatGroq:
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
    timeout = float(os.environ.get("REPOMIND_LLM_TIMEOUT_SECONDS", "60") or 60)
    # Groq's default output cap is small enough to truncate long-form guides;
    # allow env override but default to a generous ceiling (provider still
    # enforces its own per-model maximum).
    kwargs: dict[str, object] = {}
    if max_tokens is not None:
        kwargs["max_tokens"] = max(1, int(max_tokens))
    else:
        max_tokens_raw = os.environ.get("REPOMIND_LLM_MAX_TOKENS", "").strip()
        if max_tokens_raw:
            kwargs["max_tokens"] = int(max_tokens_raw)
        else:
            kwargs["max_tokens"] = 16000
    reasoning_effort = os.environ.get("REPOMIND_LLM_REASONING_EFFORT", "").strip()
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    return ChatGroq(
        api_key=api_key,
        model=model_name,
        temperature=0,
        request_timeout=timeout,
        max_retries=2,
        **kwargs,
    )


def direct_answer_max_tokens() -> int:
    """Token cap for single-shot answers; keeps latency low."""
    raw = os.environ.get("REPOMIND_LLM_DIRECT_MAX_TOKENS", "").strip()
    if raw:
        try:
            return max(256, int(raw))
        except ValueError:
            pass
    return 4096
