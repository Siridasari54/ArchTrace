"""Citation extraction and validation for agent answers.

Ensures every ``path:line`` reference in an answer points to a real
repository file and a line that exists, and strips or downgrades citations
that cannot be verified.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

_CITATION_RE = re.compile(
    r"(?P<path>[A-Za-z0-9_./\\-]+\.(?:py|md|txt|toml|cfg|ini|json|ya?ml))"
    r":(?P<line>\d+)"
)


@dataclass(frozen=True, slots=True)
class Citation:
    """A single ``file_path:line_number`` reference found in answer text."""

    file_path: str
    line_number: int


def extract_citations(text: str) -> list[Citation]:
    """Return all ``path:line`` citations appearing in the text, in order."""
    seen: set[tuple[str, int]] = set()
    citations: list[Citation] = []
    for match in _CITATION_RE.finditer(text):
        path = match.group("path").replace("\\", "/").lstrip("./")
        line = int(match.group("line"))
        key = (path, line)
        if key not in seen:
            seen.add(key)
            citations.append(Citation(file_path=path, line_number=line))
    return citations


def sanitize_answer_text(
    text: str,
    *,
    line_count: Callable[[str], int | None],
    tidy_whitespace: bool = True,
) -> tuple[str, list[Citation], int]:
    """Mark unverifiable ``path:line`` citations instead of presenting them.

    ``line_count`` returns the number of lines in a repository file, or
    ``None`` when the file does not exist / cannot be read.

    Returns ``(cleaned_text, valid_citations, unverified_count)``:
    - valid citation (file exists, line in range): kept as ``path:line``
    - file exists but line out of range, or file missing: the citation is
      kept but explicitly marked ``(unverified)`` so it is never presented
      as a verified source.
    """
    valid: list[Citation] = []
    valid_keys: set[tuple[str, int]] = set()
    unverified = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal unverified
        raw_path = match.group("path")
        path = raw_path.replace("\\", "/").lstrip("./")
        line = int(match.group("line"))
        count = line_count(path)
        if count is not None and 1 <= line <= count:
            key = (path, line)
            if key not in valid_keys:
                valid_keys.add(key)
                valid.append(Citation(file_path=path, line_number=line))
            return match.group(0)
        unverified += 1
        already_marked = match.string[
            match.end() : match.end() + len(" (unverified)")
        ] == " (unverified)"
        if already_marked:
            return match.group(0)
        return f"{path}:{line} (unverified)"

    cleaned = _CITATION_RE.sub(_replace, text)
    if tidy_whitespace:
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r" +([.,;)\]])", r"\1", cleaned)
    return cleaned.strip(), valid, unverified


def citations_to_evidence(citations: list[Citation]) -> list[dict[str, object]]:
    """Convert verified citations into AgentEvidenceItem-compatible dicts."""
    return [
        {
            "file_path": c.file_path,
            "line_number": c.line_number,
            "symbol": None,
            "detail": "Cited location verified against the repository.",
        }
        for c in citations
    ]
