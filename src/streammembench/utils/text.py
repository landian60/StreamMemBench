"""Text normalization helpers used by deterministic baselines."""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
_SPACE_RE = re.compile(r"\s+")


def normalize_space(text: str) -> str:
    return _SPACE_RE.sub(" ", text).strip()


def tokenize_lower(text: str) -> set[str]:
    return {match.group(0).lower() for match in _WORD_RE.finditer(text)}


def token_overlap_score(query: str, text: str) -> float:
    query_tokens = tokenize_lower(query)
    if not query_tokens:
        return 0.0
    text_tokens = tokenize_lower(text)
    return len(query_tokens & text_tokens) / len(query_tokens)
