"""Config-driven event selection helpers."""

from __future__ import annotations

import re

import pandas as pd

_IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_RESERVED_WORDS = {"and", "or", "not", "True", "False", "abs"}


def normalize_selection(expression: str) -> str:
    """Normalize common boolean operator spellings for pandas query."""
    return expression.replace("&&", " and ").replace("||", " or ")


def extract_branch_names(expression: str | None) -> set[str]:
    """Extract candidate branch names from a selection expression."""
    if not expression:
        return set()
    identifiers = set(_IDENTIFIER_RE.findall(expression))
    return {identifier for identifier in identifiers if identifier not in _RESERVED_WORDS}


def apply_selection(frame: pd.DataFrame, expression: str | None) -> pd.DataFrame:
    """Apply a pandas-query-compatible selection expression."""
    if not expression:
        return frame.copy()
    normalized = normalize_selection(expression)
    try:
        return frame.query(normalized, engine="python").copy()
    except Exception as error:
        raise ValueError(f"Failed to apply selection '{expression}': {error}") from error

