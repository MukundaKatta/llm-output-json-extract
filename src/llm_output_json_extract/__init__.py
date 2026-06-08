"""llm-output-json-extract: Extract the first valid JSON object or array from LLM text.

Large language models frequently wrap JSON in prose, Markdown code fences, or
surround it with explanations. This zero-dependency library pulls the first (or
all) valid JSON value(s) out of such text using a small set of ordered
strategies.

Strategies
----------
``fence_json``
    Look inside ``` ```json ... ``` ``` fences first.
``fence_bare``
    Look inside ``` ``` ... ``` ``` fences (no language tag).
``balanced_scan``
    Scan the text for the first balanced ``{ }`` or ``[ ]`` block.

Public API
----------
``extract``
    Return an :class:`ExtractResult` for the first JSON value found.
``extract_all``
    Return a list of :class:`ExtractResult` for every JSON value found.
``extract_value``
    Convenience wrapper that returns the parsed value (or a default).
``ExtractResult``
    Dataclass describing a single extraction.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

__version__ = "0.1.0"

DEFAULT_STRATEGIES = ("fence_json", "fence_bare", "balanced_scan")


@dataclass
class ExtractResult:
    """Result of a single JSON extraction.

    Attributes
    ----------
    value:
        The parsed Python object (``dict`` or ``list``), or ``None`` when
        extraction failed.
    raw:
        The exact JSON substring that was matched, or ``None`` on failure.
    strategy:
        Name of the strategy that succeeded, or ``"none"`` on failure.
    success:
        ``True`` when a JSON value was extracted.
    """

    value: Any
    raw: Optional[str]
    strategy: str
    success: bool

    def __bool__(self) -> bool:
        return self.success


_FENCE_JSON_RE = re.compile(r"```json\s*([\s\S]*?)```", re.IGNORECASE)
# Negative lookahead avoids treating a ```json fence as a bare fence so the
# language tag is not captured as part of the JSON payload.
_FENCE_BARE_RE = re.compile(r"```(?!json)[^\n`]*\n?([\s\S]*?)```", re.IGNORECASE)


def _try_parse(text: str) -> Optional[Any]:
    """Parse ``text`` as JSON, returning ``None`` if it is not valid JSON."""
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def _balanced_scan(text: str, open_char: str, close_char: str, start: int = 0) -> Optional[tuple[int, str]]:
    """Find the first balanced ``open_char`` ... ``close_char`` block.

    The scan is string-aware: braces or brackets that appear inside a JSON
    string literal do not affect the nesting depth.

    Parameters
    ----------
    text:
        The text to scan.
    open_char, close_char:
        The opening and closing delimiters, e.g. ``"{"`` and ``"}"``.
    start:
        Index to begin searching from.

    Returns
    -------
    A ``(start_index, substring)`` tuple for the first balanced block, or
    ``None`` if no balanced block exists.
    """
    begin = text.find(open_char, start)
    if begin == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(begin, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == open_char:
            depth += 1
        elif ch == close_char:
            depth -= 1
            if depth == 0:
                return begin, text[begin : i + 1]
    return None


def _first_balanced(text: str, start: int = 0) -> Optional[tuple[int, str]]:
    """Return the earliest-starting balanced ``{}`` or ``[]`` block at/after ``start``.

    Unlike scanning for objects and then arrays separately, this honours
    document order: whichever delimiter type opens first wins. This is what
    callers almost always expect when a document interleaves objects and
    arrays.
    """
    candidates = [
        match
        for match in (
            _balanced_scan(text, "{", "}", start),
            _balanced_scan(text, "[", "]", start),
        )
        if match is not None
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda m: m[0])


def extract(text: str, strategies: Optional[list[str]] = None) -> ExtractResult:
    """Extract the first valid JSON value from ``text``.

    Parameters
    ----------
    text:
        The text (typically raw LLM output) to search.
    strategies:
        Ordered list of strategy names to try. Defaults to all three in the
        order ``("fence_json", "fence_bare", "balanced_scan")``. Valid options
        are ``"fence_json"``, ``"fence_bare"`` and ``"balanced_scan"``.

    Returns
    -------
    ExtractResult
        A successful result for the first JSON value found, or an unsuccessful
        result (``success=False``, ``strategy="none"``) when nothing parses.

    Raises
    ------
    TypeError
        If ``text`` is not a string.
    ValueError
        If ``strategies`` contains an unknown strategy name.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if strategies is None:
        strategies = list(DEFAULT_STRATEGIES)

    for strategy in strategies:
        if strategy == "fence_json":
            for m in _FENCE_JSON_RE.finditer(text):
                val = _try_parse(m.group(1))
                if val is not None:
                    return ExtractResult(value=val, raw=m.group(1).strip(), strategy=strategy, success=True)
        elif strategy == "fence_bare":
            for m in _FENCE_BARE_RE.finditer(text):
                val = _try_parse(m.group(1))
                if val is not None:
                    return ExtractResult(value=val, raw=m.group(1).strip(), strategy=strategy, success=True)
        elif strategy == "balanced_scan":
            match = _first_balanced(text)
            if match is not None:
                _, raw = match
                val = _try_parse(raw)
                if val is not None:
                    return ExtractResult(value=val, raw=raw, strategy=strategy, success=True)
        else:
            raise ValueError(
                f"unknown strategy {strategy!r}; "
                f"valid strategies are {', '.join(DEFAULT_STRATEGIES)}"
            )

    return ExtractResult(value=None, raw=None, strategy="none", success=False)


def extract_all(text: str) -> list[ExtractResult]:
    """Extract every valid JSON object/array found in ``text``.

    Values are returned in document order. Objects and arrays are both found,
    regardless of which type appears first, and overlapping/nested blocks are
    not double-counted: after a block is found the scan resumes immediately
    after it.

    Parameters
    ----------
    text:
        The text to search.

    Returns
    -------
    list[ExtractResult]
        One successful :class:`ExtractResult` per JSON value found, in order.
        An empty list when nothing parses.

    Raises
    ------
    TypeError
        If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    results: list[ExtractResult] = []
    pos = 0
    while pos < len(text):
        match = _first_balanced(text, pos)
        if match is None:
            break
        begin, raw = match
        val = _try_parse(raw)
        if val is not None:
            results.append(
                ExtractResult(value=val, raw=raw, strategy="balanced_scan", success=True)
            )
            # Resume after this block so nested/inner content is not re-emitted.
            pos = begin + len(raw)
        else:
            # The balanced block was not valid JSON (e.g. a brace in prose);
            # step past its opening delimiter and keep scanning.
            pos = begin + 1
    return results


def extract_value(text: str, default: Any = None, strategies: Optional[list[str]] = None) -> Any:
    """Return the first parsed JSON value, or ``default`` if none is found.

    Parameters
    ----------
    text:
        The text to search.
    default:
        Value to return when no JSON is found. Defaults to ``None``.
    strategies:
        Optional ordered list of strategies; see :func:`extract`.

    Returns
    -------
    Any
        The parsed JSON value, or ``default``.
    """
    result = extract(text, strategies=strategies)
    return result.value if result.success else default


__all__ = [
    "extract",
    "extract_all",
    "extract_value",
    "ExtractResult",
    "DEFAULT_STRATEGIES",
    "__version__",
]
