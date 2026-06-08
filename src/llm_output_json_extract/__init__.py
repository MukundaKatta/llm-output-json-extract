"""
llm-output-json-extract: Extract the first valid JSON object or array from LLM text.

Strategies
----------
fence_json:   Look inside ```json ... ``` fences first.
fence_bare:   Look inside ``` ... ``` fences (no language tag).
balanced_scan: Scan the text for a balanced { } or [ ] block.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterator, Optional


@dataclass
class ExtractResult:
    value: Any  # parsed Python object, or None
    raw: Optional[str]  # matched JSON string, or None
    strategy: str  # which strategy succeeded
    success: bool

    def __bool__(self) -> bool:
        return self.success


_FENCE_JSON_RE = re.compile(r"```json\s*([\s\S]*?)```", re.IGNORECASE)
_FENCE_BARE_RE = re.compile(r"```\s*([\s\S]*?)```")


def _try_parse(text: str) -> Optional[Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def _iter_balanced_blocks(text: str, open_char: str, close_char: str) -> Iterator[str]:
    """Yield every top-level balanced open_char...close_char block in ``text``.

    String contents (including escaped quotes and braces) are ignored when
    tracking depth, so braces/brackets inside JSON strings do not throw off the
    balance count. Multiple blocks are yielded in order, which lets callers keep
    trying later blocks when an earlier one is not valid JSON.
    """
    i = 0
    n = len(text)
    while i < n:
        start = text.find(open_char, i)
        if start == -1:
            return
        depth = 0
        in_string = False
        escape = False
        end = -1
        for j in range(start, n):
            ch = text[j]
            if escape:
                escape = False
                continue
            if in_string:
                if ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == open_char:
                depth += 1
            elif ch == close_char:
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end == -1:
            # No matching close for this opener; nothing balanced remains.
            return
        yield text[start : end + 1]
        i = end + 1


def extract(text: str, strategies: Optional[list[str]] = None) -> ExtractResult:
    """
    Extract the first valid JSON value from ``text``.

    Parameters
    ----------
    strategies:
        Ordered list of strategies to try. Default: all three in order.
        Options: ``"fence_json"``, ``"fence_bare"``, ``"balanced_scan"``.
    """
    if strategies is None:
        strategies = ["fence_json", "fence_bare", "balanced_scan"]

    for strategy in strategies:
        if strategy == "fence_json":
            for m in _FENCE_JSON_RE.finditer(text):
                val = _try_parse(m.group(1))
                if val is not None:
                    return ExtractResult(
                        value=val,
                        raw=m.group(1).strip(),
                        strategy=strategy,
                        success=True,
                    )
        elif strategy == "fence_bare":
            for m in _FENCE_BARE_RE.finditer(text):
                val = _try_parse(m.group(1))
                if val is not None:
                    return ExtractResult(
                        value=val,
                        raw=m.group(1).strip(),
                        strategy=strategy,
                        success=True,
                    )
        elif strategy == "balanced_scan":
            # Gather every balanced block from both delimiter kinds, then return
            # the earliest one (by position in the text) that parses as JSON.
            # Scanning all blocks (not just the first of each kind) means prose
            # such as "the set {a, b}" before the real payload no longer blocks
            # extraction of a valid object/array that appears later.
            candidates: list[tuple[int, str]] = []
            for open_char, close_char in (("{", "}"), ("[", "]")):
                for raw in _iter_balanced_blocks(text, open_char, close_char):
                    candidates.append((text.find(raw), raw))
            for _, raw in sorted(candidates, key=lambda c: c[0]):
                val = _try_parse(raw)
                if val is not None:
                    return ExtractResult(
                        value=val, raw=raw, strategy=strategy, success=True
                    )

    return ExtractResult(value=None, raw=None, strategy="none", success=False)


def extract_all(text: str) -> list[ExtractResult]:
    """Extract all top-level valid JSON objects/arrays found in the text, in order.

    Blocks nested inside an already-extracted block (e.g. an array inside an
    object) are not reported separately.
    """
    # Collect every balanced block of either kind together with its span, then
    # walk them left-to-right, emitting valid ones and skipping any that overlap
    # a block we already accepted (so nested values are not double-counted).
    spans: list[tuple[int, int, str]] = []
    for open_char, close_char in (("{", "}"), ("[", "]")):
        pos = 0
        for raw in _iter_balanced_blocks(text, open_char, close_char):
            start = text.find(raw, pos)
            if start == -1:
                continue
            spans.append((start, start + len(raw), raw))
            pos = start + len(raw)

    results: list[ExtractResult] = []
    last_end = -1
    for start, end, raw in sorted(spans, key=lambda s: (s[0], -s[1])):
        if start < last_end:
            continue  # nested in / overlapping an already-accepted block
        val = _try_parse(raw)
        if val is not None:
            results.append(
                ExtractResult(
                    value=val, raw=raw, strategy="balanced_scan", success=True
                )
            )
            last_end = end
    return results


def extract_value(
    text: str, default: Any = None, strategies: Optional[list[str]] = None
) -> Any:
    """Convenience: return parsed value or ``default`` if nothing found."""
    result = extract(text, strategies=strategies)
    return result.value if result.success else default


__all__ = ["extract", "extract_all", "extract_value", "ExtractResult"]
