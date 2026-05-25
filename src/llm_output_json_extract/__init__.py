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
from typing import Any, Optional


@dataclass
class ExtractResult:
    value: Any          # parsed Python object, or None
    raw: Optional[str]  # matched JSON string, or None
    strategy: str       # which strategy succeeded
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


def _balanced_scan(text: str, open_char: str, close_char: str) -> Optional[str]:
    """Find the first balanced open_char...close_char block."""
    start = text.find(open_char)
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text[start:], start):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == open_char:
            depth += 1
        elif ch == close_char:
            depth -= 1
            if depth == 0:
                return text[start: i + 1]
    return None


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
                    return ExtractResult(value=val, raw=m.group(1).strip(), strategy=strategy, success=True)
        elif strategy == "fence_bare":
            for m in _FENCE_BARE_RE.finditer(text):
                val = _try_parse(m.group(1))
                if val is not None:
                    return ExtractResult(value=val, raw=m.group(1).strip(), strategy=strategy, success=True)
        elif strategy == "balanced_scan":
            for open_char, close_char in (("{", "}"), ("[", "]")):
                raw = _balanced_scan(text, open_char, close_char)
                if raw:
                    val = _try_parse(raw)
                    if val is not None:
                        return ExtractResult(value=val, raw=raw, strategy=strategy, success=True)

    return ExtractResult(value=None, raw=None, strategy="none", success=False)


def extract_all(text: str) -> list[ExtractResult]:
    """Extract all valid JSON objects/arrays found in the text."""
    results: list[ExtractResult] = []
    remaining = text
    offset = 0
    while remaining:
        result = extract(remaining, strategies=["balanced_scan"])
        if not result:
            break
        results.append(result)
        # advance past the matched raw section
        pos = remaining.find(result.raw)  # type: ignore[arg-type]
        if pos == -1:
            break
        remaining = remaining[pos + len(result.raw):]  # type: ignore[arg-type]
    return results


def extract_value(text: str, default: Any = None, strategies: Optional[list[str]] = None) -> Any:
    """Convenience: return parsed value or ``default`` if nothing found."""
    result = extract(text, strategies=strategies)
    return result.value if result.success else default


__all__ = ["extract", "extract_all", "extract_value", "ExtractResult"]
