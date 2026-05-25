"""
llm_output_json_extract
~~~~~~~~~~~~~~~~~~~~~~~
Extract the first (or all) valid JSON object(s)/array(s) from LLM text output.

LLMs often wrap JSON in prose, markdown fences, or explanatory text.
This library finds and extracts JSON without repairing it.

Strategies tried in order for extract():
  1. fence_json   – ```json ... ``` code fence
  2. fence_bare   – ``` ... ``` bare or non-json-tagged fence
  3. balanced_scan – walk text for first { or [, track depth, extract on close
"""

import json
import re
from dataclasses import dataclass

__all__ = [
    "ExtractResult",
    "JsonNotFoundError",
    "extract",
    "extract_strict",
    "extract_all",
]

# Regex for ```json ... ``` fences (non-greedy, DOTALL)
_FENCE_JSON_RE = re.compile(r"```json\s*(.*?)```", re.DOTALL | re.IGNORECASE)

# Regex for ``` ... ``` bare/non-json fences (non-greedy, DOTALL)
# Captures fences whose tag is empty or NOT "json"
_FENCE_BARE_RE = re.compile(r"```(?!json)(\w*)\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class ExtractResult:
    """Result of a JSON extraction attempt."""

    found: bool
    raw: str | None  # the raw extracted JSON string (None if not found)
    parsed: object  # the parsed Python object (None if not found)
    strategy: str | None  # "fence_json", "fence_bare", "balanced_scan", or None


class JsonNotFoundError(Exception):
    """Raised by extract_strict() when no valid JSON is found."""


def _try_loads(s: str) -> object:
    """Return parsed JSON or raise ValueError."""
    return json.loads(s)


def _extract_fence_json(text: str) -> ExtractResult | None:
    """Try to find a ```json ... ``` fence and parse its content."""
    for m in _FENCE_JSON_RE.finditer(text):
        candidate = m.group(1).strip()
        try:
            parsed = _try_loads(candidate)
            return ExtractResult(found=True, raw=candidate, parsed=parsed, strategy="fence_json")
        except (ValueError, json.JSONDecodeError):
            continue
    return None


def _extract_fence_bare(text: str) -> ExtractResult | None:
    """Try to find a bare ``` ... ``` fence (not tagged json) and parse its content."""
    for m in _FENCE_BARE_RE.finditer(text):
        candidate = m.group(2).strip()
        try:
            parsed = _try_loads(candidate)
            return ExtractResult(found=True, raw=candidate, parsed=parsed, strategy="fence_bare")
        except (ValueError, json.JSONDecodeError):
            continue
    return None


def _balanced_scan_all(text: str) -> list[ExtractResult]:
    """
    Scan text for all valid JSON objects/arrays using depth-tracking.

    Walk character by character. When we find a { or [ outside a string,
    start tracking depth. Handle string interiors (skip brackets, handle
    escaped quotes including multiple consecutive backslashes). When depth
    returns to 0, attempt json.loads(). Collect all valid hits.
    """
    results = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        # Look for the start of a potential JSON value
        if ch not in ("{", "["):
            i += 1
            continue

        start = i
        depth = 0
        in_string = False
        j = i

        while j < n:
            c = text[j]

            if in_string:
                if c == "\\":
                    # Count consecutive backslashes starting at j
                    k = j
                    while k < n and text[k] == "\\":
                        k += 1
                    num_bs = k - j
                    # Odd backslashes: next char is escaped; even: they cancel
                    j = k + 1 if num_bs % 2 == 1 and k < n else k
                    continue
                elif c == '"':
                    in_string = False
                    j += 1
                    continue
                else:
                    j += 1
                    continue
            else:
                if c == '"':
                    in_string = True
                    j += 1
                    continue
                elif c in ("{", "["):
                    depth += 1
                    j += 1
                    continue
                elif c in ("}", "]"):
                    depth -= 1
                    j += 1
                    if depth == 0:
                        # Closing bracket reached — try to parse
                        candidate = text[start:j]
                        try:
                            parsed = _try_loads(candidate)
                            results.append(
                                ExtractResult(
                                    found=True,
                                    raw=candidate,
                                    parsed=parsed,
                                    strategy="balanced_scan",
                                )
                            )
                            i = j  # advance past this match
                        except (ValueError, json.JSONDecodeError):
                            # Not valid JSON at this span; advance past opener and retry
                            i += 1
                        break
                    continue
                elif depth < 0:
                    # Mismatched closer; advance past opener and retry
                    i += 1
                    break
                else:
                    j += 1
                    continue
        else:
            # Reached end of text without closing; move past opener
            i += 1

    return results


def extract(text: str) -> ExtractResult:
    """
    Extract the first valid JSON object or array from text.

    Tries strategies in order:
      1. fence_json   (```json ... ```)
      2. fence_bare   (``` ... ```)
      3. balanced_scan (walk and track bracket depth)

    Returns an ExtractResult with found=False if nothing is found.
    """
    result = _extract_fence_json(text)
    if result is not None:
        return result

    result = _extract_fence_bare(text)
    if result is not None:
        return result

    hits = _balanced_scan_all(text)
    if hits:
        return hits[0]

    return ExtractResult(found=False, raw=None, parsed=None, strategy=None)


def extract_strict(text: str) -> object:
    """
    Like extract() but raises JsonNotFoundError if no valid JSON is found.

    Returns the parsed Python object directly.
    """
    result = extract(text)
    if not result.found:
        raise JsonNotFoundError("No valid JSON found in text")
    return result.parsed


def extract_all(text: str) -> list[ExtractResult]:
    """
    Find ALL valid JSON objects/arrays in text.

    Returns a list of ExtractResult (may be empty). Each result carries
    the strategy that found it. Fence strategies are checked first; their
    hits are prepended with balanced_scan hits for the remainder.

    Note: fence and balanced_scan results may overlap. Fence hits are
    returned first (in document order), followed by balanced_scan hits
    that do not originate from the same raw text.
    """
    fence_hits: list[ExtractResult] = []
    fence_raws: set[str] = set()

    # Collect fence_json hits
    for m in _FENCE_JSON_RE.finditer(text):
        candidate = m.group(1).strip()
        try:
            parsed = _try_loads(candidate)
            r = ExtractResult(found=True, raw=candidate, parsed=parsed, strategy="fence_json")
            fence_hits.append(r)
            fence_raws.add(candidate)
        except (ValueError, json.JSONDecodeError):
            continue

    # Collect fence_bare hits
    for m in _FENCE_BARE_RE.finditer(text):
        candidate = m.group(2).strip()
        try:
            parsed = _try_loads(candidate)
            r = ExtractResult(found=True, raw=candidate, parsed=parsed, strategy="fence_bare")
            fence_hits.append(r)
            fence_raws.add(candidate)
        except (ValueError, json.JSONDecodeError):
            continue

    # Collect balanced_scan hits that are not already captured by fences
    scan_hits = [h for h in _balanced_scan_all(text) if h.raw not in fence_raws]

    return fence_hits + scan_hits
