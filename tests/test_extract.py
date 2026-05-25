"""Tests for llm_output_json_extract."""

import pytest

from llm_output_json_extract import (
    ExtractResult,
    JsonNotFoundError,
    extract,
    extract_all,
    extract_strict,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _found(r: ExtractResult) -> bool:
    return r.found


# ---------------------------------------------------------------------------
# Basic cases
# ---------------------------------------------------------------------------


def test_plain_json_object_balanced_scan():
    r = extract('{"key": "value"}')
    assert r.found
    assert r.parsed == {"key": "value"}
    assert r.strategy == "balanced_scan"
    assert r.raw == '{"key": "value"}'


def test_plain_json_array_balanced_scan():
    r = extract("[1, 2, 3]")
    assert r.found
    assert r.parsed == [1, 2, 3]
    assert r.strategy == "balanced_scan"


def test_json_object_in_prose():
    r = extract('Result: {"x": 1} done')
    assert r.found
    assert r.parsed == {"x": 1}
    assert r.strategy == "balanced_scan"


def test_json_array_in_prose():
    r = extract("Here is the list: [10, 20, 30] as requested.")
    assert r.found
    assert r.parsed == [10, 20, 30]
    assert r.strategy == "balanced_scan"


def test_no_json_returns_not_found():
    r = extract("There is no JSON here at all.")
    assert not r.found
    assert r.raw is None
    assert r.parsed is None
    assert r.strategy is None


def test_empty_text_returns_not_found():
    r = extract("")
    assert not r.found
    assert r.raw is None
    assert r.parsed is None
    assert r.strategy is None


# ---------------------------------------------------------------------------
# Fence strategies
# ---------------------------------------------------------------------------


def test_fence_json_strategy():
    text = "```json\n{\"a\": 1}\n```"
    r = extract(text)
    assert r.found
    assert r.strategy == "fence_json"
    assert r.parsed == {"a": 1}


def test_fence_json_preferred_over_balanced_scan():
    # There is a balanced-scan-detectable JSON and a json fence; fence wins.
    text = '{"outer": true}\n```json\n{"inner": true}\n```'
    r = extract(text)
    assert r.strategy == "fence_json"
    assert r.parsed == {"inner": True}


def test_fence_bare_strategy():
    text = "```\n[1, 2, 3]\n```"
    r = extract(text)
    assert r.found
    assert r.strategy == "fence_bare"
    assert r.parsed == [1, 2, 3]


def test_fence_bare_with_non_json_tag():
    text = "```python\n{\"a\": 1}\n```"
    r = extract(text)
    assert r.found
    assert r.strategy == "fence_bare"
    assert r.parsed == {"a": 1}


def test_whitespace_around_fences_handled():
    text = "Some text.\n\n```json\n\n  { \"v\": 42 }  \n\n```\n\nDone."
    r = extract(text)
    assert r.found
    assert r.strategy == "fence_json"
    assert r.parsed == {"v": 42}


def test_fence_json_case_insensitive():
    text = "```JSON\n{\"x\": 99}\n```"
    r = extract(text)
    assert r.found
    assert r.strategy == "fence_json"
    assert r.parsed == {"x": 99}


# ---------------------------------------------------------------------------
# Nested and complex structures
# ---------------------------------------------------------------------------


def test_nested_object():
    r = extract('{"a": {"b": [1, 2]}}')
    assert r.found
    assert r.parsed == {"a": {"b": [1, 2]}}


def test_string_with_braces_inside():
    r = extract('{"k": "has { curly }"}')
    assert r.found
    assert r.parsed == {"k": "has { curly }"}


def test_string_with_escaped_quotes():
    r = extract('{"k": "say \\"hi\\""}')
    assert r.found
    assert r.parsed == {"k": 'say "hi"'}


def test_nested_array_of_objects():
    r = extract('[{"id": 1}, {"id": 2}]')
    assert r.found
    assert r.parsed == [{"id": 1}, {"id": 2}]


def test_deep_nesting():
    data = {"a": {"b": {"c": {"d": [1, [2, [3]]]}}}}
    import json

    text = json.dumps(data)
    r = extract(text)
    assert r.found
    assert r.parsed == data


def test_string_with_consecutive_backslashes():
    # Even number of backslashes: \\\\ in JSON → \\ in value, then closing quote
    r = extract('{"k": "path\\\\file"}')
    assert r.found
    assert r.parsed == {"k": "path\\file"}


# ---------------------------------------------------------------------------
# extract_strict
# ---------------------------------------------------------------------------


def test_extract_strict_returns_parsed_on_success():
    result = extract_strict('{"ok": true}')
    assert result == {"ok": True}


def test_extract_strict_raises_on_failure():
    with pytest.raises(JsonNotFoundError):
        extract_strict("no json here")


def test_extract_strict_raises_on_empty():
    with pytest.raises(JsonNotFoundError):
        extract_strict("")


# ---------------------------------------------------------------------------
# extract_all
# ---------------------------------------------------------------------------


def test_extract_all_finds_multiple_objects():
    text = 'First: {"a": 1} and second: {"b": 2}'
    results = extract_all(text)
    parsed_values = [r.parsed for r in results]
    assert {"a": 1} in parsed_values
    assert {"b": 2} in parsed_values


def test_extract_first_finds_first_only():
    text = 'First: {"a": 1} and second: {"b": 2}'
    r = extract(text)
    assert r.found
    assert r.parsed == {"a": 1}


def test_extract_all_returns_empty_when_no_json():
    assert extract_all("nothing here") == []


def test_extract_all_correct_strategy_per_result():
    text = '```json\n{"fenced": true}\n```\nAlso {"inline": true}'
    results = extract_all(text)
    strategies = {r.strategy for r in results}
    assert "fence_json" in strategies
    assert "balanced_scan" in strategies


def test_extract_all_fence_results_come_first():
    text = '{"inline": 1}\n```json\n{"fenced": 2}\n```'
    results = extract_all(text)
    # Fence hits should appear before balanced_scan hits
    fence_indices = [i for i, r in enumerate(results) if r.strategy == "fence_json"]
    scan_indices = [i for i, r in enumerate(results) if r.strategy == "balanced_scan"]
    if fence_indices and scan_indices:
        assert max(fence_indices) < min(scan_indices)


def test_extract_all_single_item_list():
    results = extract_all('{"only": "one"}')
    assert len(results) == 1
    assert results[0].parsed == {"only": "one"}


def test_extract_all_mixed_objects_and_arrays():
    text = 'obj: {"x": 1} arr: [9, 8]'
    results = extract_all(text)
    parsed_values = [r.parsed for r in results]
    assert {"x": 1} in parsed_values
    assert [9, 8] in parsed_values


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_multiple_fences_only_first_returned_by_extract():
    text = "```json\n{\"a\": 1}\n```\n```json\n{\"b\": 2}\n```"
    r = extract(text)
    assert r.found
    assert r.parsed == {"a": 1}


def test_invalid_json_in_fence_falls_through_to_scan():
    text = "```json\nnot valid json\n```\n{\"fallback\": true}"
    r = extract(text)
    assert r.found
    # fence_json fails, fence_bare would also fail; balanced_scan succeeds
    assert r.strategy == "balanced_scan"
    assert r.parsed == {"fallback": True}


def test_json_with_unicode():
    r = extract('{"emoji": "hello é"}')
    assert r.found
    assert r.parsed == {"emoji": "hello é"}


def test_number_only_not_extracted():
    # A bare number is valid JSON but balanced_scan only starts at { or [
    r = extract("42")
    assert not r.found


def test_bare_string_not_extracted():
    r = extract('"just a string"')
    assert not r.found
