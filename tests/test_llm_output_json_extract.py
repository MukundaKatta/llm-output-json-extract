"""Tests for llm-output-json-extract."""
import pytest
from llm_output_json_extract import extract, extract_all, extract_value, ExtractResult


def test_extract_json_fence():
    text = 'Here is the data:\n```json\n{"key": "value"}\n```\nDone.'
    result = extract(text)
    assert result.success is True
    assert result.value == {"key": "value"}
    assert result.strategy == "fence_json"


def test_extract_bare_fence():
    text = "Result:\n```\n[1, 2, 3]\n```"
    result = extract(text, strategies=["fence_bare"])
    assert result.success is True
    assert result.value == [1, 2, 3]


def test_extract_balanced_scan_object():
    text = 'The answer is {"name": "Alice", "age": 30} — confirmed.'
    result = extract(text, strategies=["balanced_scan"])
    assert result.success is True
    assert result.value["name"] == "Alice"


def test_extract_balanced_scan_array():
    text = 'Items: [1, 2, 3] listed above.'
    result = extract(text, strategies=["balanced_scan"])
    assert result.success is True
    assert result.value == [1, 2, 3]


def test_extract_no_json():
    text = "There is no JSON here at all."
    result = extract(text)
    assert result.success is False
    assert result.value is None


def test_extract_result_bool():
    r = extract('{"x": 1}', strategies=["balanced_scan"])
    assert bool(r) is True


def test_extract_result_false():
    r = extract("no json")
    assert bool(r) is False


def test_extract_value_convenience():
    text = '{"status": "ok"}'
    val = extract_value(text, strategies=["balanced_scan"])
    assert val == {"status": "ok"}


def test_extract_value_default():
    val = extract_value("no json here", default={"empty": True})
    assert val == {"empty": True}


def test_extract_nested():
    text = '```json\n{"outer": {"inner": [1, 2, 3]}}\n```'
    result = extract(text)
    assert result.value["outer"]["inner"] == [1, 2, 3]


def test_extract_strategy_order():
    # json fence wins over balanced_scan for same content
    text = '```json\n{"a": 1}\n```\nAlso {"b": 2} here.'
    result = extract(text, strategies=["fence_json", "balanced_scan"])
    assert result.strategy == "fence_json"
    assert result.value == {"a": 1}


def test_extract_balanced_scan_malformed():
    text = "{"  # unclosed
    result = extract(text, strategies=["balanced_scan"])
    assert result.success is False


def test_extract_integer_json():
    # bare integers aren't objects/arrays; balanced scan won't find them
    text = "The answer is 42"
    result = extract(text)
    assert result.success is False


def test_extract_raw_string():
    text = '{"x": 1}'
    result = extract(text, strategies=["balanced_scan"])
    assert result.raw is not None
    assert "x" in result.raw


def test_extract_all_multiple():
    text = 'First: {"a":1} then {"b":2}'
    results = extract_all(text)
    assert len(results) >= 2


def test_extract_all_empty():
    results = extract_all("no json here")
    assert results == []


def test_extract_fence_case_insensitive():
    text = '```JSON\n{"k": "v"}\n```'
    result = extract(text, strategies=["fence_json"])
    assert result.success is True
