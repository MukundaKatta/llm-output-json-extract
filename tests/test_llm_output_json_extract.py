"""Tests for llm-output-json-extract (standard-library unittest only)."""
import unittest

from llm_output_json_extract import (
    DEFAULT_STRATEGIES,
    ExtractResult,
    __version__,
    extract,
    extract_all,
    extract_value,
)


class TestExtract(unittest.TestCase):
    def test_extract_json_fence(self):
        text = 'Here is the data:\n```json\n{"key": "value"}\n```\nDone.'
        result = extract(text)
        self.assertTrue(result.success)
        self.assertEqual(result.value, {"key": "value"})
        self.assertEqual(result.strategy, "fence_json")

    def test_extract_bare_fence(self):
        text = "Result:\n```\n[1, 2, 3]\n```"
        result = extract(text, strategies=["fence_bare"])
        self.assertTrue(result.success)
        self.assertEqual(result.value, [1, 2, 3])

    def test_extract_balanced_scan_object(self):
        text = 'The answer is {"name": "Alice", "age": 30} - confirmed.'
        result = extract(text, strategies=["balanced_scan"])
        self.assertTrue(result.success)
        self.assertEqual(result.value["name"], "Alice")

    def test_extract_balanced_scan_array(self):
        text = "Items: [1, 2, 3] listed above."
        result = extract(text, strategies=["balanced_scan"])
        self.assertTrue(result.success)
        self.assertEqual(result.value, [1, 2, 3])

    def test_extract_no_json(self):
        result = extract("There is no JSON here at all.")
        self.assertFalse(result.success)
        self.assertIsNone(result.value)
        self.assertEqual(result.strategy, "none")

    def test_extract_empty_string(self):
        result = extract("")
        self.assertFalse(result.success)

    def test_extract_default_strategies_constant(self):
        self.assertEqual(DEFAULT_STRATEGIES, ("fence_json", "fence_bare", "balanced_scan"))


class TestExtractResult(unittest.TestCase):
    def test_extract_result_bool_true(self):
        r = extract('{"x": 1}', strategies=["balanced_scan"])
        self.assertTrue(bool(r))
        self.assertIsInstance(r, ExtractResult)

    def test_extract_result_bool_false(self):
        r = extract("no json")
        self.assertFalse(bool(r))

    def test_extract_raw_string(self):
        result = extract('{"x": 1}', strategies=["balanced_scan"])
        self.assertIsNotNone(result.raw)
        self.assertIn("x", result.raw)


class TestExtractValue(unittest.TestCase):
    def test_extract_value_convenience(self):
        val = extract_value('{"status": "ok"}', strategies=["balanced_scan"])
        self.assertEqual(val, {"status": "ok"})

    def test_extract_value_default(self):
        val = extract_value("no json here", default={"empty": True})
        self.assertEqual(val, {"empty": True})

    def test_extract_value_default_none(self):
        self.assertIsNone(extract_value("no json here"))


class TestNestingAndOrdering(unittest.TestCase):
    def test_extract_nested(self):
        text = '```json\n{"outer": {"inner": [1, 2, 3]}}\n```'
        result = extract(text)
        self.assertEqual(result.value["outer"]["inner"], [1, 2, 3])

    def test_extract_strategy_order(self):
        # json fence wins over balanced_scan for same content
        text = '```json\n{"a": 1}\n```\nAlso {"b": 2} here.'
        result = extract(text, strategies=["fence_json", "balanced_scan"])
        self.assertEqual(result.strategy, "fence_json")
        self.assertEqual(result.value, {"a": 1})

    def test_balanced_scan_picks_earliest_block(self):
        # Regression: an array that appears before an object must win.
        text = 'Array [1,2,3] then object {"x":1}'
        result = extract(text, strategies=["balanced_scan"])
        self.assertEqual(result.value, [1, 2, 3])


class TestMalformed(unittest.TestCase):
    def test_extract_balanced_scan_malformed(self):
        result = extract("{", strategies=["balanced_scan"])
        self.assertFalse(result.success)

    def test_extract_integer_json(self):
        # bare integers are not objects/arrays; balanced scan won't find them
        result = extract("The answer is 42")
        self.assertFalse(result.success)

    def test_brace_in_prose_does_not_crash(self):
        text = "Use the {placeholder} token, not real JSON."
        result = extract(text, strategies=["balanced_scan"])
        self.assertFalse(result.success)

    def test_string_with_braces_is_respected(self):
        # Braces inside a JSON string must not affect balancing.
        text = '{"msg": "a } brace inside a string"}'
        result = extract(text, strategies=["balanced_scan"])
        self.assertTrue(result.success)
        self.assertEqual(result.value["msg"], "a } brace inside a string")


class TestErrors(unittest.TestCase):
    def test_extract_non_string_raises(self):
        with self.assertRaises(TypeError):
            extract(123)  # type: ignore[arg-type]

    def test_extract_unknown_strategy_raises(self):
        with self.assertRaises(ValueError):
            extract("x", strategies=["does_not_exist"])

    def test_extract_all_non_string_raises(self):
        with self.assertRaises(TypeError):
            extract_all(None)  # type: ignore[arg-type]


class TestExtractAll(unittest.TestCase):
    def test_extract_all_multiple_objects(self):
        results = extract_all('First: {"a":1} then {"b":2}')
        self.assertEqual([r.value for r in results], [{"a": 1}, {"b": 2}])

    def test_extract_all_empty(self):
        self.assertEqual(extract_all("no json here"), [])

    def test_extract_all_preserves_order_with_mixed_types(self):
        # Regression: arrays interleaved with objects were previously dropped.
        text = 'First: {"a":1} then [10, 20] then {"b":2}'
        results = extract_all(text)
        self.assertEqual([r.value for r in results], [{"a": 1}, [10, 20], {"b": 2}])

    def test_extract_all_array_before_object(self):
        results = extract_all('[1,2,3] and {"x":1}')
        self.assertEqual([r.value for r in results], [[1, 2, 3], {"x": 1}])

    def test_extract_all_does_not_double_count_nested(self):
        results = extract_all('{"outer": {"inner": 1}}')
        self.assertEqual([r.value for r in results], [{"outer": {"inner": 1}}])


class TestFences(unittest.TestCase):
    def test_extract_fence_case_insensitive(self):
        result = extract('```JSON\n{"k": "v"}\n```', strategies=["fence_json"])
        self.assertTrue(result.success)
        self.assertEqual(result.value, {"k": "v"})

    def test_bare_fence_ignores_language_tag(self):
        # A ```python fence must not have its language tag parsed as JSON.
        result = extract("```python\nprint(1)\n```", strategies=["fence_bare"])
        self.assertFalse(result.success)

    def test_bare_fence_does_not_consume_json_tag(self):
        # Bare strategy should not mistakenly capture "json" as part of payload.
        result = extract('```json\n{"k":1}\n```', strategies=["fence_bare"])
        self.assertFalse(result.success)


class TestMeta(unittest.TestCase):
    def test_version_is_string(self):
        self.assertIsInstance(__version__, str)


if __name__ == "__main__":
    unittest.main()
