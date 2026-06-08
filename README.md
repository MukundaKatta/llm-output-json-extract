# llm-output-json-extract

Extract the first (or every) valid JSON object/array from messy LLM output text.

Large language models love to wrap JSON in prose, Markdown code fences, and
explanations ("Sure! Here is the JSON you asked for:"). This tiny,
**zero-dependency** library pulls clean JSON back out using a short, ordered set
of strategies.

- Zero dependencies (standard library only)
- Python 3.10+
- Type-hinted and ships a `py.typed` marker
- Handles ```` ```json ```` fences, bare ```` ``` ```` fences, and raw
  brace/bracket scanning
- String-aware brace matching (braces inside JSON string literals don't break
  balancing)

## Installation

```bash
pip install llm-output-json-extract
```

Or install the latest from source:

```bash
pip install git+https://github.com/MukundaKatta/llm-output-json-extract.git
```

## Quick start

```python
from llm_output_json_extract import extract

text = """Sure! Here is the data you asked for:

```json
{"name": "Alice", "age": 30, "tags": ["a", "b"]}
```

Let me know if you need anything else."""

result = extract(text)
print(result.success)   # True
print(result.value)     # {'name': 'Alice', 'age': 30, 'tags': ['a', 'b']}
print(result.strategy)  # 'fence_json'
print(result.raw)       # '{"name": "Alice", "age": 30, "tags": ["a", "b"]}'
```

When you just want the value (or a fallback):

```python
from llm_output_json_extract import extract_value

value = extract_value('The result is {"ok": true}.', default={})
# {'ok': True}

value = extract_value("model refused to answer", default={"error": "no json"})
# {'error': 'no json'}
```

Extract every JSON value in the text, in document order:

```python
from llm_output_json_extract import extract_all

text = 'First {"a": 1} then [10, 20] then {"b": 2}.'
print([r.value for r in extract_all(text)])
# [{'a': 1}, [10, 20], {'b': 2}]
```

## How extraction works

`extract` tries these strategies in order and returns on the first one that
yields valid JSON:

| Strategy        | What it does                                                        |
| --------------- | ------------------------------------------------------------------- |
| `fence_json`    | Parses the contents of a ```` ```json ... ``` ```` fenced block.    |
| `fence_bare`    | Parses the contents of a plain ```` ``` ... ``` ```` fenced block.  |
| `balanced_scan` | Scans for the first balanced `{ ... }` or `[ ... ]` block in the text. |

The default order is `("fence_json", "fence_bare", "balanced_scan")`, which is
also exported as `DEFAULT_STRATEGIES`. You can pass your own ordered subset:

```python
# Only ever trust fenced JSON blocks:
extract(text, strategies=["fence_json"])

# Skip fences entirely and just scan for brace/bracket blocks:
extract(text, strategies=["balanced_scan"])
```

`balanced_scan` always returns the **earliest-starting** balanced block,
whether it is an object or an array, so document order is preserved when a
response mixes the two.

## API reference

### `extract(text, strategies=None) -> ExtractResult`

Return an `ExtractResult` for the first valid JSON value found.

- `text` (`str`): the text to search.
- `strategies` (`list[str] | None`): ordered strategy names to try; defaults to
  `DEFAULT_STRATEGIES`. Valid names: `"fence_json"`, `"fence_bare"`,
  `"balanced_scan"`.
- Raises `TypeError` if `text` is not a string, and `ValueError` if
  `strategies` contains an unknown name.

### `extract_all(text) -> list[ExtractResult]`

Return one `ExtractResult` per JSON object/array found, in document order.
Nested blocks are not double-counted (the scan resumes after each match).
Raises `TypeError` if `text` is not a string.

### `extract_value(text, default=None, strategies=None) -> Any`

Convenience wrapper that returns the parsed value, or `default` when nothing is
found.

### `ExtractResult`

A dataclass with the following attributes:

| Attribute  | Type            | Description                                        |
| ---------- | --------------- | -------------------------------------------------- |
| `value`    | `Any`           | Parsed object/array, or `None` on failure.         |
| `raw`      | `str \| None`   | The exact matched JSON substring, or `None`.       |
| `strategy` | `str`           | Strategy that succeeded, or `"none"` on failure.   |
| `success`  | `bool`          | Whether extraction succeeded.                      |

`ExtractResult` is truthy when `success` is `True`, so you can write:

```python
result = extract(text)
if result:
    use(result.value)
```

## Notes and limitations

- Only JSON **objects** and **arrays** are extracted. Bare scalars such as
  `42`, `"hi"`, or `true` are intentionally ignored, because they appear far
  too often in ordinary prose to be reliable signals.
- `balanced_scan` requires the JSON to be syntactically complete; truncated
  output (for example a response cut off mid-object) will not match.

## Development

This project has no third-party runtime or test dependencies. Run the test
suite with the standard library test runner:

```bash
python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
