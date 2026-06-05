# Contributing

Thanks for your interest in contributing to **llm-output-json-extract**! This
project extracts the first valid JSON value from LLM output text, with zero
runtime dependencies. Contributions of all kinds are welcome — bug reports,
fixes, tests, and documentation.

## Getting started

1. Fork the repository and clone your fork.
2. Create a virtual environment (Python 3.10+):

   ```bash
   python -m venv .venv
   source .venv/bin/activate    # Windows: .venv\Scripts\activate
   ```

3. Install the package in editable mode with development dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -e ".[dev]"
   ```

## Development workflow

1. Create a feature branch off `main`:

   ```bash
   git checkout -b your-feature-name
   ```

2. Make your changes, keeping the package free of runtime dependencies.
3. Add or update tests under `tests/` for any behavior change.
4. Run the linter and the test suite locally before opening a pull request.

## Linting and tests

The CI pipeline runs the same checks across Python 3.10–3.13. To match it
locally:

```bash
ruff check src/ tests/
pytest -v --tb=short
```

Please make sure both commands pass before submitting your changes.

## Pull requests

- Keep pull requests focused on a single change.
- Write a clear description of what the change does and why.
- Reference any related issues.
- Ensure CI is green before requesting review.

## Reporting issues

When filing an issue, please include:

- A minimal example of the LLM output you were parsing.
- The result you expected and the result you actually got.
- Your Python version and operating system.

## License

By contributing, you agree that your contributions will be licensed under the
[MIT License](LICENSE) that covers this project.
