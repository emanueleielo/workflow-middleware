# Contributing

Thanks for your interest in `workflow-middleware`.

## Dev setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,anthropic]"
```

## Before opening a PR

The CI runs exactly these three and they must all pass:

```bash
ruff check .          # lint + import order
mypy workflow_middleware   # strict type-check
pytest -q             # full suite (offline; uses FakeLeafBackend)
```

The test suite runs entirely offline — no API key required. Tests that would
hit a real model use `FakeLeafBackend`.

## Guidelines

- **Security-sensitive code** lives in `executor.py` (the reduced-builtins
  allow-list, the AST introspection guard) and `sandbox.py`. Any change there
  must come with a regression test in `tests/test_executor_security.py`. The
  allow-list is pinned by `test_allow_list_is_pinned_exactly` — update the test
  *and* explain why in the PR.
- **Match the existing style**: full docstrings, type annotations everywhere
  (the package is `py.typed` and mypy-strict).
- Keep behavioral parity with Claude Code's Workflow tool where it's
  documented; if you intentionally diverge, say so in the docstring.

## Reporting bugs / security issues

Open an issue for bugs. For security vulnerabilities, see
[SECURITY.md](SECURITY.md) — do not file them publicly.
