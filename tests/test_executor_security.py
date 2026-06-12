"""Security and determinism tests for ``workflow_middleware.executor``.

Covers the executor's four hardening surfaces:

* ``TestReducedBuiltins`` -- the exec'd script cannot reach ``open`` /
  ``__import__`` / ``eval`` / ``exec`` / ``compile`` / ``os`` / ``sys`` (each
  raises ``NameError`` / ``_ForbiddenCall``), and :func:`build_reduced_builtins`
  keys equal the pinned allow-list exactly (regression-locks the set).
* ``TestForbiddenCalls`` -- a script that reads the clock, draws from the RNG,
  or constructs a no-arg ``date`` / ``datetime`` raises (the injected
  sentinels); a literal ``args["as_of"]`` timestamp passthrough is allowed.
* ``TestMetaRejection`` -- :func:`extract_meta` rejects a ``Name``, ``Call``,
  f-string (``JoinedStr``), comprehension, ``**``-unpacking, and a conditional
  expression inside ``meta`` (each raises :class:`MetaError`); missing
  ``name`` / ``description`` raises; a valid pure-literal meta round-trips.
* ``TestNoMain`` -- a script without ``async def main()`` (or with a sync
  ``def main()``) raises :class:`ScriptError`; a valid script runs and returns
  ``main()``'s result.
"""

from __future__ import annotations

import pytest

from workflow_middleware.config import BudgetConfig, WorkflowConfig
from workflow_middleware.executor import (
    MetaError,
    ScriptError,
    SecurityError,
    _ForbiddenCall,
    build_reduced_builtins,
    extract_meta,
    run_workflow_script,
)
from workflow_middleware.leaves import FakeLeafBackend

# --- The pinned reduced-builtins allow-list (the contract; see executor.py) ---

ALLOWED_BUILTINS: frozenset[str] = frozenset(
    {
        "len",
        "range",
        "enumerate",
        "sorted",
        "reversed",
        "min",
        "max",
        "sum",
        "abs",
        "round",
        "zip",
        "map",
        "filter",
        "all",
        "any",
        "list",
        "dict",
        "set",
        "tuple",
        "frozenset",
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "complex",
        "repr",
        "isinstance",
        "issubclass",
        "hasattr",
        "print",
        "Exception",
        "ValueError",
        "KeyError",
        "IndexError",
        "TypeError",
        "StopIteration",
        "StopAsyncIteration",
        "True",
        "False",
        "None",
    }
)

FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "__import__",
        "import",
        "open",
        "eval",
        "exec",
        "compile",
        "input",
        "globals",
        "locals",
        "vars",
        "dir",
        "help",
        "breakpoint",
        "memoryview",
        "getattr",
        "setattr",
        "type",
    }
)


def _script(body: str, *, meta: str | None = None) -> str:
    """Build a runnable workflow script: a literal ``meta`` then ``main`` body.

    ``body`` is the indented body of ``async def main():``. ``meta`` overrides
    the default valid literal block when a test needs a custom one.
    """
    meta_block = meta if meta is not None else (
        'meta = {\n'
        '    "name": "t",\n'
        '    "description": "test script",\n'
        '}\n'
    )
    indented = "\n".join("    " + line if line else line for line in body.splitlines())
    return f"{meta_block}\nasync def main():\n{indented}\n"


async def _run(script: str, *, args: object = None):
    """Run ``script`` against the offline FakeLeafBackend and return its result."""
    result, _summary = await run_workflow_script(
        script,
        args=args,
        backend=FakeLeafBackend(),
        config=WorkflowConfig(),
        thread_id="test-thread",
    )
    return result


# --- Reduced builtins -----------------------------------------------------


class TestReducedBuiltins:
    def test_allow_list_is_pinned_exactly(self) -> None:
        keys = set(build_reduced_builtins().keys())
        assert keys == set(ALLOWED_BUILTINS), (
            "reduced builtins drifted from the pinned allow-list: "
            f"missing={set(ALLOWED_BUILTINS) - keys}, extra={keys - set(ALLOWED_BUILTINS)}"
        )

    def test_forbidden_names_are_absent(self) -> None:
        keys = set(build_reduced_builtins().keys())
        for name in FORBIDDEN_BUILTINS:
            assert name not in keys, f"{name!r} must not be in the reduced builtins"

    @pytest.mark.parametrize("name", ["open", "__import__", "eval", "exec", "compile", "os", "sys"])
    async def test_dangerous_name_unreachable(self, name: str) -> None:
        # Reference (not call) the name so the failure is the lookup itself.
        script = _script(f"x = {name}\nreturn x")
        with pytest.raises((NameError, _ForbiddenCall, ScriptError)):
            await _run(script)

    async def test_import_statement_rejected(self) -> None:
        # ``import`` is a statement; with __import__ removed it must not work.
        script = _script("import os\nreturn 1")
        with pytest.raises((NameError, _ForbiddenCall, ScriptError, ImportError)):
            await _run(script)

    @pytest.mark.parametrize(
        "top_level",
        ["import os", "x = 1 / 0", "t = time.time()", "y = undefined_name"],
    )
    async def test_module_level_failure_is_script_error(self, top_level: str) -> None:
        # Statements outside main() run at exec time; their failures must
        # surface as the documented ScriptError, not a raw ImportError etc.
        script = _script("return 1").replace("\nasync def main", f"\n{top_level}\nasync def main", 1)
        with pytest.raises(ScriptError):
            await _run(script)


# --- Dunder-traversal escape (the AST introspection guard) ----------------


class TestIntrospectionGuard:
    """The classic ``().__class__.__subclasses__()`` breakout chains and the
    ``getattr(type(x), "__globals__")`` dynamic variant must be rejected — the
    reduced builtins alone cannot stop raw attribute bytecode, so the AST guard
    must (regression-locks the sandbox hardening)."""

    @pytest.mark.parametrize(
        "expr",
        [
            "().__class__.__bases__[0].__subclasses__()",
            "(1).__class__.__mro__",
            "x = []\nx.__class__",
            "main.__globals__",
            "().__class__.__base__.__subclasses__()",
        ],
    )
    async def test_dunder_attribute_access_rejected(self, expr: str) -> None:
        script = _script(f"y = {expr}\nreturn 1") if "\n" not in expr else _script(f"{expr}\nreturn 1")
        with pytest.raises(SecurityError):
            await _run(script)

    @pytest.mark.parametrize("name", ["__builtins__", "__import__", "__loader__"])
    async def test_dunder_name_reference_rejected(self, name: str) -> None:
        script = _script(f"z = {name}\nreturn 1")
        with pytest.raises(SecurityError):
            await _run(script)

    async def test_getattr_type_unavailable_for_dynamic_escape(self) -> None:
        # Even without dunder literals, the dynamic primitives are gone.
        for name in ("getattr", "type", "setattr"):
            script = _script(f"f = {name}\nreturn 1")
            with pytest.raises((NameError, _ForbiddenCall, ScriptError)):
                await _run(script)

    @pytest.mark.parametrize(
        "expr",
        [
            "budget._total = None",          # disable the token ceiling
            "budget._spent = 0",             # reset the spend counter
            "budget._add(-999999)",          # poison the counter negative
            "x = budget._total",             # read a private attr
        ],
    )
    async def test_private_attr_mutation_rejected(self, expr: str) -> None:
        # Single-underscore "private" attrs of injected objects (e.g. the live
        # budget) must be unreachable, else a script defeats the hard token cap.
        script = _script(f"{expr}\nreturn 1")
        with pytest.raises(SecurityError):
            await _run(script)

    @pytest.mark.parametrize(
        "expr",
        [
            'x = "{0.__func__.__globals__[os].environ}".format(agent)',
            'x = "{a.__func__}".format_map({"a": agent})',
            'f = "{0}".format\nx = f(1)',
        ],
    )
    async def test_str_format_attribute_traversal_rejected(self, expr: str) -> None:
        # str.format resolves `{0.attr[key]}` fields with real attribute/item
        # lookups at runtime, bypassing the AST dunder check (the dunders live
        # inside a string literal). Unblocked, this leaked os.environ secrets.
        script = _script(f"{expr}\nreturn x")
        with pytest.raises(SecurityError):
            await _run(script)

    async def test_generator_frame_walk_rejected(self) -> None:
        # A running generator's frame links back to the caller chain, whose
        # host-module f_globals hold the real __builtins__ (-> __import__).
        body = (
            "def g():\n"
            "    yield holder[0].gi_frame.f_back\n"
            "holder = [None]\n"
            "holder[0] = g()\n"
            "for f in holder[0]:\n"
            "    break\n"
            "while f is not None:\n"
            "    b = f.f_globals.get('__builtins__')\n"
            "    if isinstance(b, dict) and '__import__' in b:\n"
            "        return b['__import__']('os').getcwd()\n"
            "    f = f.f_back\n"
            "return 'no-escape'"
        )
        with pytest.raises(SecurityError):
            await _run(_script(body))

    @pytest.mark.parametrize(
        "expr",
        [
            "x = main().cr_frame",
            "x = (i for i in []).gi_code",
            "x = e.tb_frame",
            "x = e.tb_next",
            "x = fr.f_locals",
            "x = fr.f_builtins",
        ],
    )
    async def test_frame_and_code_attributes_rejected(self, expr: str) -> None:
        with pytest.raises(SecurityError):
            await _run(_script(f"{expr}\nreturn 1"))

    @pytest.mark.parametrize(
        "pattern",
        ["int(__class__=c)", "int(_x=c)", "int(gi_frame=c)", "int(real=0, __class__=c)"],
    )
    async def test_match_class_keyword_introspection_rejected(self, pattern: str) -> None:
        # `case C(attr=x)` is a getattr in disguise; it reached `__class__`
        # (and so on to `__traceback__` etc.) without any Attribute node.
        body = f"c = None\nmatch 1:\n    case {pattern}:\n        pass\nreturn repr(c)"
        with pytest.raises(SecurityError):
            await _run(_script(body))

    async def test_match_class_public_keyword_allowed(self) -> None:
        body = "match 3:\n    case int(real=r):\n        return r\nreturn None"
        assert await _run(_script(body)) == 3

    async def test_fstring_formatting_still_allowed(self) -> None:
        script = _script('n = 3\nreturn f"{n} items"')
        assert await _run(script) == "3 items"

    @pytest.mark.parametrize(
        "expr",
        ["budget.spent = lambda: 0", "budget.remaining = lambda: 10**9", "budget.total = None"],
    )
    async def test_public_budget_methods_cannot_be_overridden(self, expr: str) -> None:
        # Shadowing a public method on the instance used to report spent()==0
        # and so defeat the token ceiling (and falsify the run summary).
        with pytest.raises(ScriptError) as excinfo:
            await run_workflow_script(
                _script(f"{expr}\nfor i in range(5):\n    await agent('0123456789')\nreturn 1"),
                args=None,
                backend=FakeLeafBackend(),
                config=WorkflowConfig(budget=BudgetConfig(total=15)),
                thread_id="budget-override",
            )
        assert isinstance(excinfo.value.__cause__, AttributeError)

    async def test_public_budget_api_is_allowed(self) -> None:
        # The public budget surface (no leading underscore) must still work.
        script = _script("t = budget.total\nr = budget.remaining()\ns = budget.spent()\nreturn s")
        assert await _run(script) == 0

    async def test_dunder_inside_string_literal_is_allowed(self) -> None:
        # A prompt string mentioning a dunder must NOT trip the guard.
        script = _script('note = "call __init__ first"\nreturn note')
        assert await _run(script) == "call __init__ first"

    def test_security_error_is_a_script_error(self) -> None:
        # Existing ``except ScriptError`` handlers still catch the security case.
        assert issubclass(SecurityError, ScriptError)


# --- Forbidden nondeterministic calls -------------------------------------


class TestForbiddenCalls:
    async def test_clock_reader_raises(self) -> None:
        script = _script("return time.time()")
        with pytest.raises((_ForbiddenCall, NameError, ScriptError)):
            await _run(script)

    async def test_rng_raises(self) -> None:
        script = _script("return random.random()")
        with pytest.raises((_ForbiddenCall, NameError, ScriptError)):
            await _run(script)

    async def test_no_arg_date_raises(self) -> None:
        script = _script("return datetime.now()")
        with pytest.raises((_ForbiddenCall, NameError, ScriptError)):
            await _run(script)

    @pytest.mark.parametrize(
        "body",
        [
            "async def t():\n    return time.time()\nreturn await parallel([t])",
            "def s(prev, item, i):\n    return random.random()\nreturn await pipeline([1], s)",
        ],
    )
    async def test_forbidden_call_not_swallowed_by_combinators(self, body: str) -> None:
        # parallel()/pipeline() turn per-item errors into None; a determinism
        # violation must still fail the run instead of becoming a None slot.
        with pytest.raises(ScriptError, match="forbidden"):
            await _run(_script(body))

    async def test_as_of_timestamp_passthrough_allowed(self) -> None:
        # A timestamp threaded through args is a pure literal value -- allowed.
        script = _script('return {"as_of": args["as_of"]}')
        result = await _run(script, args={"as_of": "2026-05-31T00:00:00Z"})
        assert result == {"as_of": "2026-05-31T00:00:00Z"}


# --- meta literal extraction ----------------------------------------------


class TestMetaRejection:
    def test_valid_pure_literal_round_trips(self) -> None:
        script = (
            'meta = {\n'
            '    "name": "demo",\n'
            '    "description": "a demo workflow",\n'
            '    "phases": [{"title": "A", "steps": [1, 2, 3]}],\n'
            '    "nested": {"k": ["v", {"deep": True}]},\n'
            '}\n'
            '\nasync def main():\n    return 1\n'
        )
        meta = extract_meta(script)
        assert meta["name"] == "demo"
        assert meta["description"] == "a demo workflow"
        assert meta["phases"] == [{"title": "A", "steps": [1, 2, 3]}]
        assert meta["nested"] == {"k": ["v", {"deep": True}]}

    def test_rejects_name(self) -> None:
        script = 'NAME = "x"\nmeta = {"name": NAME, "description": "d"}\n'
        with pytest.raises(MetaError):
            extract_meta(script)

    def test_rejects_call(self) -> None:
        script = 'meta = {"name": str(1), "description": "d"}\n'
        with pytest.raises(MetaError):
            extract_meta(script)

    def test_rejects_fstring(self) -> None:
        script = 'meta = {"name": f"x{1}", "description": "d"}\n'
        with pytest.raises(MetaError):
            extract_meta(script)

    def test_rejects_comprehension(self) -> None:
        script = 'meta = {"name": "n", "description": "d", "xs": [i for i in range(3)]}\n'
        with pytest.raises(MetaError):
            extract_meta(script)

    def test_rejects_double_star_unpacking(self) -> None:
        script = 'BASE = {"a": 1}\nmeta = {"name": "n", "description": "d", **BASE}\n'
        with pytest.raises(MetaError):
            extract_meta(script)

    def test_rejects_conditional_expression(self) -> None:
        script = 'meta = {"name": "n" if True else "m", "description": "d"}\n'
        with pytest.raises(MetaError):
            extract_meta(script)

    def test_rejects_missing_name(self) -> None:
        script = 'meta = {"description": "d"}\n'
        with pytest.raises(MetaError):
            extract_meta(script)

    def test_rejects_missing_description(self) -> None:
        script = 'meta = {"name": "n"}\n'
        with pytest.raises(MetaError):
            extract_meta(script)

    def test_rejects_no_meta(self) -> None:
        script = 'async def main():\n    return 1\n'
        with pytest.raises(MetaError):
            extract_meta(script)


# --- main() shape + valid run ---------------------------------------------


class TestNoMain:
    async def test_missing_main_raises(self) -> None:
        script = 'meta = {"name": "n", "description": "d"}\n'
        with pytest.raises(ScriptError):
            await _run(script)

    async def test_sync_main_rejected(self) -> None:
        script = 'meta = {"name": "n", "description": "d"}\n\ndef main():\n    return 1\n'
        with pytest.raises(ScriptError):
            await _run(script)

    async def test_valid_script_returns_main_result(self) -> None:
        script = _script('return {"ok": True, "value": 42}')
        result = await _run(script)
        assert result == {"ok": True, "value": 42}

    async def test_valid_script_can_call_agent(self) -> None:
        script = _script('out = await agent("hello")\nreturn out')
        result = await _run(script)
        # FakeLeafBackend returns the stable "[leaf] " transform as final text.
        assert isinstance(result, str)
        assert "hello" in result
