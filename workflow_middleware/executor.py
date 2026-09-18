"""Compile-and-execute the model-written workflow script.

Extracts ``meta`` via AST (literal-only), execs the body with INJECTED globals
+ a REDUCED ``__builtins__``, locates ``async def main()``, runs it under the
LangGraph Functional API (``@entrypoint`` over an ``@task``-wrapped leaf call,
in-memory checkpointer + ``thread_id``) for memoized resume, and returns
``main()``'s result.

The determinism guard is BEST-EFFORT, NOT A SECURITY BOUNDARY. It intercepts
the obvious nondeterministic entry points (the clock reader, the RNG, the
no-arg date/datetime constructor) BY NAME and raises on them, which blocks
ACCIDENTAL nondeterminism that would break deterministic resume. It is NOT a
sandbox: a deliberately crafted script can still bypass it via object
introspection. Hard determinism/security guarantees require the OS-level
sandbox (see ``sandbox.py`` / Phase 4 stub). Routes the exec through
``sandbox.py`` (the future OS-isolation seam) so the boundary already exists
today.

Engine wiring (see WORKFLOW_MIDDLEWARE_PLAN.md D6 and the build blueprint §7):

* **PRIMARY** — LangGraph Functional API. ``@entrypoint`` runs ``main()``;
  every leaf ``agent()`` call routes through an ``@task``, so each leaf is
  memoized + checkpointed and a paused run resumes from the last completed
  leaf. Verified to import and run (interrupt -> resume replays the prefix)
  on the installed langgraph. ``RESUME_SUPPORTED`` is ``True``.
* **FALLBACK** — if the Functional API ever fails to import, the ``@task`` /
  ``@entrypoint`` block degrades to a plain ``await main()`` under asyncio
  (the ``Runtime`` Semaphore + ``parallel``'s ``gather`` already cap
  concurrency). The seam stays isolated to ``_build_leaf_runner`` /
  ``_run_main`` so re-enabling is a one-spot change; ``RESUME_SUPPORTED`` is
  flipped to ``False``, a loud ``RuntimeWarning`` is emitted at import, and
  ``test_resume.py`` skips on the flag. Never ships code that fails to import.
"""

from __future__ import annotations

import ast
import threading
import warnings
from typing import TYPE_CHECKING, Any, NoReturn

from workflow_middleware import sandbox
from workflow_middleware.config import WorkflowConfig
from workflow_middleware.leaves import LeafBackend, LeafResult
from workflow_middleware.runtime import EventSink, Runtime

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


# ---------------------------------------------------------------------------
# Engine availability (PRIMARY = LangGraph Functional API)
# ---------------------------------------------------------------------------

RESUME_SUPPORTED: bool
"""True when the LangGraph Functional API engine is active (memoized resume).

``test_resume.py`` reads this flag and skips when it is ``False`` (the asyncio
fallback engine, where resume is a documented TODO).
"""

# The Functional API symbols are bound at runtime to either the real langgraph
# objects (PRIMARY) or to ``None`` (FALLBACK). They are typed as ``Any`` so the
# runtime-optional ``None`` binding does not collide with the imported *types*
# (mypy rejects assigning ``None`` to a class name); ``RESUME_SUPPORTED`` gates
# every use, so the only call sites are reached when the real objects are bound.
InMemorySaver: Any
entrypoint: Any
task: Any
interrupt: Any
Command: Any
GraphBubbleUp: Any

try:
    from langgraph.checkpoint.memory import InMemorySaver as _InMemorySaver
    from langgraph.errors import GraphBubbleUp as _GraphBubbleUp
    from langgraph.func import entrypoint as _entrypoint
    from langgraph.func import task as _task
    from langgraph.types import Command as _Command
    from langgraph.types import interrupt as _interrupt

    InMemorySaver = _InMemorySaver
    entrypoint = _entrypoint
    task = _task
    interrupt = _interrupt
    Command = _Command
    GraphBubbleUp = _GraphBubbleUp
    RESUME_SUPPORTED = True
except Exception as _import_error:  # pragma: no cover - fallback safety net
    # FALLBACK: the Functional API could not be imported. Degrade to a plain
    # asyncio runtime. Resume is a TODO until the engine is re-enabled.
    InMemorySaver = None
    entrypoint = None
    task = None
    interrupt = None
    Command = None
    GraphBubbleUp = None
    RESUME_SUPPORTED = False
    warnings.warn(
        "workflow_middleware.executor: LangGraph Functional API unavailable "
        f"({_import_error!r}); falling back to the plain asyncio engine. "
        "Resume/memoization is DISABLED (RESUME_SUPPORTED=False).",
        RuntimeWarning,
        stacklevel=2,
    )


# Per-thread-id checkpointer registry. The InMemorySaver holding a run's
# checkpoint MUST persist across separate run_workflow_script calls on the same
# thread_id so an interrupted run can resume from its checkpoint -- creating a
# fresh saver per call would lose the prefix and re-run from the top. Keyed by
# thread_id so distinct threads never share a checkpoint.
#
# BOUNDED to avoid an unbounded memory leak: a long-lived process with a unique
# thread_id per run would otherwise accumulate one InMemorySaver forever. The
# registry is kept in least-recently-used order (a lookup moves the thread to
# the end), so once it exceeds _MAX_CHECKPOINTERS we evict the least recently
# used entries. Eviction only loses the ability to resume a long-untouched
# interrupted run -- recently used runs (the realistic resume targets) are
# kept. A lock guards it: the sync run_workflow tool may run workflows on
# several OS threads at once.
_CHECKPOINTERS: dict[str, Any] = {}
_MAX_CHECKPOINTERS = 256
_CHECKPOINTERS_LOCK = threading.Lock()


def _get_checkpointer(thread_id: str) -> Any:
    """Return (creating if needed) the bounded per-thread checkpointer.

    Marks ``thread_id`` as most recently used and evicts the least recently
    used entries once the registry exceeds ``_MAX_CHECKPOINTERS`` so a process
    that runs forever with unique thread ids cannot leak memory.
    """
    with _CHECKPOINTERS_LOCK:
        saver = _CHECKPOINTERS.pop(thread_id, None)
        if saver is None:
            while len(_CHECKPOINTERS) >= _MAX_CHECKPOINTERS:
                # Drop the least recently used thread (front of the dict).
                _CHECKPOINTERS.pop(next(iter(_CHECKPOINTERS)))
            saver = InMemorySaver()
        _CHECKPOINTERS[thread_id] = saver
        return saver


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MetaError(ValueError):
    """``meta`` is missing, not a dict literal, or contains a non-literal node."""


class ScriptError(Exception):
    """The script failed to compile, lacks ``async def main()``, or ``main()`` raised."""


class _ForbiddenCall(Exception):
    """A nondeterministic primitive (clock / RNG / no-arg date) was called."""


# ---------------------------------------------------------------------------
# Reduced builtins (the contract test pins this exact allow-list)
# ---------------------------------------------------------------------------

# Safe names exposed inside the exec'd script. Everything that can reach the
# filesystem, the import machinery, dynamic code execution, or process/runtime
# state is deliberately omitted (see _FORBIDDEN_BUILTINS for the regression
# anchor). Keep this in sync with tests/test_executor_security.py.
_ALLOWED_BUILTINS: tuple[str, ...] = (
    # iteration / aggregation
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
    # containers / constructors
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
    # introspection (object-level only; no import/dir/vars/globals).
    # NB: getattr/setattr/type are deliberately ABSENT — combined with the
    # dunder-access AST guard (see _reject_introspection) they are the dynamic
    # half of the classic ``getattr(type(x), "__globals__")`` sandbox escape.
    "isinstance",
    "issubclass",
    "hasattr",
    # io (stdout only)
    "print",
    # exceptions / control-flow signals
    "Exception",
    "ValueError",
    "KeyError",
    "IndexError",
    "TypeError",
    "StopIteration",
    "StopAsyncIteration",
    # singletons
    "True",
    "False",
    "None",
)

# Names that MUST be absent from the reduced builtins (defense-in-depth: also a
# regression anchor for the security test). These expose import/eval/exec,
# filesystem, or process/runtime state.
_FORBIDDEN_BUILTINS: tuple[str, ...] = (
    "__import__",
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
    # Dynamic introspection: the runtime half of the dunder-traversal escape.
    "getattr",
    "setattr",
    "type",
)

# Singleton values that read as identifiers in the allow-list.
_SINGLETONS: dict[str, Any] = {"True": True, "False": False, "None": None}


def build_reduced_builtins() -> dict[str, Any]:
    """Return the reduced ``__builtins__`` mapping for exec.

    Whitelists only the names in :data:`_ALLOWED_BUILTINS`; omits
    ``__import__``, ``open``, ``eval``, ``exec``, ``compile``, ``input`` and
    anything exposing ``os`` / ``sys`` / process state. The returned mapping's
    keys are exactly the allow-list, which lets the security test regression-
    lock the set.

    Returns:
        A fresh ``{name: callable_or_value}`` dict suitable for use as the
        ``__builtins__`` entry of the exec globals.
    """
    import builtins

    reduced: dict[str, Any] = {}
    for name in _ALLOWED_BUILTINS:
        if name in _SINGLETONS:
            reduced[name] = _SINGLETONS[name]
        else:
            reduced[name] = getattr(builtins, name)
    return reduced


# ---------------------------------------------------------------------------
# Introspection guard (AST) — the static half of sandbox hardening
# ---------------------------------------------------------------------------


class SecurityError(ScriptError):
    """The script attempts dunder/introspection access used to escape the guard.

    Subclasses :class:`ScriptError` so existing ``except ScriptError`` handlers
    still catch it, while callers that care can match the security case.
    """


# Public (non-underscore) attribute names that are still escape vectors and
# must be rejected by the AST guard. ``str.format`` / ``format_map`` resolve
# ``{0.attr[key]}`` replacement fields with real attribute/item lookups at
# runtime, so a format string can walk ``__func__.__globals__`` without a
# single dunder *node* in the AST (e.g. leaking ``os.environ`` secrets).
#
# The frame / code / traceback attributes of generators, coroutines, async
# generators and tracebacks have no leading underscore, yet
# ``gen.gi_frame.f_back.f_globals["__builtins__"]["__import__"]`` climbs out of
# the script into a host module's real builtins (arbitrary code execution).
_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "format",
        "format_map",
        # generator / coroutine / async-generator internals
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "cr_origin",
        "ag_frame",
        "ag_code",
        "ag_await",
        # frame objects
        "f_back",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_code",
        "f_trace",
        # traceback objects
        "tb_frame",
        "tb_next",
    }
)


def _reject_introspection(script: str) -> None:
    """Reject scripts that reach for private/dunder attributes or dunder names.

    The reduced ``__builtins__`` removes the dynamic escape primitives
    (``getattr``/``setattr``/``type``/``__import__``...), but raw attribute
    bytecode is always available, so a script could still walk
    ``().__class__.__bases__[0].__subclasses__()`` to recover ``os`` /
    ``__builtins__``. This static pass closes that hole: it rejects ANY
    attribute access whose name starts with ``_`` — both the introspection chain
    (``__class__``, ``__bases__``, ``__mro__``, ``__subclasses__``,
    ``__globals__``, ``__builtins__``, ``__code__`` ...) AND single-underscore
    "private" attributes of the INJECTED objects (e.g. mutating the live budget
    via ``budget._total`` / ``budget._add(...)`` to defeat the token ceiling).
    The injected primitives' public API has no leading-underscore members, so
    legitimate scripts are unaffected. Bare names that are dunders
    (``__builtins__``, ``__import__``) are rejected too. Underscores inside
    string/byte literals (e.g. a prompt mentioning ``__init__``) are untouched —
    only real attribute/name nodes are inspected.

    Together with the absent dynamic builtins this turns the guard from
    "advisory" into a genuine barrier against the common breakout chains and the
    injected-object-mutation bypass. It is still NOT a substitute for the OS
    sandbox against resource exhaustion — but it removes the trivial escapes.

    Args:
        script: The full orchestration script source.

    Raises:
        SecurityError: On the first private/dunder attribute or dunder name.
        ScriptError: If the script does not parse.
    """
    try:
        tree = ast.parse(script)
    except SyntaxError as exc:
        raise ScriptError(f"workflow script failed to parse: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise SecurityError(
                f"private/dunder attribute access `.{node.attr}` is forbidden in "
                f"workflow scripts (it is the classic sandbox-escape vector and "
                f"lets a script mutate injected objects like `budget`). Use the "
                f"injected primitives' public API instead."
            )
        if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_ATTRS:
            raise SecurityError(
                f"attribute `.{node.attr}` is forbidden in workflow scripts (it "
                f"can reach interpreter internals and escape the guard; use "
                f"f-strings for text formatting)."
            )
        if isinstance(node, ast.MatchClass):
            # ``case C(attr=x)`` performs a real ``getattr(subject, "attr")``,
            # so keyword patterns are attribute access in disguise.
            for attr in node.kwd_attrs:
                if attr.startswith("_") or attr in _FORBIDDEN_ATTRS:
                    raise SecurityError(
                        f"class-pattern keyword `{attr}=` is forbidden in workflow "
                        f"scripts (it is attribute access to object internals)."
                    )
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise SecurityError(
                f"dunder name `{node.id}` is forbidden in workflow scripts "
                f"(it is the classic sandbox-escape vector)."
            )


# ---------------------------------------------------------------------------
# meta extraction (literal-only)
# ---------------------------------------------------------------------------

# AST node types permitted anywhere inside the `meta` dict literal. Anything
# else (Name, Call, JoinedStr/f-string, comprehensions, starred unpacking,
# IfExp, attribute access, ...) is rejected -> MetaError.
_META_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Dict,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Constant,
    ast.UnaryOp,  # e.g. negative numbers: -1
    ast.USub,
    ast.UAdd,
    ast.unaryop,  # operator base (covers USub/UAdd as visited children)
    ast.expr_context,  # Load/Store/Del context markers on collection nodes
)


class _MetaLiteralChecker(ast.NodeVisitor):
    """Walk a ``meta`` value subtree and reject any non-literal construct.

    Permits only the node types in :data:`_META_ALLOWED_NODES`. Explicitly
    rejects names, calls, f-strings, comprehensions, ``**``/``*`` unpacking,
    and conditional expressions with a descriptive :class:`MetaError`.
    """

    def generic_visit(self, node: ast.AST) -> None:
        if not isinstance(node, _META_ALLOWED_NODES):
            raise MetaError(
                f"meta must be a pure literal; node {type(node).__name__!r} is not allowed "
                f"(no names, calls, f-strings, comprehensions, unpacking, or conditionals)."
            )
        super().generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        # `**other` inside a dict literal shows up as a None key -> reject.
        if any(key is None for key in node.keys):
            raise MetaError("meta must not use ** dict unpacking.")
        self.generic_visit(node)


def extract_meta(script: str) -> dict[str, Any]:
    """Parse ``script`` and evaluate its top-level ``meta = {...}`` literal.

    Finds the first module-level ``meta`` assignment, validates that its value
    is a pure literal (via :class:`_MetaLiteralChecker`), and evaluates it with
    :func:`ast.literal_eval`. Rejects ``Name``, ``Call``, f-strings
    (``JoinedStr``), comprehensions, starred/``**`` unpacking and conditional
    expressions anywhere inside ``meta``. Requires string keys ``"name"`` and
    ``"description"``.

    Args:
        script: The full model-written orchestration script.

    Returns:
        The evaluated ``meta`` dict.

    Raises:
        MetaError: If ``meta`` is missing, not a dict literal, contains a
            non-literal node, or lacks the required ``name`` / ``description``
            string keys.
    """
    try:
        module = ast.parse(script)
    except SyntaxError as exc:
        raise MetaError(f"script does not parse: {exc}") from exc

    meta_value: ast.expr | None = None
    for node in module.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "meta":
                    meta_value = node.value
                    break
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "meta"
            and node.value is not None
        ):
            meta_value = node.value
        if meta_value is not None:
            break

    if meta_value is None:
        raise MetaError("script is missing a top-level `meta = {...}` assignment.")

    if not isinstance(meta_value, ast.Dict):
        raise MetaError("meta must be a dict literal.")

    _MetaLiteralChecker().visit(meta_value)

    try:
        meta = ast.literal_eval(meta_value)
    except (ValueError, SyntaxError) as exc:  # pragma: no cover - checker covers this
        raise MetaError(f"meta is not a literal: {exc}") from exc

    if not isinstance(meta, dict):  # pragma: no cover - Dict node guarantees this
        raise MetaError("meta must be a dict literal.")

    for key in ("name", "description"):
        value = meta.get(key)
        if not isinstance(value, str) or not value:
            raise MetaError(f"meta must include a non-empty string {key!r}.")

    return meta


# ---------------------------------------------------------------------------
# Determinism guard (best-effort, NOT a security boundary)
#
# DETERMINISM GUARD IS BEST-EFFORT, NOT A SECURITY BOUNDARY. The runtime
# intercepts the obvious nondeterministic entry points (the clock reader, the
# RNG, the no-argument date constructor) BY NAME and raises on them. This blocks
# ACCIDENTAL nondeterminism that would break resume. It is NOT a sandbox: a
# deliberately crafted script can still bypass it via object introspection
# (e.g. reaching the real clock through ``object.__subclasses__`` /
# ``catch_warnings`` breakout chains). Hard determinism/security guarantees
# require the OS-level sandbox (see sandbox.py / Phase 4 stub).
# ---------------------------------------------------------------------------


def _forbidden(name: str) -> Callable[..., NoReturn]:
    """Return a callable that always raises :class:`_ForbiddenCall`.

    Args:
        name: Human-readable label of the forbidden surface (for the message).

    Returns:
        A function that raises ``_ForbiddenCall`` on any call.
    """

    def _raise(*args: Any, **kwargs: Any) -> NoReturn:
        raise _ForbiddenCall(
            f"{name} is forbidden in workflow scripts (it breaks deterministic resume); "
            f"pass any needed timestamp through `args` instead."
        )

    return _raise


class _ForbiddenModule:
    """Sentinel object whose attribute access yields forbidden callables.

    BEST-EFFORT, NOT A SECURITY BOUNDARY. Stands in for ``time`` / ``random`` /
    ``datetime`` bound BY NAME so the common nondeterministic methods (``time``,
    ``now``, ``today``, ``random``, the no-arg constructor) raise
    :class:`_ForbiddenCall` instead of returning a live value. This blocks
    accidental use that would break deterministic resume; it does NOT stop a
    deliberately crafted script that reaches the real clock via object
    introspection. Real enforcement requires the OS sandbox (see sandbox.py).
    """

    def __init__(self, name: str) -> None:
        self._name = name

    def __call__(self, *args: Any, **kwargs: Any) -> NoReturn:
        # Covers the no-arg ``datetime(...)`` / ``datetime()`` constructor case.
        _forbidden(self._name)()

    def __getattr__(self, attr: str) -> Callable[..., NoReturn]:
        # Covers time.time(), datetime.now()/today(), random.random(), etc.
        # Nested attributes (datetime.datetime.now) chain through more sentinels.
        if attr in ("datetime", "date"):
            return _ForbiddenModule(f"{self._name}.{attr}")
        return _forbidden(f"{self._name}.{attr}")


def _make_determinism_globals() -> dict[str, Any]:
    """Return globals that block accidental use of the nondeterministic surfaces.

    BEST-EFFORT, NOT A SECURITY BOUNDARY. Binds ``time``, ``random`` and
    ``datetime`` to :class:`_ForbiddenModule` sentinels so these names, when
    reached BY NAME, raise instead of returning a live value. Since
    ``__import__`` is removed from the reduced builtins these names are not
    otherwise reachable, but binding them makes the intent explicit and survives
    any future expansion of the injected surface. A deliberately crafted script
    can still bypass this via object introspection; hard guarantees require the
    OS-level sandbox (see sandbox.py / Phase 4 stub).

    Returns:
        ``{"time": ..., "random": ..., "datetime": ...}`` sentinel mapping.
    """
    return {
        "time": _ForbiddenModule("time"),
        "random": _ForbiddenModule("random"),
        "datetime": _ForbiddenModule("datetime"),
    }


# ---------------------------------------------------------------------------
# Compile / locate main
# ---------------------------------------------------------------------------


def _compile_script(script: str) -> Any:
    """Compile ``script`` to a code object.

    Args:
        script: The full orchestration script.

    Returns:
        A compiled code object.

    Raises:
        ScriptError: If the script does not compile.
    """
    try:
        return compile(script, "<workflow-script>", "exec")
    except (SyntaxError, ValueError) as exc:
        raise ScriptError(f"workflow script failed to compile: {exc}") from exc


def _extract_main(exec_globals: dict[str, Any]) -> Callable[[], Awaitable[Any]]:
    """Locate and validate ``async def main()`` in the exec'd globals.

    Args:
        exec_globals: The globals dict after the script body has been exec'd.

    Returns:
        The script's ``main`` coroutine function.

    Raises:
        ScriptError: If ``main`` is missing, not callable, or not a coroutine
            function (a plain ``def main()`` is rejected).
    """
    import inspect

    main = exec_globals.get("main")
    if main is None or not callable(main):
        raise ScriptError("workflow script must define `async def main(): ...`.")
    if not inspect.iscoroutinefunction(main):
        raise ScriptError("`main` must be an async function (`async def main(): ...`).")
    main_fn: Callable[[], Awaitable[Any]] = main
    return main_fn


# ---------------------------------------------------------------------------
# Leaf-runner seam (the ONE @task boundary) + main runner
# ---------------------------------------------------------------------------


# NOTE (msgpack / LeafResult serde): only plain builtins cross the @task
# return boundary. Returning the ``LeafResult`` dataclass (or a user's pydantic
# ``schema`` instance inside it) makes langgraph's checkpoint serde log
# "Deserializing unregistered type ..." on resume, and with
# ``LANGGRAPH_STRICT_MSGPACK=true`` -- the announced future default -- such
# types are BLOCKED, which broke every resume. So the task returns a dict of
# builtins (:func:`_leaf_to_payload`) and the host rebuilds the LeafResult,
# re-validating ``structured`` against the caller's pydantic ``schema``
# (:func:`_payload_to_leaf`). User schemas are arbitrary classes, so
# registering them in an allow-list is not an option.


def _leaf_to_payload(result: LeafResult) -> dict[str, Any]:
    """Convert a :class:`LeafResult` to checkpoint-safe builtins."""
    structured = result.structured
    model_dump = getattr(structured, "model_dump", None)
    if callable(model_dump) and not isinstance(structured, type):
        structured = model_dump(mode="json")
    return {"text": result.text, "structured": structured, "tokens": result.tokens}


def _payload_to_leaf(payload: Any, schema: Any | None) -> LeafResult:
    """Rebuild a :class:`LeafResult`, re-validating against a pydantic ``schema``."""
    if isinstance(payload, LeafResult):  # pragma: no cover - defensive
        return payload
    structured = payload.get("structured")
    validate = getattr(schema, "model_validate", None)
    if structured is not None and isinstance(schema, type) and callable(validate):
        structured = validate(structured)
    return LeafResult(
        text=payload.get("text", ""),
        structured=structured,
        tokens=int(payload.get("tokens", 0) or 0),
    )


def _build_leaf_runner(
    backend: LeafBackend,
) -> Callable[[str, Any | None, str | None, str | None], Awaitable[LeafResult]]:
    """Build the leaf-call seam wired into ``Runtime.agent``.

    This is the ONE place a leaf call is wrapped for memoization. On the
    PRIMARY engine the wrapper is a langgraph ``@task`` so each leaf is
    checkpointed and replayed on resume. On the FALLBACK engine it is a plain
    coroutine (same signature), so re-enabling resume is a one-spot change.

    Only msgpack-friendly values cross this boundary: the task returns a dict
    of builtins (see :func:`_leaf_to_payload`) that is turned back into a
    :class:`LeafResult` host-side. The live ``Semaphore`` and backend client
    stay on the host-side ``Runtime`` and are never serialized.

    Args:
        backend: The leaf backend whose ``run`` performs the actual work.

    Returns:
        An awaitable ``(prompt, schema, agent_type, label) -> LeafResult``.
    """
    if RESUME_SUPPORTED:

        @task  # type: ignore[untyped-decorator]  # langgraph @task is an Any decorator
        async def _leaf_task(
            prompt: str,
            schema: Any | None,
            agent_type: str | None,
            label: str | None,
        ) -> dict[str, Any]:
            result = await backend.run(
                prompt, schema=schema, agent_type=agent_type, label=label
            )
            return _leaf_to_payload(result)

        async def leaf_task(
            prompt: str,
            schema: Any | None,
            agent_type: str | None,
            label: str | None,
        ) -> LeafResult:
            payload = await _leaf_task(prompt, schema, agent_type, label)
            return _payload_to_leaf(payload, schema)

        return leaf_task

    # FALLBACK: plain coroutine, no checkpointing. TODO(resume): when the
    # Functional API is re-enabled this becomes the @task above with no other
    # change. RESUME_SUPPORTED is already False here.
    async def _leaf_call(
        prompt: str,
        schema: Any | None,
        agent_type: str | None,
        label: str | None,
    ) -> LeafResult:
        return await backend.run(prompt, schema=schema, agent_type=agent_type, label=label)

    return _leaf_call


async def _run_main(main: Callable[[], Awaitable[Any]], thread_id: str) -> Any:
    """Run ``main()`` under the active engine and return its result.

    PRIMARY: wrap ``main()`` in an ``@entrypoint`` backed by the per-thread-id
    ``InMemorySaver`` (see :data:`_CHECKPOINTERS`) and invoke it on
    ``thread_id`` so completed leaves are memoized across interrupt -> resume.
    If the thread already has a pending interrupt (a prior run paused on
    ``interrupt(...)``), resume it with ``Command(resume=...)`` instead of
    starting fresh: the prefix (leaves that ran before the interrupt) is
    replayed from the checkpoint and only the post-interrupt work runs anew.
    FALLBACK: ``await main()`` directly.

    Args:
        main: The script's ``main`` coroutine function (closes over the
            ``Runtime`` via the injected primitives).
        thread_id: The checkpointer thread id for this run.

    Returns:
        The value returned by ``main()`` (or the ``{"__interrupt__": [...]}``
        marker if the run paused on an ``interrupt(...)``).
    """
    if RESUME_SUPPORTED:
        # Reuse (or create) the saver for this thread_id so its checkpoint
        # survives across separate run_workflow_script calls -> resume works.
        checkpointer = _get_checkpointer(thread_id)

        # langgraph @entrypoint is an Any decorator on this version, so
        # _main_entry is typed Any and its aget_state/ainvoke accept the plain
        # config dict below without a RunnableConfig cast.
        @entrypoint(checkpointer=checkpointer)  # type: ignore[untyped-decorator]
        async def _main_entry(_payload: Any) -> Any:
            return await main()

        run_config = {"configurable": {"thread_id": thread_id}}

        # If the thread paused on a prior interrupt, resume it; otherwise start
        # fresh. The entrypoint rejects a literal None payload (EmptyInputError),
        # so an empty dict is the canonical "no input" payload for a fresh run.
        state = await _main_entry.aget_state(run_config)
        if getattr(state, "next", ()):  # pending interrupt -> resume the run
            payload: Any = Command(resume=True)
        else:
            payload = {}
        return await _main_entry.ainvoke(payload, run_config)

    # FALLBACK: plain asyncio. The Runtime Semaphore + parallel's gather already
    # provide the concurrency cap; resume is a TODO (see module docstring).
    return await main()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


async def run_workflow_script(
    script: str,
    *,
    args: Any,
    backend: LeafBackend,
    config: WorkflowConfig,
    thread_id: str,
    event_sink: EventSink | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Execute ``script`` and return ``(result, summary)``.

    Pipeline:

    1. :func:`extract_meta` validates the literal ``meta`` block.
    2. Compile + exec the script body with the injected primitives + a reduced
       ``__builtins__`` + the determinism sentinels, routed through
       :func:`sandbox.run_in_sandbox` (the future OS-isolation seam).
    3. Fetch ``main`` and assert it is a coroutine function.
    4. Run ``main()`` under the LangGraph Functional API ``@entrypoint`` with an
       :class:`InMemorySaver` checkpointer and ``thread_id`` (PRIMARY), or under
       plain asyncio (FALLBACK).
    5. Return ``(main_result, runtime.summary())``.

    Args:
        script: The model-written orchestration script.
        args: The verbatim ``run_workflow`` argument, exposed as ``args``.
        backend: The leaf backend each ``agent()`` call routes through.
        config: The active :class:`WorkflowConfig`.
        thread_id: Checkpointer thread id (stable per logical run for resume).
        event_sink: Optional sync callable fed each progress event
            (``phase`` / ``log`` / ``agent_start`` / ``agent_end``) as it occurs,
            for host-side live streaming. ``None`` disables emission.

    Returns:
        A tuple of ``(main_result, summary_dict)`` where ``summary_dict`` is
        :meth:`Runtime.summary` output (agents_spawned / tokens_spent / ...).

    Raises:
        MetaError: If the ``meta`` literal is invalid.
        ScriptError: If the script fails to compile, lacks ``async def main()``,
            or ``main()`` raises.
    """
    # 1. Validate the literal meta block (raises MetaError on any violation)
    #    and reject dunder/introspection access (raises SecurityError).
    extract_meta(script)
    _reject_introspection(script)

    # Build the host-side runtime and wire its leaf seam to the (possibly
    # @task-wrapped) backend call. The Semaphore/backend live here and never
    # cross the @task boundary. (See the msgpack/LeafResult serde NOTE above:
    # no supported API silences the dataclass-serialization deprecation on the
    # pinned langgraph, so there is nothing to register here.)
    runtime = Runtime(backend=backend, args=args, config=config, event_sink=event_sink)
    runtime._leaf_runner = _build_leaf_runner(backend)
    # parallel()/pipeline() map per-item failures to None, but an interrupt()
    # (langgraph's pause signal) or a determinism violation must abort/pause
    # the whole run instead of silently becoming a None slot.
    runtime._propagate = (
        (_ForbiddenCall, GraphBubbleUp) if RESUME_SUPPORTED else (_ForbiddenCall,)
    )

    # 2. Compose exec globals: reduced builtins + determinism sentinels +
    #    the injected primitives bound to this runtime.
    exec_globals: dict[str, Any] = {"__builtins__": build_reduced_builtins()}
    exec_globals.update(_make_determinism_globals())
    exec_globals.update(runtime.injected_globals())

    # The bare `interrupt(...)` primitive is langgraph's pause/resume signal: a
    # script calls it to pause the run, and on resume on the same thread_id the
    # already-completed @task leaves are replayed from the checkpoint. It is the
    # headline resume capability, so the executor injects it directly. Only the
    # PRIMARY (Functional API) engine supports interrupt -> resume; under the
    # asyncio fallback it is unavailable (and test_resume.py skips on the flag).
    if RESUME_SUPPORTED:
        exec_globals["interrupt"] = interrupt

    code = _compile_script(script)

    # Route the compile+exec through the sandbox seam (today a no-op
    # passthrough; the future IPC-bridge boundary).
    def _exec_body() -> None:
        # Module-level statements run here (before main()); surface their
        # failures (``import os`` -> ImportError, a top-level clock read,
        # NameError, ...) as the documented ScriptError, not a raw exception.
        try:
            exec(code, exec_globals)  # noqa: S102 - reduced builtins + sandbox seam
        except _ForbiddenCall as exc:
            raise ScriptError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - surface any script-level failure
            raise ScriptError(f"workflow script body raised: {exc!r}") from exc

    sandbox.run_in_sandbox(_exec_body, config=config.sandbox)

    # 3. Locate and validate async def main().
    main = _extract_main(exec_globals)

    # 4. Run under the active engine.
    try:
        result = await _run_main(main, thread_id)
    except (MetaError, ScriptError):
        raise
    except _ForbiddenCall as exc:
        # A nondeterministic primitive (clock / RNG / no-arg date) was called
        # from inside main(); surface it as a ScriptError for a single public
        # failure type while preserving the explanatory message.
        raise ScriptError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface any script-level failure
        raise ScriptError(f"workflow main() raised: {exc!r}") from exc

    # 5. Return the result plus the run summary.
    return result, runtime.summary()
