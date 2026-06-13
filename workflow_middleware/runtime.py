"""The workflow runtime: the injected primitives and per-run orchestration state.

Defines the primitives the model-written script sees -- ``agent`` / ``parallel``
/ ``pipeline`` / ``phase`` / ``log`` plus ``args`` / ``budget`` -- and the
``Runtime`` that holds per-run state: the leaf backend, the concurrency
``asyncio.Semaphore``, the lifetime agent cap, the ``Budget``, the verbatim
``args``, and accumulated progress/log events.

The model's script sees ONLY these primitives -- never ``@task`` / ``@entrypoint``.
The ``@task`` seam lives in ``executor.py`` (kept isolated there so the asyncio
fallback is a one-spot change), so this module imports no langgraph symbols.

``Runtime.agent`` is the ONE place a single leaf call happens: the executor
injects a leaf runner (its ``@task``-wrapped call, or a plain coroutine in the
fallback engine) which this runtime awaits. The Semaphore is a live handle and
stays on the host-side ``Runtime`` instance -- it is never returned from a
``@task`` (msgpack constraint) and is never serialized.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Awaitable, Iterable

    from workflow_middleware.config import WorkflowConfig
    from workflow_middleware.leaves import LeafBackend, LeafResult


# Public alias for the optional progress event sink wired into ``Runtime``.
# A plain SYNC callable; a host (e.g. a WebSocket server) typically pushes the
# event dict onto a queue. It must never raise -- ``Runtime._emit`` guards it.
EventSink = Callable[[dict[str, Any]], None]


# --- Exceptions ---


class BudgetExceeded(Exception):
    """Raised from inside the script when ``budget.total`` is reached."""


class AgentCapExceeded(Exception):
    """Raised when the lifetime agent cap (``config.max_agents_total``) is hit."""


# --- Concurrency resolver ---


def _resolve_concurrency(config: WorkflowConfig) -> int:
    """Resolve the concurrent-``agent()`` cap from config.

    Honors ``config.max_concurrency`` when set; otherwise defaults to
    ``min(16, os.cpu_count() - 2)`` with a floor of 1.
    """
    if config.max_concurrency is not None:
        return config.max_concurrency
    return max(1, min(16, (os.cpu_count() or 3) - 2))


# --- Budget ---


class Budget:
    """Token ceiling exposed to the script as ``budget``.

    Tracks tokens spent across all leaf agents in one run. When ``total`` is
    ``None`` the budget is unlimited and never raises.

    ``__slots__`` makes the instance read-only from the script's point of
    view: without it ``budget.spent = lambda: 0`` (a public, non-underscore
    assignment the AST guard allows) would shadow the method on the instance
    and silently disable the token ceiling.
    """

    __slots__ = ("_spent", "_total")

    def __init__(self, total: int | None) -> None:
        self._total = total
        self._spent = 0

    @property
    def total(self) -> int | None:
        """The lifetime token ceiling, or ``None`` for unlimited."""
        return self._total

    def spent(self) -> int:
        """Total tokens aggregated from leaf usage so far."""
        return self._spent

    def remaining(self) -> int | None:
        """Tokens left before the ceiling, or ``None`` when unlimited."""
        if self._total is None:
            return None
        return self._total - self._spent

    def _add(self, tokens: int) -> None:
        """Accumulate ``tokens`` into the spend counter (called after each leaf)."""
        self._spent += tokens


# --- Runtime ---


class Runtime:
    """Per-run orchestration state and the primitive implementations.

    Holds the leaf backend, the concurrency Semaphore, the lifetime agent
    counter, the Budget, the verbatim ``args``, and accumulated progress/log
    events. The ``agent`` method is the ONE place a leaf call happens; the
    executor wraps it in a ``@task`` for memoization/resume.
    """

    def __init__(
        self,
        *,
        backend: LeafBackend,
        args: Any,
        config: WorkflowConfig,
        event_sink: EventSink | None = None,
    ) -> None:
        self._backend = backend
        self._args = args
        self._config = config
        self._event_sink = event_sink

        # Concurrency cap is OURS: a live Semaphore handle, host-side only.
        self._concurrency = _resolve_concurrency(config)
        self._semaphore = asyncio.Semaphore(self._concurrency)

        # Lifetime agent cap.
        self._max_agents_total = config.max_agents_total
        self._agents_spawned = 0

        # Token budget.
        self._budget = Budget(config.budget.total)

        # Progress accounting.
        self._phases: list[str] = []
        self._logs: list[str] = []

        # The leaf runner injected by the executor. By default a leaf call goes
        # straight to ``backend.run``; the executor overrides this with its
        # ``@task``-wrapped call (PRIMARY) or a plain coroutine (FALLBACK) so the
        # memoization seam stays isolated to executor.py.
        self._leaf_runner: Callable[..., Awaitable[LeafResult]] = self._default_leaf_runner

        # Exception types that parallel()/pipeline() must NOT map to None.
        # Set by the executor (it owns the langgraph imports): the engine's
        # interrupt/bubble-up signal and the determinism-guard violation are
        # control flow for the whole run, not a per-item failure.
        self._propagate: tuple[type[BaseException], ...] = ()

    # --- leaf-runner seam (set by the executor) ---

    async def _default_leaf_runner(
        self,
        prompt: str,
        schema: Any | None,
        agent_type: str | None,
        label: str | None,
    ) -> LeafResult:
        """Default leaf runner: call the backend directly.

        The executor overrides ``self._leaf_runner`` with its ``@task``-wrapped
        call so each leaf is checkpointed/memoized; this default is used when no
        such runner is installed (e.g. the direct-``Runtime`` unit tests).
        """
        return await self._backend.run(
            prompt,
            schema=schema,
            agent_type=agent_type,
            label=label,
        )

    # --- progress event sink (optional, host-side streaming) ---

    def _emit(self, event: dict[str, Any]) -> None:
        """Forward one progress event to the optional sink; never raise.

        A no-op when no sink is installed. A sink that raises is swallowed: a
        broken observability sink must never break or abort a workflow run.
        """
        if self._event_sink is None:
            return
        with contextlib.suppress(Exception):  # a broken sink must not break the run
            self._event_sink(event)

    # --- injected primitives ---

    async def agent(
        self,
        prompt: str,
        schema: Any | None = None,
        agent_type: str | None = None,
        label: str | None = None,
    ) -> Any:
        """Run a single leaf agent and return its result.

        Acquires the Semaphore (concurrency cap); checks/increments the lifetime
        agent cap (raises :class:`AgentCapExceeded` past the cap); runs the leaf
        via the injected leaf runner; aggregates its token usage into the Budget
        (raises :class:`BudgetExceeded` once ``budget.total`` is reached); and
        returns the validated structured object when ``schema`` is given, else the
        leaf's final text.

        NOTE: the error->None policy is applied by :meth:`parallel` /
        :meth:`pipeline` wrappers, NOT here -- a bare ``await agent(...)``
        propagates the exception.
        """
        # An exhausted budget refuses new spawns up front, so a script that
        # catches BudgetExceeded (or a parallel() that maps it to None) cannot
        # keep paying for leaves past the ceiling.
        self._check_budget()

        # Lifetime agent cap is checked before acquiring the semaphore so an
        # over-cap spawn fails fast without consuming a concurrency slot.
        if self._agents_spawned >= self._max_agents_total:
            raise AgentCapExceeded(
                f"agent cap of {self._max_agents_total} reached "
                f"(config.max_agents_total)"
            )
        self._agents_spawned += 1

        agent_id = f"a{self._agents_spawned}"
        current_phase = self._phases[-1] if self._phases else None
        self._emit(
            {
                "type": "agent_start",
                "id": agent_id,
                "label": label,
                "agent_type": agent_type,
                "phase": current_phase,
                "prompt": prompt,
            }
        )

        try:
            async with self._semaphore:
                # Re-check once a slot is free: calls queued behind the semaphore
                # (e.g. a wide parallel()) may find the budget spent meanwhile.
                self._check_budget()
                result: LeafResult = await self._leaf_runner(
                    prompt,
                    schema,
                    agent_type,
                    label,
                )
        except BaseException as exc:
            # Always close the agent_start with an agent_end so a live view
            # never shows a leaf "running" forever after it failed.
            self._emit(
                {
                    "type": "agent_end",
                    "id": agent_id,
                    "label": label,
                    "phase": current_phase,
                    "tokens": 0,
                    "text": "",
                    "structured": None,
                    "error": repr(exc),
                }
            )
            raise

        # Aggregate usage into the budget and report the leaf, then enforce
        # the ceiling (the leaf did run, so observers see its real output).
        self._budget._add(result.tokens)
        self._emit(
            {
                "type": "agent_end",
                "id": agent_id,
                "label": label,
                "phase": current_phase,
                "tokens": result.tokens,
                "text": result.text,
                "structured": result.structured,
                "error": None,
            }
        )
        self._check_budget()

        if schema is not None:
            return result.structured
        return result.text

    async def parallel(
        self,
        thunks: Iterable[Callable[[], Awaitable[Any]]],
    ) -> list[Any]:
        """Run ``thunks`` concurrently with a BARRIER and collect all results.

        Gathers every thunk; a thunk that raises maps to ``None`` in its slot.
        Implemented with ``return_exceptions=True`` so a single failure never
        aborts the barrier.
        """
        coros = [self._guarded_thunk(thunk) for thunk in thunks]
        return await asyncio.gather(*coros)

    async def pipeline(
        self,
        items: Iterable[Any],
        *stages: Callable[[Any, Any, int], Awaitable[Any] | Any],
    ) -> list[Any]:
        """Run each item through every stage independently -- NO barrier.

        For each item, schedules an independent coroutine that threads it through
        every stage as ``stage(prev_result, item, index)``; the first stage
        receives the ORIGINAL ITEM as ``prev_result`` (matching Claude Code's
        Workflow contract). A stage that raises drops THAT item to ``None``
        (remaining stages skipped). Results are gathered across items in input
        order.
        """
        materialized = list(items)
        coros = [
            self._run_stages(item, index, stages)
            for index, item in enumerate(materialized)
        ]
        return await asyncio.gather(*coros)

    def phase(self, title: str) -> None:
        """Record a progress group (a named phase) for the run summary."""
        self._phases.append(title)
        self._emit({"type": "phase", "index": len(self._phases) - 1, "title": title})

    def log(self, message: str) -> None:
        """Append a progress line to the run log."""
        self._logs.append(message)
        self._emit({"type": "log", "message": message})

    @property
    def args(self) -> Any:
        """The verbatim ``run_workflow`` arg passed to the script."""
        return self._args

    @property
    def budget(self) -> Budget:
        """The run's :class:`Budget` instance."""
        return self._budget

    # --- executor integration ---

    def injected_globals(self) -> dict[str, Any]:
        """Return the primitive dict the executor merges into exec globals.

        Binds ``agent`` / ``parallel`` / ``pipeline`` / ``phase`` / ``log`` /
        ``args`` / ``budget`` to this instance.
        """
        return {
            "agent": self.agent,
            "parallel": self.parallel,
            "pipeline": self.pipeline,
            "phase": self.phase,
            "log": self.log,
            "args": self._args,
            "budget": self._budget,
        }

    def summary(self) -> dict[str, Any]:
        """Return ``{agents_spawned, tokens_spent, phases, logs}`` for the event."""
        return {
            "agents_spawned": self._agents_spawned,
            "tokens_spent": self._budget.spent(),
            "phases": list(self._phases),
            "logs": list(self._logs),
        }

    # --- private helpers ---

    def _check_budget(self) -> None:
        """Raise :class:`BudgetExceeded` if the token ceiling is already reached."""
        total = self._budget.total
        if total is not None and self._budget.spent() >= total:
            raise BudgetExceeded(
                f"token budget of {total} reached "
                f"(spent {self._budget.spent()})"
            )

    async def _guarded_thunk(
        self,
        thunk: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Run one ``parallel`` thunk, mapping any raise (incl. invocation) to None."""
        try:
            return await thunk()
        except self._propagate:
            raise
        except Exception:
            return None

    async def _run_stages(
        self,
        item: Any,
        index: int,
        stages: tuple[Callable[[Any, Any, int], Awaitable[Any] | Any], ...],
    ) -> Any:
        """Thread one item through every stage; a stage raising drops it to None.

        Calls each ``stage(prev_result, item, index)`` in order, awaiting the
        result when it is awaitable. The first stage sees the original ``item``
        as ``prev_result``. On any exception the item is dropped (``None``
        returned, later stages skipped).
        """
        prev: Any = item
        try:
            for stage in stages:
                outcome = stage(prev, item, index)
                if asyncio.iscoroutine(outcome):
                    outcome = await outcome
                prev = outcome
            return prev
        except self._propagate:
            raise
        except Exception:
            return None
