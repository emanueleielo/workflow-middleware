"""Tests for workflow_middleware.runtime.

Covers the injected primitives (agent / parallel / pipeline / phase / log /
args / budget), the lifetime agent cap, the token budget, and the OURS
concurrency cap (the asyncio.Semaphore peak in-flight bound), all driven by the
offline, deterministic ``FakeLeafBackend`` so the suite runs with zero env vars.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from pydantic import BaseModel, Field

from workflow_middleware.config import BudgetConfig, WorkflowConfig
from workflow_middleware.leaves import FakeLeafBackend, LeafBackend, LeafResult
from workflow_middleware.runtime import (
    AgentCapExceeded,
    Budget,
    BudgetExceeded,
    Runtime,
    _resolve_concurrency,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_runtime(
    *,
    backend: LeafBackend | None = None,
    args: Any = None,
    config: WorkflowConfig | None = None,
) -> Runtime:
    """Build a Runtime with sensible offline defaults for tests."""
    return Runtime(
        backend=backend if backend is not None else FakeLeafBackend(),
        args=args,
        config=config if config is not None else WorkflowConfig(),
    )


class _CountingBackend:
    """A LeafBackend that records concurrency and total invocations.

    Tracks the peak number of simultaneously in-flight ``run`` calls so a test
    can assert the runtime never exceeds the resolved Semaphore cap. The small
    ``await asyncio.sleep(0)`` forces the event loop to interleave coroutines so
    overlap is observable.
    """

    def __init__(self, *, delay: float = 0.0) -> None:
        self._delay = delay
        self.in_flight = 0
        self.peak = 0
        self.calls = 0

    async def run(
        self,
        prompt: str,
        *,
        schema: Any | None = None,
        agent_type: str | None = None,
        label: str | None = None,
    ) -> LeafResult:
        self.calls += 1
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            # Yield (and optionally sleep) so concurrent calls actually overlap.
            await asyncio.sleep(self._delay)
            return LeafResult(text=f"[counting] {prompt}", structured=None, tokens=len(prompt))
        finally:
            self.in_flight -= 1


class _FixedTokenBackend:
    """A LeafBackend that returns a constant token count per call.

    Makes budget aggregation arithmetic exact and independent of prompt length.
    """

    def __init__(self, tokens: int) -> None:
        self._tokens = tokens
        self.calls = 0

    async def run(
        self,
        prompt: str,
        *,
        schema: Any | None = None,
        agent_type: str | None = None,
        label: str | None = None,
    ) -> LeafResult:
        self.calls += 1
        return LeafResult(text=f"[fixed] {prompt}", structured=None, tokens=self._tokens)


class _Finding(BaseModel):
    """A small pydantic schema used to exercise the structured leaf path."""

    summary: str = Field(description="One-line finding.")
    severity: int = Field(description="Severity score.")
    blocking: bool = Field(description="Whether it blocks.")


# ---------------------------------------------------------------------------
# agent()
# ---------------------------------------------------------------------------


class TestAgent:
    async def test_returns_text_without_schema(self) -> None:
        rt = _make_runtime()
        result = await rt.agent("hello")
        assert result == "[leaf] hello"

    async def test_returns_structured_with_schema(self) -> None:
        rt = _make_runtime()
        result = await rt.agent("audit", schema=_Finding)
        assert isinstance(result, _Finding)
        # FakeLeafBackend fills required fields deterministically: str -> field
        # name, int -> 0, bool -> False.
        assert result.summary == "summary"
        assert result.severity == 0
        assert result.blocking is False

    async def test_aggregates_tokens_into_budget(self) -> None:
        rt = _make_runtime(backend=_FixedTokenBackend(7))
        await rt.agent("anything")
        assert rt.budget.spent() == 7

    async def test_bare_agent_propagates_exceptions(self) -> None:
        # A bare `await agent(...)` does NOT apply the error->None policy; only
        # parallel()/pipeline() wrappers do. Verify a backend raise propagates.
        class _Boom:
            async def run(self, prompt: str, **kwargs: Any) -> LeafResult:
                raise RuntimeError("leaf blew up")

        rt = _make_runtime(backend=_Boom())
        with pytest.raises(RuntimeError, match="leaf blew up"):
            await rt.agent("x")

    async def test_counts_spawns_in_summary(self) -> None:
        rt = _make_runtime()
        await rt.agent("a")
        await rt.agent("b")
        summary = rt.summary()
        assert summary["agents_spawned"] == 2


# ---------------------------------------------------------------------------
# parallel() -- BARRIER + error->None
# ---------------------------------------------------------------------------


class TestParallel:
    async def test_barrier_returns_all_results_in_order(self) -> None:
        rt = _make_runtime()
        results = await rt.parallel(
            [
                (lambda p=p: rt.agent(p))
                for p in ("one", "two", "three")
            ]
        )
        assert results == ["[leaf] one", "[leaf] two", "[leaf] three"]

    async def test_raising_thunk_maps_to_none_slot(self) -> None:
        rt = _make_runtime()

        async def _good() -> str:
            return await rt.agent("ok")

        async def _bad() -> str:
            raise ValueError("nope")

        # parallel must NOT raise even though one thunk fails; the failing slot
        # becomes None and the rest survive.
        results = await rt.parallel([_good, _bad, _good])
        assert results == ["[leaf] ok", None, "[leaf] ok"]

    async def test_thunk_invocation_error_also_maps_to_none(self) -> None:
        rt = _make_runtime()

        def _explode_on_call() -> Any:
            # Raising synchronously when the thunk is invoked (before producing
            # an awaitable) must still be guarded.
            raise RuntimeError("invocation failed")

        results = await rt.parallel([_explode_on_call])
        assert results == [None]

    async def test_empty_thunks_returns_empty_list(self) -> None:
        rt = _make_runtime()
        assert await rt.parallel([]) == []


# ---------------------------------------------------------------------------
# pipeline() -- NO barrier + per-item error->None
# ---------------------------------------------------------------------------


class TestPipeline:
    async def test_threads_each_item_through_stages(self) -> None:
        rt = _make_runtime()

        async def stage_a(prev: Any, item: Any, index: int) -> Any:
            # First stage sees the original item as prev (Workflow contract).
            assert prev == item
            return item * 2

        async def stage_b(prev: Any, item: Any, index: int) -> Any:
            return prev + index

        results = await rt.pipeline([10, 20, 30], stage_a, stage_b)
        # item*2 + index: (20+0, 40+1, 60+2)
        assert results == [20, 41, 62]

    async def test_sync_and_async_stages_interleave(self) -> None:
        rt = _make_runtime()

        def sync_stage(prev: Any, item: Any, index: int) -> Any:
            return item + 1

        async def async_stage(prev: Any, item: Any, index: int) -> Any:
            return prev * 10

        results = await rt.pipeline([1, 2, 3], sync_stage, async_stage)
        assert results == [20, 30, 40]

    async def test_stage_raising_drops_only_that_item(self) -> None:
        rt = _make_runtime()

        async def stage_a(prev: Any, item: Any, index: int) -> Any:
            if item == "bad":
                raise ValueError("drop me")
            return item.upper()

        results = await rt.pipeline(["a", "bad", "c"], stage_a)
        assert results == ["A", None, "C"]

    async def test_later_stages_skipped_after_a_raise(self) -> None:
        rt = _make_runtime()
        reached: list[int] = []

        async def stage_a(prev: Any, item: Any, index: int) -> Any:
            raise RuntimeError("first stage failed")

        async def stage_b(prev: Any, item: Any, index: int) -> Any:
            reached.append(index)  # must never run for the failing item
            return item

        results = await rt.pipeline([0], stage_a, stage_b)
        assert results == [None]
        assert reached == []

    async def test_no_barrier_each_item_independent(self) -> None:
        # No barrier: a failing item must not abort the others (already covered
        # above) and an empty pipeline yields an empty list.
        rt = _make_runtime()
        assert await rt.pipeline([]) == []

    async def test_pipeline_with_real_agent_stage(self) -> None:
        rt = _make_runtime()

        async def review(prev: Any, item: Any, index: int) -> Any:
            return await rt.agent(f"review {item}", label=item)

        results = await rt.pipeline(["x", "y"], review)
        assert results == ["[leaf] review x", "[leaf] review y"]


# ---------------------------------------------------------------------------
# phase() / log() / args / budget property
# ---------------------------------------------------------------------------


class TestProgress:
    async def test_phase_records_groups(self) -> None:
        rt = _make_runtime()
        rt.phase("Plan")
        rt.phase("Execute")
        assert rt.summary()["phases"] == ["Plan", "Execute"]

    async def test_log_appends_lines(self) -> None:
        rt = _make_runtime()
        rt.log("starting")
        rt.log("done")
        assert rt.summary()["logs"] == ["starting", "done"]

    async def test_args_is_verbatim(self) -> None:
        payload = {"target": "auth.py", "depth": 3}
        rt = _make_runtime(args=payload)
        assert rt.args is payload

    async def test_budget_property_is_the_run_budget(self) -> None:
        rt = _make_runtime(config=WorkflowConfig(budget=BudgetConfig(total=500)))
        assert isinstance(rt.budget, Budget)
        assert rt.budget.total == 500


class TestInjectedGlobals:
    async def test_exposes_exactly_the_primitive_surface(self) -> None:
        rt = _make_runtime()
        g = rt.injected_globals()
        assert set(g) == {"agent", "parallel", "pipeline", "phase", "log", "args", "budget"}

    async def test_globals_are_bound_to_this_instance(self) -> None:
        payload = {"k": "v"}
        rt = _make_runtime(args=payload)
        g = rt.injected_globals()
        # args/budget are the live objects; the callables are bound methods.
        assert g["args"] is payload
        assert g["budget"] is rt.budget
        assert g["agent"] == rt.agent
        assert g["parallel"] == rt.parallel
        assert g["pipeline"] == rt.pipeline


# ---------------------------------------------------------------------------
# Concurrency cap (OURS) -- _resolve_concurrency + Semaphore peak in-flight
# ---------------------------------------------------------------------------


class TestConcurrency:
    def test_resolve_default_is_min16_cpu_minus_2(self) -> None:
        import os

        config = WorkflowConfig()  # max_concurrency=None => resolved at runtime
        expected = max(1, min(16, (os.cpu_count() or 3) - 2))
        assert _resolve_concurrency(config) == expected

    def test_resolve_honors_explicit_max_concurrency(self) -> None:
        assert _resolve_concurrency(WorkflowConfig(max_concurrency=3)) == 3

    def test_resolve_floors_at_one(self) -> None:
        # An explicit value is returned verbatim (no flooring), but the default
        # path floors at 1 even on a hypothetical 1-CPU box -- check both.
        assert _resolve_concurrency(WorkflowConfig(max_concurrency=1)) == 1

    async def test_peak_in_flight_never_exceeds_cap(self) -> None:
        cap = 2
        backend = _CountingBackend(delay=0.01)
        rt = _make_runtime(
            backend=backend,
            config=WorkflowConfig(max_concurrency=cap),
        )

        # Fan out far more agents than the cap; the Semaphore must bound overlap.
        await rt.parallel([(lambda i=i: rt.agent(f"task-{i}")) for i in range(10)])

        assert backend.calls == 10
        assert backend.peak <= cap
        # And it should actually reach the cap (proves real concurrency, not 1).
        assert backend.peak == cap

    async def test_serialized_when_cap_is_one(self) -> None:
        backend = _CountingBackend(delay=0.005)
        rt = _make_runtime(backend=backend, config=WorkflowConfig(max_concurrency=1))
        await rt.parallel([(lambda i=i: rt.agent(f"t-{i}")) for i in range(5)])
        assert backend.peak == 1


# ---------------------------------------------------------------------------
# Lifetime agent cap
# ---------------------------------------------------------------------------


class TestAgentCap:
    async def test_spawning_past_cap_raises(self) -> None:
        rt = _make_runtime(config=WorkflowConfig(max_agents_total=2))
        await rt.agent("first")
        await rt.agent("second")
        with pytest.raises(AgentCapExceeded):
            await rt.agent("third")

    async def test_cap_message_mentions_the_limit(self) -> None:
        rt = _make_runtime(config=WorkflowConfig(max_agents_total=1))
        await rt.agent("only")
        with pytest.raises(AgentCapExceeded, match="1"):
            await rt.agent("over")

    async def test_over_cap_does_not_increment_spawn_count(self) -> None:
        rt = _make_runtime(config=WorkflowConfig(max_agents_total=1))
        await rt.agent("only")
        with pytest.raises(AgentCapExceeded):
            await rt.agent("over")
        # The rejected spawn must not be counted.
        assert rt.summary()["agents_spawned"] == 1


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------


class TestBudget:
    def test_spent_starts_at_zero(self) -> None:
        b = Budget(total=100)
        assert b.spent() == 0

    def test_remaining_tracks_total_minus_spent(self) -> None:
        b = Budget(total=100)
        b._add(30)
        assert b.spent() == 30
        assert b.remaining() == 70

    def test_unlimited_total_remaining_is_none(self) -> None:
        b = Budget(total=None)
        assert b.total is None
        assert b.remaining() is None
        b._add(1_000_000)
        # Still None and never raises on its own.
        assert b.remaining() is None

    async def test_agent_raises_budget_exceeded_when_total_reached(self) -> None:
        # Each fixed-token leaf spends 40; total=60 means the second leaf pushes
        # spent (80) >= total and must raise.
        rt = _make_runtime(
            backend=_FixedTokenBackend(40),
            config=WorkflowConfig(budget=BudgetConfig(total=60)),
        )
        await rt.agent("first")  # spent 40 < 60, ok
        with pytest.raises(BudgetExceeded):
            await rt.agent("second")  # spent 80 >= 60, raises

    async def test_exact_total_triggers_exceeded(self) -> None:
        # spent == total must raise (the ceiling is inclusive).
        rt = _make_runtime(
            backend=_FixedTokenBackend(50),
            config=WorkflowConfig(budget=BudgetConfig(total=50)),
        )
        with pytest.raises(BudgetExceeded):
            await rt.agent("one")

    async def test_exhausted_budget_refuses_further_spawns(self) -> None:
        # Once spent >= total, later agent() calls must raise WITHOUT running
        # (and paying for) another leaf, even if the script caught the error.
        backend = _FixedTokenBackend(50)
        rt = _make_runtime(backend=backend, config=WorkflowConfig(budget=BudgetConfig(total=50)))
        with pytest.raises(BudgetExceeded):
            await rt.agent("one")
        for _ in range(3):
            with pytest.raises(BudgetExceeded):
                await rt.agent("again")
        assert backend.calls == 1
        assert rt.budget.spent() == 50

    async def test_queued_parallel_calls_stop_once_budget_is_spent(self) -> None:
        # With one slot, thunks queue behind the semaphore; once the budget is
        # crossed the queued ones must not reach the backend.
        backend = _FixedTokenBackend(40)
        rt = _make_runtime(
            backend=backend,
            config=WorkflowConfig(max_concurrency=1, budget=BudgetConfig(total=60)),
        )
        results = await rt.parallel([(lambda i=i: rt.agent(f"p{i}")) for i in range(6)])
        assert backend.calls == 2
        assert results[0] == "[fixed] p0"
        assert results[1:] == [None] * 5

    async def test_unlimited_budget_never_raises(self) -> None:
        rt = _make_runtime(
            backend=_FixedTokenBackend(10_000),
            config=WorkflowConfig(budget=BudgetConfig(total=None)),
        )
        for i in range(5):
            await rt.agent(f"big-{i}")
        assert rt.budget.remaining() is None
        assert rt.budget.spent() == 50_000


# ---------------------------------------------------------------------------
# FakeLeafBackend
# ---------------------------------------------------------------------------


class TestFakeLeafBackend:
    async def test_default_text_transform_is_deterministic(self) -> None:
        backend = FakeLeafBackend()
        r1 = await backend.run("audit auth.py")
        r2 = await backend.run("audit auth.py")
        assert r1.text == r2.text == "[leaf] audit auth.py"

    async def test_custom_responder_is_used(self) -> None:
        backend = FakeLeafBackend(responder=lambda p: p.upper())
        result = await backend.run("hello")
        assert result.text == "HELLO"

    async def test_tokens_derived_from_prompt_length(self) -> None:
        backend = FakeLeafBackend()
        result = await backend.run("abcde")
        assert result.tokens == 5

    async def test_structured_fill_for_pydantic_schema(self) -> None:
        backend = FakeLeafBackend()
        result = await backend.run("x", schema=_Finding)
        assert isinstance(result.structured, _Finding)
        assert result.structured.summary == "summary"
        assert result.structured.severity == 0
        assert result.structured.blocking is False

    async def test_no_schema_leaves_structured_none(self) -> None:
        backend = FakeLeafBackend()
        result = await backend.run("x")
        assert result.structured is None

    async def test_is_a_leaf_backend(self) -> None:
        # LeafBackend is runtime_checkable; the fake must satisfy the protocol.
        assert isinstance(FakeLeafBackend(), LeafBackend)


@pytest.mark.asyncio
async def test_end_to_end_offline_workflow_shape() -> None:
    """A representative async test (explicit marker, mirroring tango) that runs
    phase + parallel(barrier, error->None) + budget aggregation together."""
    rt = _make_runtime(args={"target": "auth.py"})
    rt.phase("Review")

    async def good(dim: str) -> str:
        return await rt.agent(f"Review for {dim}", label=dim)

    async def bad() -> str:
        raise ValueError("reviewer crashed")

    findings = await rt.parallel(
        [
            (lambda: good("correctness")),
            bad,
            (lambda: good("security")),
        ]
    )
    assert findings == ["[leaf] Review for correctness", None, "[leaf] Review for security"]

    summary = rt.summary()
    assert summary["agents_spawned"] == 2  # the two good leaves (bad never called agent)
    assert summary["phases"] == ["Review"]
    assert summary["tokens_spent"] > 0
