"""Tests for workflow_middleware.executor resume / memoized replay.

Exercises the LangGraph Functional API memoization contract: a leaf call that
completed before an ``interrupt()`` is *replayed from the checkpoint* on resume
rather than re-executed. We measure this with a counting backend that wraps
:class:`~workflow_middleware.leaves.FakeLeafBackend` and asserts the second
(resumed) run on the SAME ``thread_id`` does NOT re-run the already-completed
leaf -- only the leaf that ran after the interrupt executes fresh.

Per the build blueprint (§6/§7), Functional-API memoization is across
``interrupt -> resume`` *within a thread*, not across independent re-invokes of
a finished thread. If Verify forced the asyncio fallback engine,
``executor.RESUME_SUPPORTED`` is ``False`` and every test here skips with a
clear reason referencing the fallback -- the suite stays green and never
asserts resume semantics the fallback cannot provide.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from workflow_middleware import executor
from workflow_middleware.config import WorkflowConfig
from workflow_middleware.executor import run_workflow_script
from workflow_middleware.leaves import FakeLeafBackend, LeafResult

# Skip the whole module on the asyncio fallback engine: resume is a TODO there
# (see executor.RESUME_SUPPORTED + the loud RuntimeWarning at import).
pytestmark = pytest.mark.skipif(
    not getattr(executor, "RESUME_SUPPORTED", False),
    reason="asyncio fallback engine — resume is TODO (executor.RESUME_SUPPORTED is False)",
)


# ---------------------------------------------------------------------------
# Helpers: a counting backend that records every leaf invocation
# ---------------------------------------------------------------------------


class CountingFakeLeafBackend:
    """Wraps :class:`FakeLeafBackend` and counts every real ``run`` call.

    A replay from the checkpoint never reaches the backend, so ``calls`` rises
    only for leaves that actually execute. Deterministic: delegates to the
    offline :class:`FakeLeafBackend` so no model / keys / network is touched.
    """

    def __init__(self) -> None:
        self._inner = FakeLeafBackend()
        self.calls: int = 0
        self.prompts: list[str] = []

    async def run(
        self,
        prompt: str,
        *,
        schema: Any | None = None,
        agent_type: str | None = None,
        label: str | None = None,
    ) -> LeafResult:
        """Count the call, record the prompt, then delegate to the fake backend."""
        self.calls += 1
        self.prompts.append(prompt)
        return await self._inner.run(
            prompt,
            schema=schema,
            agent_type=agent_type,
            label=label,
        )


# A script that spawns two leaves with an ``interrupt()`` wedged between them.
# Leaf 1 completes and is checkpointed; the bare ``interrupt(...)`` (a builtin
# the executor injects from langgraph) pauses the run. On resume with the SAME
# thread_id, leaf 1 is replayed from the checkpoint (NOT re-run) and only leaf 2
# executes for real.
_SCRIPT_WITH_INTERRUPT = '''\
meta = {
    "name": "resume-two-leaves",
    "description": "Run one leaf, pause on interrupt, then run the second leaf",
}

async def main():
    phase("Two leaves with a pause between them")
    first = await agent("first leaf", label="first")
    interrupt("pause before the second leaf")
    second = await agent("second leaf", label="second")
    return {"first": first, "second": second}
'''

# A script that spawns two leaves back-to-back with no interrupt. Used for the
# "completed-thread re-invoke" expectation note: a finished thread that is
# re-invoked on the same id re-runs from the top (memoization is interrupt->
# resume within a thread, not re-invoke of a finished thread).
_SCRIPT_TWO_LEAVES = '''\
meta = {
    "name": "two-leaves",
    "description": "Run two leaves back to back, no interrupt",
}

async def main():
    a = await agent("leaf a", label="a")
    b = await agent("leaf b", label="b")
    return {"a": a, "b": b}
'''


# ---------------------------------------------------------------------------
# Resume / memoized replay
# ---------------------------------------------------------------------------


class TestResume:
    """Interrupt -> resume on the same thread replays completed leaves."""

    async def test_completed_leaf_is_replayed_not_reexecuted(self) -> None:
        """The leaf that ran before ``interrupt()`` is NOT re-run on resume.

        Run 1 executes leaf 1 then hits the interrupt (1 real backend call).
        Resuming on the SAME thread_id replays leaf 1 from the checkpoint and
        runs only leaf 2 -- so exactly one *new* backend call is observed, not
        two. The total across both runs is 2 (one per distinct leaf), proving
        leaf 1 was cached rather than re-executed.
        """
        backend = CountingFakeLeafBackend()
        config = WorkflowConfig()
        thread_id = "resume-test-1"

        # Run 1: executes leaf 1, then pauses at interrupt().
        result1, _summary1 = await run_workflow_script(
            _SCRIPT_WITH_INTERRUPT,
            args=None,
            backend=backend,
            config=config,
            thread_id=thread_id,
        )
        calls_after_first_run = backend.calls
        assert calls_after_first_run == 1, (
            "first run should execute exactly one leaf before the interrupt, "
            f"got {calls_after_first_run}"
        )

        # Run 2 (resume): same thread_id. Leaf 1 is replayed from the
        # checkpoint (no backend call); only leaf 2 runs for real.
        result2, _summary2 = await run_workflow_script(
            _SCRIPT_WITH_INTERRUPT,
            args=None,
            backend=backend,
            config=config,
            thread_id=thread_id,
        )
        new_calls = backend.calls - calls_after_first_run
        assert new_calls == 1, (
            "resume must replay the completed leaf from the checkpoint and run "
            f"only the post-interrupt leaf, expected 1 new call but saw {new_calls}"
        )

        # Total distinct leaf executions across both runs is 2, never 4: leaf 1
        # was cached on resume rather than re-executed.
        assert backend.calls == 2
        # The replayed prompt was the first leaf only once -- not twice.
        assert backend.prompts.count("first leaf") == 1
        assert backend.prompts.count("second leaf") == 1

    async def test_resume_returns_the_completed_result(self) -> None:
        """After resume, ``main()`` returns the full result with both leaves.

        Even though leaf 1 was replayed from the checkpoint, its value flows
        into the final result exactly as if it had been recomputed.
        """
        backend = CountingFakeLeafBackend()
        config = WorkflowConfig()
        thread_id = "resume-test-2"

        # First run pauses at the interrupt; resume completes the run.
        await run_workflow_script(
            _SCRIPT_WITH_INTERRUPT,
            args=None,
            backend=backend,
            config=config,
            thread_id=thread_id,
        )
        result, _summary = await run_workflow_script(
            _SCRIPT_WITH_INTERRUPT,
            args=None,
            backend=backend,
            config=config,
            thread_id=thread_id,
        )

        assert isinstance(result, dict)
        assert result["first"] == "[leaf] first leaf"
        assert result["second"] == "[leaf] second leaf"

    async def test_distinct_threads_do_not_share_the_checkpoint(self) -> None:
        """A different ``thread_id`` gets its own checkpoint -- no cross-replay.

        Running the same interrupting script under a fresh thread_id must
        execute its own leaf 1 from scratch (the first run's checkpoint is keyed
        by the other thread_id), so the backend sees a brand-new call.
        """
        backend = CountingFakeLeafBackend()
        config = WorkflowConfig()

        await run_workflow_script(
            _SCRIPT_WITH_INTERRUPT,
            args=None,
            backend=backend,
            config=config,
            thread_id="thread-A",
        )
        calls_after_a = backend.calls
        assert calls_after_a == 1

        await run_workflow_script(
            _SCRIPT_WITH_INTERRUPT,
            args=None,
            backend=backend,
            config=config,
            thread_id="thread-B",
        )
        # thread-B has no prior checkpoint: its leaf 1 runs for real.
        assert backend.calls - calls_after_a == 1


# ---------------------------------------------------------------------------
# Checkpointer registry is bounded (no unbounded memory growth)
# ---------------------------------------------------------------------------


def test_checkpointer_registry_is_bounded() -> None:
    """`_CHECKPOINTERS` must evict oldest entries past `_MAX_CHECKPOINTERS`.

    A long-lived process with a unique thread_id per run would otherwise leak
    one InMemorySaver forever. `_get_checkpointer` caps the registry.
    """
    saved = dict(executor._CHECKPOINTERS)
    try:
        executor._CHECKPOINTERS.clear()
        n = executor._MAX_CHECKPOINTERS
        for i in range(n + 50):
            executor._get_checkpointer(f"thread-{i}")
            assert len(executor._CHECKPOINTERS) <= n
        # The oldest threads were evicted; the most recent ones remain.
        assert f"thread-{n + 49}" in executor._CHECKPOINTERS
        assert "thread-0" not in executor._CHECKPOINTERS
        # Re-requesting an existing thread returns the SAME saver (resume works).
        s1 = executor._get_checkpointer("thread-recent")
        s2 = executor._get_checkpointer("thread-recent")
        assert s1 is s2
    finally:
        executor._CHECKPOINTERS.clear()
        executor._CHECKPOINTERS.update(saved)


def test_checkpointer_registry_keeps_recently_used_threads() -> None:
    """A thread touched again (e.g. resumed) is not evicted as "oldest"."""
    saved = dict(executor._CHECKPOINTERS)
    try:
        executor._CHECKPOINTERS.clear()
        n = executor._MAX_CHECKPOINTERS
        paused = executor._get_checkpointer("paused-run")
        for i in range(n + 10):
            executor._get_checkpointer(f"thread-{i}")
            # Keep re-touching the paused run, as repeated resumes would.
            assert executor._get_checkpointer("paused-run") is paused
        assert "paused-run" in executor._CHECKPOINTERS
        assert len(executor._CHECKPOINTERS) <= n
    finally:
        executor._CHECKPOINTERS.clear()
        executor._CHECKPOINTERS.update(saved)


# ---------------------------------------------------------------------------
# A structured (schema=) leaf survives the checkpoint round-trip on resume
# ---------------------------------------------------------------------------


class _Finding(BaseModel):
    """Tiny structured-output model that must round-trip through the checkpoint."""

    title: str
    sev: int


class _StructuredBackend:
    """Returns a pydantic ``structured`` for schema'd leaves; counts real runs."""

    def __init__(self) -> None:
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
        if schema is not None:
            return LeafResult(text="structured", structured=_Finding(title="alpha", sev=4), tokens=7)
        return LeafResult(text=f"[leaf] {prompt}", structured=None, tokens=len(prompt))


# The schema is passed via args (a script can't `import BaseModel` in the
# sandbox); the structured leaf completes and is checkpointed BEFORE the
# interrupt, so resume replays its LeafResult (pydantic `structured` and all)
# from the langgraph msgpack checkpoint — exactly the serde path at risk.
_SCRIPT_STRUCTURED_INTERRUPT = '''\
meta = {
    "name": "resume-structured",
    "description": "A structured leaf, pause on interrupt, then a plain leaf",
}

async def main():
    phase("structured then pause")
    finding = await agent("classify", schema=args["schema"], label="finding")
    interrupt("pause after the structured leaf")
    await agent("second leaf", label="second")
    return finding
'''


class TestResumeStructured:
    """A `schema=` leaf's structured result must survive interrupt -> resume."""

    async def test_structured_leaf_round_trips_through_checkpoint(self) -> None:
        backend = _StructuredBackend()
        config = WorkflowConfig()
        thread_id = "resume-structured-1"
        args = {"schema": _Finding}

        # Run 1: the structured leaf runs, then the script pauses at interrupt().
        _r1, _s1 = await run_workflow_script(
            _SCRIPT_STRUCTURED_INTERRUPT,
            args=args,
            backend=backend,
            config=config,
            thread_id=thread_id,
        )
        assert backend.calls == 1

        # Run 2 (resume): the structured leaf is replayed from the checkpoint
        # (no new backend call), the second leaf runs, main() returns the
        # structured finding restored from the checkpoint.
        r2, _s2 = await run_workflow_script(
            _SCRIPT_STRUCTURED_INTERRUPT,
            args=args,
            backend=backend,
            config=config,
            thread_id=thread_id,
        )
        assert backend.calls == 2, "structured leaf must be replayed, not re-run"

        # The values survived the msgpack round-trip (tolerate model-or-dict).
        title = r2.title if isinstance(r2, _Finding) else r2["title"]
        sev = r2.sev if isinstance(r2, _Finding) else r2["sev"]
        assert (title, sev) == ("alpha", 4)


# ---------------------------------------------------------------------------
# interrupt() inside parallel() / pipeline()
# ---------------------------------------------------------------------------

_SCRIPT_INTERRUPT_IN_PARALLEL = '''\
meta = {"name": "interrupt-in-parallel", "description": "pause inside a parallel thunk"}

async def main():
    async def reviewer():
        draft = await agent("draft")
        approved = interrupt("approve the draft?")
        return [draft, approved]
    return await parallel([reviewer])
'''

_SCRIPT_INTERRUPT_IN_PIPELINE = '''\
meta = {"name": "interrupt-in-pipeline", "description": "pause inside a pipeline stage"}

async def main():
    async def stage(prev, item, index):
        draft = await agent(f"draft {item}")
        approved = interrupt("approve?")
        return [draft, approved]
    return await pipeline(["x"], stage)
'''


class TestInterruptInsideCombinators:
    """parallel()/pipeline() map per-item failures to None, but langgraph's
    interrupt signal must still pause the run (it used to be swallowed, so the
    run "completed" with a None slot and could never be resumed)."""

    @pytest.mark.parametrize(
        ("script", "thread_id"),
        [
            (_SCRIPT_INTERRUPT_IN_PARALLEL, "intr-parallel"),
            (_SCRIPT_INTERRUPT_IN_PIPELINE, "intr-pipeline"),
        ],
    )
    async def test_interrupt_pauses_and_resumes(self, script: str, thread_id: str) -> None:
        backend = CountingFakeLeafBackend()
        config = WorkflowConfig()

        paused, _ = await run_workflow_script(
            script, args=None, backend=backend, config=config, thread_id=thread_id
        )
        assert isinstance(paused, dict) and "__interrupt__" in paused
        assert backend.calls == 1

        resumed, _ = await run_workflow_script(
            script, args=None, backend=backend, config=config, thread_id=thread_id
        )
        assert resumed == [["[leaf] " + backend.prompts[0], True]]
        # The pre-interrupt leaf was replayed from the checkpoint, not re-run.
        assert backend.calls == 1


# ---------------------------------------------------------------------------
# Checkpoints hold only builtins (strict-msgpack safe)
# ---------------------------------------------------------------------------


class TestCheckpointPayloadIsBuiltinOnly:
    """langgraph refuses unregistered types in checkpoints under
    LANGGRAPH_STRICT_MSGPACK=true (the announced future default). LeafResult
    and user pydantic schemas used to cross the @task boundary, so every
    resume broke in strict mode."""

    async def test_resume_works_with_strict_msgpack(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        try:  # allowed_msgpack_modules=None == strict: only safe builtin types
            JsonPlusSerializer(allowed_msgpack_modules=None)
        except TypeError:
            pytest.skip("this langgraph has no msgpack allow-list (no strict mode)")
        monkeypatch.setattr(
            executor,
            "InMemorySaver",
            lambda: InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=None)),
        )
        backend = _StructuredBackend()
        script = (
            'meta = {"name": "strict", "description": "structured leaf then pause"}\n'
            "async def main():\n"
            '    f = await agent("classify", schema=args["schema"])\n'
            '    interrupt("pause")\n'
            '    return {"title": f.title, "sev": f.sev, "is_model": isinstance(f, args["schema"])}\n'
        )
        for _ in range(2):
            result, _ = await run_workflow_script(
                script,
                args={"schema": _Finding},
                backend=backend,
                config=WorkflowConfig(),
                thread_id="strict-msgpack-1",
            )
        # Replayed from the checkpoint (not re-run) and rehydrated host-side
        # into the caller's pydantic model.
        assert backend.calls == 1
        assert result == {"title": "alpha", "sev": 4, "is_model": True}
