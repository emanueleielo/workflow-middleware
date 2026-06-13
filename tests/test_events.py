"""Tests for the optional progress event sink wired into the runtime.

The runtime emits primitive progress events -- ``phase`` / ``log`` /
``agent_start`` / ``agent_end`` -- to an optional sync ``event_sink`` so a host
(e.g. a WebSocket server) can stream a run live. These tests exercise the
contract offline with the :class:`FakeLeafBackend` (no model, no keys) and assert
that a broken sink can never abort a run.
"""

from __future__ import annotations

import asyncio
from typing import Any

from workflow_middleware import FakeLeafBackend, WorkflowConfig, run_workflow_script

# A tiny but representative script: one phase, one log, a bare agent() call, then
# a 2-wide parallel fan-out. Exercises every emit site.
_SCRIPT = """
meta = {"name": "evt_test", "description": "emit progress events"}

async def main():
    phase("Scope")
    log("starting")
    first = await agent("hello", label="scope")
    rest = await parallel([
        (lambda: agent("p1", label="leaf:one")),
        (lambda: agent("p2", label="leaf:two")),
    ])
    return {"first": first, "n": len(rest)}
"""


def _run(script: str, sink: Any) -> tuple[Any, dict[str, Any]]:
    return asyncio.run(
        run_workflow_script(
            script,
            args=None,
            backend=FakeLeafBackend(),
            config=WorkflowConfig(),
            thread_id="evt_test_thread",
            event_sink=sink,
        )
    )


def test_event_sink_receives_phase_log_and_matched_agent_events() -> None:
    events: list[dict[str, Any]] = []
    result, summary = _run(_SCRIPT, events.append)

    kinds = [e["type"] for e in events]
    assert "phase" in kinds
    assert "log" in kinds
    assert kinds.count("agent_start") == 3  # 1 bare + 2 parallel
    assert kinds.count("agent_end") == 3

    # phase carries an index + title.
    phase_events = [e for e in events if e["type"] == "phase"]
    assert phase_events[0]["title"] == "Scope"
    assert phase_events[0]["index"] == 0

    # log carries the message.
    log_events = [e for e in events if e["type"] == "log"]
    assert log_events[0]["message"] == "starting"

    # Every agent_end id was previously announced by an agent_start, and the
    # current phase is threaded onto both.
    start_ids = {e["id"] for e in events if e["type"] == "agent_start"}
    for end in (e for e in events if e["type"] == "agent_end"):
        assert end["id"] in start_ids
        assert end["phase"] == "Scope"
        assert isinstance(end["tokens"], int)
        assert isinstance(end["text"], str)

    # agent_start carries the label + prompt the script passed.
    labels = {e.get("label") for e in events if e["type"] == "agent_start"}
    assert {"scope", "leaf:one", "leaf:two"} <= labels

    # The run still produced its normal result + summary.
    assert result["n"] == 2
    assert summary["agents_spawned"] == 3
    assert summary["phases"] == ["Scope"]


def test_no_sink_is_a_noop() -> None:
    # The default (no event_sink) path must behave exactly as before.
    result, summary = asyncio.run(
        run_workflow_script(
            _SCRIPT,
            args=None,
            backend=FakeLeafBackend(),
            config=WorkflowConfig(),
            thread_id="evt_no_sink",
        )
    )
    assert result["n"] == 2
    assert summary["agents_spawned"] == 3


def test_broken_sink_never_breaks_the_run() -> None:
    def _boom(_event: dict[str, Any]) -> None:
        raise RuntimeError("sink is on fire")

    # A sink that raises on every event must be swallowed: the run completes
    # normally and returns its result + summary.
    result, summary = _run(_SCRIPT, _boom)
    assert result["n"] == 2
    assert summary["agents_spawned"] == 3


class _FailingBackend:
    """Raises for prompts containing "boom"; otherwise delegates to the fake."""

    def __init__(self) -> None:
        self._inner = FakeLeafBackend()

    async def run(self, prompt: str, **kwargs: Any) -> Any:
        if "boom" in prompt:
            raise RuntimeError("leaf exploded")
        return await self._inner.run(prompt, **kwargs)


def test_failed_leaf_still_emits_matching_agent_end_with_error() -> None:
    # A leaf that raises (network error, budget hit, ...) used to leave its
    # agent_start unmatched, so a live view showed it running forever.
    script = """
meta = {"name": "evt_fail", "description": "one leaf fails"}

async def main():
    return await parallel([
        (lambda: agent("ok", label="good")),
        (lambda: agent("boom", label="bad")),
    ])
"""
    events: list[dict[str, Any]] = []
    result, _ = asyncio.run(
        run_workflow_script(
            script,
            args=None,
            backend=_FailingBackend(),
            config=WorkflowConfig(),
            thread_id="evt_fail_thread",
            event_sink=events.append,
        )
    )
    assert result == ["[leaf] ok", None]

    starts = {e["id"]: e for e in events if e["type"] == "agent_start"}
    ends = {e["id"]: e for e in events if e["type"] == "agent_end"}
    assert set(starts) == set(ends)
    by_label = {e["label"]: e for e in ends.values()}
    assert by_label["good"]["error"] is None
    assert "leaf exploded" in by_label["bad"]["error"]
    assert by_label["bad"]["tokens"] == 0
