"""Tests for workflow_middleware.middleware.

Covers the middleware's two responsibilities:

- Tool registration: ``WorkflowMiddleware`` exposes exactly one ``run_workflow``
  StructuredTool, locked to :class:`RunWorkflowToolSchema` and
  :data:`RUN_WORKFLOW_DESCRIPTION` (``infer_schema=False``).
- Guidance injection: ``wrap_model_call`` / ``awrap_model_call`` append
  :data:`WORKFLOW_GUIDANCE` to the orchestrator system prompt when enabled,
  pass the request through untouched when disabled, and NEVER overwrite an
  existing system prompt. The tool is opt-in, never forced.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from workflow_middleware.config import WorkflowConfig
from workflow_middleware.leaves import FakeLeafBackend
from workflow_middleware.middleware import (
    RunWorkflowToolSchema,
    WorkflowMiddleware,
    _to_tool_output,
)
from workflow_middleware.prompts import (
    PATTERNS,
    RUN_WORKFLOW_DESCRIPTION,
    WORKFLOW_GUIDANCE,
)

# ---------------------------------------------------------------------------
# Helpers (mirror tango/advisor _make_model / _make_request / _make_response)
# ---------------------------------------------------------------------------


def _make_model(name: str = "orchestrator") -> MagicMock:
    m = MagicMock()
    m.model = name
    return m


def _make_request(
    model: MagicMock | None = None,
    system_message: SystemMessage | None = None,
) -> ModelRequest:
    return ModelRequest(
        model=model if model is not None else _make_model(),
        messages=[HumanMessage(content="hi")],
        system_message=system_message,
        tool_choice=None,
        tools=[],
        response_format=None,
        state={"messages": []},
        runtime=None,
        model_settings={},
    )


def _make_response(input_tokens: int = 100, output_tokens: int = 50) -> ModelResponse:
    ai = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )
    return ModelResponse(result=[ai], structured_response=None)


def _capture_system(captured: list[SystemMessage | None]):
    """A handler closure that records the (possibly overridden) system message."""

    def handler(req: ModelRequest) -> ModelResponse:
        captured.append(req.system_message)
        return _make_response()

    return handler


def _system_text(message: SystemMessage | None) -> str:
    """Flatten a SystemMessage's text content blocks to a single string."""
    if message is None:
        return ""
    parts: list[str] = []
    for block in message.content_blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Tool registration
# ---------------------------------------------------------------------------


class TestToolRegistration:
    def test_exposes_exactly_one_run_workflow_tool(self) -> None:
        mw = WorkflowMiddleware()
        assert len(mw.tools) == 1
        assert mw.tools[0].name == "run_workflow"

    def test_tool_args_schema_is_locked(self) -> None:
        mw = WorkflowMiddleware()
        tool = mw.tools[0]
        assert tool.args_schema is RunWorkflowToolSchema

    def test_tool_description_is_run_workflow_description(self) -> None:
        mw = WorkflowMiddleware()
        tool = mw.tools[0]
        assert tool.description == RUN_WORKFLOW_DESCRIPTION

    def test_schema_not_inferred_from_function(self) -> None:
        # infer_schema=False => the schema is exactly the locked pydantic model,
        # exposing the two declared fields and nothing scraped off the function.
        mw = WorkflowMiddleware()
        tool = mw.tools[0]
        assert set(tool.args_schema.model_fields) == {"script", "args"}

    def test_run_workflow_schema_fields(self) -> None:
        fields = RunWorkflowToolSchema.model_fields
        # script is required, args defaults to None (opt-in argument).
        assert fields["script"].is_required()
        assert not fields["args"].is_required()


# ---------------------------------------------------------------------------
# Guidance injection (enabled by default)
# ---------------------------------------------------------------------------


class TestGuidanceInjection:
    def test_appends_workflow_guidance_when_enabled(self) -> None:
        mw = WorkflowMiddleware()  # inject_workflow_guidance=True by default
        captured: list[SystemMessage | None] = []
        req = _make_request()
        mw.wrap_model_call(req, _capture_system(captured))

        text = _system_text(captured[0])
        assert WORKFLOW_GUIDANCE in text

    def test_existing_system_prompt_preserved_not_overwritten(self) -> None:
        mw = WorkflowMiddleware()
        captured: list[SystemMessage | None] = []
        req = _make_request(system_message=SystemMessage(content="original system content"))
        mw.wrap_model_call(req, _capture_system(captured))

        text = _system_text(captured[0])
        # Original text intact AND guidance appended -> never overwritten.
        assert "original system content" in text
        assert WORKFLOW_GUIDANCE in text
        # Separator inserted, and original comes first.
        assert "\n\n" in text
        assert text.index("original system content") < text.index(WORKFLOW_GUIDANCE)

    def test_original_request_object_not_mutated(self) -> None:
        # The middleware overrides via request.override(...); the handler must see
        # a request whose system message differs from the one we passed in.
        mw = WorkflowMiddleware()
        original = SystemMessage(content="keep me")
        captured: list[SystemMessage | None] = []
        req = _make_request(system_message=original)
        mw.wrap_model_call(req, _capture_system(captured))

        assert captured[0] is not original
        assert _system_text(original) == "keep me"


# ---------------------------------------------------------------------------
# Opt-in: never forced
# ---------------------------------------------------------------------------


class TestOptInNotForced:
    def test_disabled_passes_system_message_through_untouched(self) -> None:
        mw = WorkflowMiddleware(WorkflowConfig(inject_workflow_guidance=False))
        captured: list[SystemMessage | None] = []
        original = SystemMessage(content="just the original")
        req = _make_request(system_message=original)
        mw.wrap_model_call(req, _capture_system(captured))

        # Same object straight through; guidance absent.
        assert captured[0] is original
        assert WORKFLOW_GUIDANCE not in _system_text(captured[0])

    def test_disabled_with_no_system_message_stays_none(self) -> None:
        mw = WorkflowMiddleware(WorkflowConfig(inject_workflow_guidance=False))
        captured: list[SystemMessage | None] = []
        req = _make_request(system_message=None)
        mw.wrap_model_call(req, _capture_system(captured))
        assert captured[0] is None

    def test_tool_present_but_not_in_request_tools_by_default(self) -> None:
        # Opt-in surface: the middleware registers the tool, but a plain request
        # carries no tools (the orchestrator chooses whether to invoke it).
        mw = WorkflowMiddleware()
        captured: list[SystemMessage | None] = []
        req = _make_request()
        assert req.tools == []
        mw.wrap_model_call(req, _capture_system(captured))
        # Registration is on the middleware, not forced onto the request here.
        assert len(mw.tools) == 1

    def test_include_patterns_appends_patterns_block(self) -> None:
        mw = WorkflowMiddleware(WorkflowConfig(include_patterns=True))
        captured: list[SystemMessage | None] = []
        req = _make_request()
        mw.wrap_model_call(req, _capture_system(captured))

        text = _system_text(captured[0])
        assert WORKFLOW_GUIDANCE in text
        assert PATTERNS in text

    def test_patterns_absent_by_default(self) -> None:
        mw = WorkflowMiddleware()  # include_patterns=False by default
        captured: list[SystemMessage | None] = []
        req = _make_request()
        mw.wrap_model_call(req, _capture_system(captured))

        text = _system_text(captured[0])
        assert WORKFLOW_GUIDANCE in text
        assert PATTERNS not in text

    def test_system_prompt_override_replaces_guidance_text(self) -> None:
        mw = WorkflowMiddleware(WorkflowConfig(system_prompt="X-OVERRIDE"))
        captured: list[SystemMessage | None] = []
        req = _make_request()
        mw.wrap_model_call(req, _capture_system(captured))

        text = _system_text(captured[0])
        assert "X-OVERRIDE" in text
        assert WORKFLOW_GUIDANCE not in text


# ---------------------------------------------------------------------------
# _append_to_system_message helper
# ---------------------------------------------------------------------------


class TestAppendHelper:
    def test_append_to_none_has_no_leading_separator(self) -> None:
        msg = WorkflowMiddleware._append_to_system_message(None, "t")
        assert _system_text(msg) == "t"
        assert not _system_text(msg).startswith("\n\n")

    def test_append_to_existing_prepends_separator(self) -> None:
        existing = SystemMessage(content="base")
        msg = WorkflowMiddleware._append_to_system_message(existing, "t")
        text = _system_text(msg)
        assert "base" in text
        assert "t" in text
        # The new block carries the "\n\n" separator.
        new_block = msg.content_blocks[-1]
        assert isinstance(new_block, dict)
        assert str(new_block.get("text", "")).startswith("\n\n")

    def test_append_returns_system_message(self) -> None:
        msg = WorkflowMiddleware._append_to_system_message(None, "t")
        assert isinstance(msg, SystemMessage)


# ---------------------------------------------------------------------------
# Sync / async parity
# ---------------------------------------------------------------------------


class TestSyncAsyncParity:
    def test_sync_and_async_produce_same_system_message(self) -> None:
        mw = WorkflowMiddleware()
        sync_captured: list[SystemMessage | None] = []
        req = _make_request(system_message=SystemMessage(content="shared base"))
        mw.wrap_model_call(req, _capture_system(sync_captured))

        async_captured: list[SystemMessage | None] = []

        async def run_async() -> None:
            async def handler(r: ModelRequest) -> ModelResponse:
                async_captured.append(r.system_message)
                return _make_response()

            await mw.awrap_model_call(req, handler)

        import asyncio

        asyncio.run(run_async())

        assert _system_text(sync_captured[0]) == _system_text(async_captured[0])

    @pytest.mark.asyncio
    async def test_awrap_appends_guidance(self) -> None:
        mw = WorkflowMiddleware()
        captured: list[SystemMessage | None] = []

        async def handler(req: ModelRequest) -> ModelResponse:
            captured.append(req.system_message)
            return _make_response()

        req = _make_request()
        await mw.awrap_model_call(req, handler)
        assert WORKFLOW_GUIDANCE in _system_text(captured[0])

    @pytest.mark.asyncio
    async def test_awrap_disabled_passes_through(self) -> None:
        mw = WorkflowMiddleware(WorkflowConfig(inject_workflow_guidance=False))
        captured: list[SystemMessage | None] = []
        original = SystemMessage(content="original")

        async def handler(req: ModelRequest) -> ModelResponse:
            captured.append(req.system_message)
            return _make_response()

        req = _make_request(system_message=original)
        await mw.awrap_model_call(req, handler)
        assert captured[0] is original


# ---------------------------------------------------------------------------
# Structured output serialization (HIGH-2)
# ---------------------------------------------------------------------------


class _Finding(BaseModel):
    """A toy structured schema standing in for a leaf agent's response_format."""

    title: str = Field()
    score: int = Field()


class _Report(BaseModel):
    """A nested schema to prove recursive model_dump serialization."""

    summary: str
    findings: list[_Finding]


class TestStructuredToolOutput:
    def test_pydantic_result_becomes_json_object_not_repr(self) -> None:
        # A pydantic BaseModel result must serialize to a real JSON object via
        # model_dump(mode="json"), NOT json.dumps(default=str) repr-stringify.
        result = _Finding(title="bug", score=7)
        out = _to_tool_output(result)

        decoded = json.loads(out)  # parses => it is valid JSON, not a repr string
        assert isinstance(decoded, dict)
        assert decoded == {"title": "bug", "score": 7}
        # The old default=str behavior would have produced a repr string.
        assert "_Finding(" not in out

    def test_nested_pydantic_models_serialize_recursively(self) -> None:
        report = _Report(
            summary="ok",
            findings=[_Finding(title="a", score=1), _Finding(title="b", score=2)],
        )
        out = _to_tool_output(report)

        decoded = json.loads(out)
        assert decoded == {
            "summary": "ok",
            "findings": [
                {"title": "a", "score": 1},
                {"title": "b", "score": 2},
            ],
        }

    def test_pydantic_nested_in_container_serializes(self) -> None:
        # The workflow result is often a dict/list wrapping leaf schema objects.
        result = {"findings": [_Finding(title="x", score=3)]}
        decoded = json.loads(_to_tool_output(result))
        assert decoded == {"findings": [{"title": "x", "score": 3}]}

    def test_plain_jsonable_result_unchanged(self) -> None:
        out = _to_tool_output({"a": 1, "b": ["c", "d"]})
        assert json.loads(out) == {"a": 1, "b": ["c", "d"]}


# ---------------------------------------------------------------------------
# State event wiring (MED-3) — offline run via FakeLeafBackend
# ---------------------------------------------------------------------------


_OFFLINE_SCRIPT = '''\
meta = {
    "name": "offline-demo",
    "description": "Spawn two leaves and collect their outputs offline.",
}

async def main():
    phase("collect")
    results = await parallel([
        (lambda d=d: agent(f"work on {d}", label=d))
        for d in ("alpha", "beta")
    ])
    return {"results": [r for r in results if r]}
'''


class TestStateEventWiring:
    @pytest.mark.asyncio
    async def test_event_recorded_and_counter_bumped_after_one_run(self) -> None:
        # Mirror advisor's _record_event check: one offline run_workflow
        # execution must append exactly one WorkflowEvent and bump the
        # lifetime run counter on the middleware instance.
        mw = WorkflowMiddleware(backend=FakeLeafBackend())

        assert mw.get_events() == []
        assert mw.get_total_runs() == 0

        out = await mw._run(_OFFLINE_SCRIPT, None, request=None)

        # The run produced a real result (not an error string).
        assert not out.startswith("Workflow failed:")

        events = mw.get_events()
        assert len(events) == 1
        assert mw.get_total_runs() == 1

        event = events[0]
        assert event["kind"] == "run"
        assert event["detail"] == "offline-demo"  # from meta["name"]
        assert event["agents_spawned"] == 2  # two parallel leaves spawned
        assert event["tokens_spent"] > 0  # FakeLeafBackend tokens = len(prompt)
        assert event["phases"] == ["collect"]

    @pytest.mark.asyncio
    async def test_two_runs_record_two_events_and_count_two(self) -> None:
        mw = WorkflowMiddleware(backend=FakeLeafBackend())
        await mw._run(_OFFLINE_SCRIPT, None, request=None)
        await mw._run(_OFFLINE_SCRIPT, None, request=None)

        assert len(mw.get_events()) == 2
        assert mw.get_total_runs() == 2

    @pytest.mark.asyncio
    async def test_failed_run_records_no_event(self) -> None:
        # A script with no async def main() fails; no event should be recorded.
        mw = WorkflowMiddleware(backend=FakeLeafBackend())
        bad = 'meta = {"name": "bad", "description": "no main"}\n'
        out = await mw._run(bad, None, request=None)

        assert out.startswith("Workflow failed:")
        assert mw.get_events() == []
        assert mw.get_total_runs() == 0


# ---------------------------------------------------------------------------
# Checkpoint isolation between middleware instances
# ---------------------------------------------------------------------------


_PAUSING_SCRIPT = '''\
meta = {"name": "pausing", "description": "leaf, then pause"}

async def main():
    secret = await agent("tenant data")
    interrupt("pause")
    return secret
'''


class TestThreadIsolation:
    def test_thread_ids_differ_across_instances_and_runs(self) -> None:
        a = WorkflowMiddleware(backend=FakeLeafBackend())
        b = WorkflowMiddleware(backend=FakeLeafBackend())
        ids = {a._next_thread_id("s"), a._next_thread_id("s"), b._next_thread_id("s")}
        assert len(ids) == 3

    @pytest.mark.asyncio
    async def test_other_instance_cannot_resume_a_paused_run(self) -> None:
        # Two instances (think: two users' agents in one server) used to derive
        # the same thread_id ("workflow_0_<hash>") for the same script, and the
        # checkpointer registry is process-global: B would resume A's paused
        # run and receive A's leaf output.
        a = WorkflowMiddleware(backend=FakeLeafBackend(lambda p: "A-PRIVATE"))
        b = WorkflowMiddleware(backend=FakeLeafBackend(lambda p: "B-OWN"))
        await a._run(_PAUSING_SCRIPT, None, request=None)
        out_b = await b._run(_PAUSING_SCRIPT, None, request=None)
        assert "A-PRIVATE" not in out_b


# ---------------------------------------------------------------------------
# Leaf backend inherits the request of ITS OWN conversation
# ---------------------------------------------------------------------------


class TestPerThreadRequestCapture:
    def test_backend_built_from_the_same_graph_threads_request(self) -> None:
        from langchain_core.runnables import RunnableLambda

        from workflow_middleware.leaves import LangChainLeafBackend

        mw = WorkflowMiddleware(WorkflowConfig(inject_workflow_guidance=False))

        def model_call(prompt: str):
            req = _make_request(system_message=SystemMessage(content=prompt))
            return RunnableLambda(lambda _: mw.wrap_model_call(req, _capture_system([])))

        def resolve():
            return RunnableLambda(lambda _: mw._resolve_backend(None))

        # Interleaved conversations on one shared middleware instance.
        model_call("prompt of user ONE").invoke(None, {"configurable": {"thread_id": "t1"}})
        model_call("prompt of user TWO").invoke(None, {"configurable": {"thread_id": "t2"}})

        b1 = resolve().invoke(None, {"configurable": {"thread_id": "t1"}})
        b2 = resolve().invoke(None, {"configurable": {"thread_id": "t2"}})
        assert isinstance(b1, LangChainLeafBackend) and isinstance(b2, LangChainLeafBackend)
        assert b1._system_prompt == "prompt of user ONE"
        assert b2._system_prompt == "prompt of user TWO"

    def test_unknown_thread_has_no_request(self) -> None:
        from langchain_core.runnables import RunnableLambda

        mw = WorkflowMiddleware()
        req = _make_request()
        RunnableLambda(lambda _: mw.wrap_model_call(req, _capture_system([]))).invoke(
            None, {"configurable": {"thread_id": "t1"}}
        )
        with pytest.raises(RuntimeError, match="no backend"):
            RunnableLambda(lambda _: mw._resolve_backend(None)).invoke(
                None, {"configurable": {"thread_id": "other"}}
            )

    def test_outside_a_graph_falls_back_to_last_request(self) -> None:
        from workflow_middleware.leaves import LangChainLeafBackend

        mw = WorkflowMiddleware()
        mw.wrap_model_call(_make_request(), _capture_system([]))
        assert isinstance(mw._resolve_backend(None), LangChainLeafBackend)


# ---------------------------------------------------------------------------
# Sync tool entry point
# ---------------------------------------------------------------------------


class TestSyncToolPath:
    def test_sync_invoke_without_running_loop(self) -> None:
        mw = WorkflowMiddleware(backend=FakeLeafBackend())
        out = mw.tools[0].invoke({"script": _OFFLINE_SCRIPT})
        assert json.loads(out) == {"results": ["[leaf] work on alpha", "[leaf] work on beta"]}
        assert mw.get_total_runs() == 1

    @pytest.mark.asyncio
    async def test_sync_func_called_inside_running_loop(self) -> None:
        # asyncio.run() is illegal here; the tool must offload to a worker
        # thread with its own loop instead of raising RuntimeError.
        mw = WorkflowMiddleware(backend=FakeLeafBackend())
        out = mw.tools[0].func(script=_OFFLINE_SCRIPT, args={"k": 1})
        assert json.loads(out)["results"][0] == "[leaf] work on alpha"
