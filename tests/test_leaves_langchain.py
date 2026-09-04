"""Offline tests for :class:`workflow_middleware.leaves.LangChainLeafBackend`.

Drives a real ``create_agent`` leaf with a scripted chat model (no network)
to pin the inheritance contract the README documents: leaves inherit the
orchestrator's model, tools and system prompt, get ``LEAF_PROMPT_ADDENDUM``
appended, route ``agent_type`` through named subagents that inherit omitted
keys, and return the validated object for a ``schema``.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from workflow_middleware.leaves import LangChainLeafBackend
from workflow_middleware.prompts import LEAF_PROMPT_ADDENDUM


class _ScriptedModel(GenericFakeChatModel):
    """Replays canned replies and records every prompt + bound tool set."""

    seen_messages: list[list[BaseMessage]] = []
    bound_tools: list[list[str]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        self.bound_tools.append([getattr(t, "name", None) or t.get("name") for t in tools])
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.seen_messages.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def _model(*replies: AIMessage) -> _ScriptedModel:
    return _ScriptedModel(messages=iter(replies), seen_messages=[], bound_tools=[])


def _system_text(messages: list[BaseMessage]) -> str:
    system = [m for m in messages if isinstance(m, SystemMessage)]
    return system[0].text if system else ""


@tool
def search(query: str) -> str:
    """Search the web."""
    return query


@tool
def calculator(expr: str) -> str:
    """Evaluate arithmetic."""
    return expr


class Verdict(BaseModel):
    ok: bool
    reason: str


async def test_inherits_tools_and_appends_addendum_to_system_prompt() -> None:
    model = _model(
        AIMessage(
            content="done.   ",
            usage_metadata={"input_tokens": 30, "output_tokens": 4, "total_tokens": 34},
        )
    )
    backend = LangChainLeafBackend(model=model, tools=[search], system_prompt="ORCH PROMPT")

    result = await backend.run("look it up")

    assert result.text == "done."  # rstrip'd final message
    assert result.structured is None
    assert result.tokens == 4  # output tokens only
    assert model.bound_tools == [["search"]]
    assert _system_text(model.seen_messages[0]) == f"ORCH PROMPT\n\n{LEAF_PROMPT_ADDENDUM}"


async def test_no_system_prompt_uses_addendum_only() -> None:
    model = _model(AIMessage(content="x"))
    await LangChainLeafBackend(model=model, tools=[]).run("p")
    assert _system_text(model.seen_messages[0]) == LEAF_PROMPT_ADDENDUM


async def test_named_subagent_overrides_and_inherits_omitted_keys() -> None:
    default_model = _model()
    special_model = _model(AIMessage(content="from special"))
    backend = LangChainLeafBackend(
        model=default_model,
        tools=[search],
        system_prompt="ORCH",
        named_subagents={"mathy": {"model": special_model, "tools": [calculator]}},
    )

    result = await backend.run("2+2", agent_type="mathy")

    assert result.text == "from special"
    assert default_model.seen_messages == []
    assert special_model.bound_tools == [["calculator"]]
    # system_prompt omitted in the spec -> inherited from the orchestrator.
    assert _system_text(special_model.seen_messages[0]).startswith("ORCH\n\n")


async def test_unknown_agent_type_falls_back_to_defaults() -> None:
    model = _model(AIMessage(content="default"))
    backend = LangChainLeafBackend(model=model, tools=[], named_subagents={"x": {}})
    assert (await backend.run("p", agent_type="nope")).text == "default"


async def test_schema_returns_validated_structured_response() -> None:
    model = _model(
        AIMessage(
            content="",
            tool_calls=[{"name": "Verdict", "args": {"ok": True, "reason": "fine"}, "id": "c1"}],
        )
    )
    backend = LangChainLeafBackend(model=model, tools=[])

    result = await backend.run("judge it", schema=Verdict)

    assert result.structured == Verdict(ok=True, reason="fine")
