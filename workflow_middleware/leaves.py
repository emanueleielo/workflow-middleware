"""Leaf backends for workflow agents.

Defines the :class:`LeafBackend` protocol, :class:`FakeLeafBackend`
(offline/deterministic, no keys -- used by examples and tests) and
:class:`LangChainLeafBackend` (a ``create_agent`` that inherits the
orchestrator's tools + model; ``schema`` -> ``response_format`` ->
``structured_response``; aggregates ``usage_metadata``).

Follows the standard subagent invoke / extract-final-message pattern:
build an isolated child state ``{"messages": [HumanMessage(...)]}``, ``ainvoke``
the runnable, read ``result["structured_response"]`` when a schema was passed,
otherwise ``result["messages"][-1].text.rstrip()``, and sum
``usage_metadata["output_tokens"]`` across the AI messages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage

from workflow_middleware.prompts import LEAF_PROMPT_ADDENDUM

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from langchain.chat_models import BaseChatModel
    from langchain_core.messages import AnyMessage
    from langchain_core.tools import BaseTool


# --- Result ---


@dataclass
class LeafResult:
    """Result of one leaf ``agent()`` call.

    Plain dataclass with no live clients/locks: only ``text`` /
    ``structured`` / ``tokens``. The executor converts it to builtins at the
    LangGraph ``@task`` checkpoint boundary and rebuilds it host-side.
    """

    text: str
    """The leaf's final message text (``rstrip``'d). Empty string when only a
    structured object was produced."""

    structured: Any | None = None
    """Validated object when a ``schema`` was given; otherwise ``None``."""

    tokens: int = 0
    """Aggregated ``output_tokens`` from ``usage_metadata`` across AI messages."""


# --- Protocol ---


@runtime_checkable
class LeafBackend(Protocol):
    """A pluggable engine that runs a single leaf agent.

    Implementations must be safe to call concurrently and must return a
    :class:`LeafResult` so the executor can wrap the call in a ``@task`` for
    memoization / resume (it is stored as builtins in the checkpoint).
    """

    async def run(
        self,
        prompt: str,
        *,
        schema: Any | None = None,
        agent_type: str | None = None,
        label: str | None = None,
    ) -> LeafResult:
        """Run one leaf and return its :class:`LeafResult`."""
        ...


# --- Fake backend (offline, deterministic, no keys) ---


class FakeLeafBackend:
    """Deterministic offline backend. No model, no keys.

    Echoes a stable transform of the prompt; when ``schema`` is a pydantic
    model, fills required fields with deterministic placeholder values so the
    structured paths run offline. ``tokens`` is derived deterministically from
    ``len(prompt)`` so budget aggregation is exercised without a network call.
    """

    def __init__(self, responder: Callable[[str], str] | None = None) -> None:
        """Initialize the fake backend.

        Args:
            responder: Optional pure function mapping ``prompt -> text``. When
                omitted, a stable default transform (``"[leaf] " + prompt``) is
                used. Must be deterministic to preserve resume semantics.
        """
        self._responder = responder

    async def run(
        self,
        prompt: str,
        *,
        schema: Any | None = None,
        agent_type: str | None = None,
        label: str | None = None,
    ) -> LeafResult:
        """Produce a deterministic :class:`LeafResult` with no I/O."""
        text = self._responder(prompt) if self._responder is not None else f"[leaf] {prompt}"
        tokens = len(prompt)
        structured = self._fill_schema(schema) if schema is not None else None
        return LeafResult(text=text, structured=structured, tokens=tokens)

    @staticmethod
    def _fill_schema(schema: Any) -> Any:
        """Deterministically populate a pydantic schema's required fields.

        Fills strings with the field name, numbers with 0, bools with False,
        and leaves optional/defaulted fields to their defaults. Returns the
        validated model instance when ``schema`` looks like a pydantic model;
        otherwise returns an empty dict (best-effort for raw JSON-schema dicts).
        """
        model_fields = getattr(schema, "model_fields", None)
        if model_fields is None:
            # Not a pydantic v2 model (e.g. a raw JSON Schema dict): return a
            # neutral empty object rather than guessing the shape.
            return {}

        values: dict[str, Any] = {}
        for name, field in model_fields.items():
            if not field.is_required():
                continue
            values[name] = FakeLeafBackend._placeholder_for(field.annotation, name)
        return schema(**values)

    @staticmethod
    def _placeholder_for(annotation: Any, name: str) -> Any:
        """Return a deterministic placeholder value for a field annotation."""
        if annotation is bool:
            return False
        if annotation is int:
            return 0
        if annotation is float:
            return 0.0
        if annotation is list or annotation is tuple or annotation is set:
            return []
        if annotation is dict:
            return {}
        # Default (str and everything else): the field name itself.
        return name


# --- Real backend (create_agent, inherits orchestrator tools + model) ---


class LangChainLeafBackend:
    """Real backend: a ``create_agent`` leaf that INHERITS orchestrator state.

    Builds a leaf via ``create_agent`` that inherits the orchestrator's tools
    and model (a ``.get(key, default)`` idiom for named subagents), appends
    ``LEAF_PROMPT_ADDENDUM`` to the inherited system prompt, passes
    ``response_format=schema`` when a schema is given and reads
    ``result["structured_response"]``, extracts
    ``result["messages"][-1].text.rstrip()`` otherwise, and aggregates
    ``usage_metadata["output_tokens"]`` (see :func:`_aggregate_tokens`).
    """

    def __init__(
        self,
        *,
        model: str | BaseChatModel,
        tools: list[BaseTool],
        system_prompt: str | None = None,
        named_subagents: dict[str, dict[str, Any]] | None = None,
        leaf_prompt_addendum: str = LEAF_PROMPT_ADDENDUM,
    ) -> None:
        """Initialize the real leaf backend.

        Args:
            model: Default model the orchestrator runs; leaves inherit it.
            tools: The orchestrator's tools; leaves inherit them by default.
            system_prompt: The inherited orchestrator system prompt (the leaf
                addendum is appended to it). ``None`` => addendum only.
            named_subagents: ``agent_type -> {"model"?, "tools"?,
                "system_prompt"?}``. Omitted keys inherit from the defaults
                above (the ``spec.get(key, default)`` idiom).
            leaf_prompt_addendum: Text appended to every leaf's system prompt.
                Defaults to :data:`LEAF_PROMPT_ADDENDUM`.
        """
        self._model = model
        self._tools = tools
        self._system_prompt = system_prompt
        self._named_subagents = named_subagents or {}
        self._leaf_prompt_addendum = leaf_prompt_addendum

    async def run(
        self,
        prompt: str,
        *,
        schema: Any | None = None,
        agent_type: str | None = None,
        label: str | None = None,
    ) -> LeafResult:
        """Run one leaf via ``create_agent`` and return its :class:`LeafResult`.

        Routes ``agent_type`` to the matching named-subagent spec (inheriting
        any omitted ``model`` / ``tools`` / ``system_prompt``), forces
        structured output when ``schema`` is given, and aggregates token usage.
        """
        runnable = self._build_leaf_runnable(agent_type, schema)
        child_state: dict[str, Any] = {"messages": [HumanMessage(content=prompt)]}
        result = await runnable.ainvoke(child_state)

        messages = result.get("messages", [])
        tokens = _aggregate_tokens(messages)

        if schema is not None:
            structured = result.get("structured_response")
            text = messages[-1].text.rstrip() if messages and messages[-1].text else ""
            return LeafResult(text=text, structured=structured, tokens=tokens)

        text = messages[-1].text.rstrip() if messages and messages[-1].text else ""
        return LeafResult(text=text, structured=None, tokens=tokens)

    def _build_leaf_runnable(self, agent_type: str | None, schema: Any | None) -> Any:
        """Construct the ``create_agent`` runnable for this leaf call.

        Resolves model / tools / system_prompt from the named-subagent spec
        (when ``agent_type`` matches) using the ``spec.get(key, default)``
        inheritance idiom, appends the leaf addendum to the system prompt, and
        wires ``response_format=schema`` when a schema is requested.
        """
        spec = self._named_subagents.get(agent_type) if agent_type is not None else None
        if spec is not None:
            model = spec.get("model", self._model)
            tools = spec.get("tools", self._tools)
            base_prompt = spec.get("system_prompt", self._system_prompt)
        else:
            model = self._model
            tools = self._tools
            base_prompt = self._system_prompt

        system_prompt = self._append_addendum(base_prompt)

        kwargs: dict[str, Any] = {
            "tools": tools,
            "system_prompt": system_prompt,
        }
        if schema is not None:
            kwargs["response_format"] = schema

        return create_agent(model, **kwargs)

    def _append_addendum(self, system_prompt: str | None) -> str:
        """Append ``LEAF_PROMPT_ADDENDUM`` to the inherited system prompt.

        Mirrors the house ``_append_to_system_message`` separator convention
        (``"\\n\\n"`` only when there is existing content) at the string level,
        since ``create_agent(system_prompt=...)`` takes a plain ``str``.
        """
        if system_prompt:
            return f"{system_prompt}\n\n{self._leaf_prompt_addendum}"
        return self._leaf_prompt_addendum


# --- Helpers ---


def _aggregate_tokens(messages: Iterable[AnyMessage]) -> int:
    """Sum ``usage_metadata['output_tokens']`` across AI messages.

    Counts OUTPUT tokens to match Claude Code's Workflow ``budget.spent()``
    semantics (the budget meters generation, not input/context). Falls back to
    ``total_tokens`` only when ``output_tokens`` is absent. Defensive: skips
    messages without usage metadata and non-AI messages, returning 0 when no
    usage is present.
    """
    total = 0
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        usage = getattr(message, "usage_metadata", None)
        if usage and isinstance(usage, dict):
            # Key presence, not truthiness: a turn with output_tokens == 0 must
            # count 0, not fall through to total_tokens (input + output).
            if "output_tokens" in usage:
                total += usage["output_tokens"] or 0
            else:
                total += usage.get("total_tokens", 0) or 0
    return total
