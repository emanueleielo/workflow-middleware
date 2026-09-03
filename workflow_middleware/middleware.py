"""Main middleware class for the Workflow Strategy.

``WorkflowMiddleware`` turns any LangChain ``create_agent`` into a
multi-agent workflow orchestrator. It does two things:

- Registers the ``run_workflow`` tool. The model authors a Python
  orchestration script (a ``meta = {...}`` literal then ``async def main():``
  using only the injected primitives — agent/parallel/pipeline/phase/log/
  args/budget). The tool execs that script in the constrained runtime via
  :func:`workflow_middleware.executor.run_workflow_script` and returns its
  structured result for the orchestrator to read and summarize.
- Appends :data:`WORKFLOW_GUIDANCE` to the orchestrator system prompt in
  ``wrap_model_call`` (opt-in, never forced; configurable via
  :class:`WorkflowConfig`).

Leaf agents inherit the orchestrator's tools and model by default
(subagent idiom): at tool-call time the backend is built from the live
request's model + tools so each leaf is a ``create_agent`` that inherits
them. Optional named subagents (an ``agent_type`` roster) can be supplied.

**Compatibility note**: Like ``AdvisorMiddleware`` and ``TangoMiddleware``,
this implementation stores its tiny per-run counter on the middleware
*instance* rather than relying on LangGraph state updates, because
LangChain 1.2.x ignores ``Command(update={...})`` returned from middleware.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import json
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from workflow_middleware.config import WorkflowConfig
from workflow_middleware.executor import run_workflow_script
from workflow_middleware.leaves import LangChainLeafBackend, LeafBackend
from workflow_middleware.prompts import RUN_WORKFLOW_DESCRIPTION, get_workflow_guidance
from workflow_middleware.state import WorkflowEvent, WorkflowState

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.agents.middleware.types import ModelRequest, ModelResponse
    from langchain.chat_models import BaseChatModel  # noqa: F401
    from langchain_core.messages import ContentBlock

    from workflow_middleware.runtime import EventSink

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool input schema
# ---------------------------------------------------------------------------


class RunWorkflowToolSchema(BaseModel):
    """Args schema for the run_workflow tool."""

    script: str = Field(
        description=(
            "A complete Python orchestration script: a `meta = {...}` literal "
            "then `async def main(): ...` using only the injected primitives "
            "(agent/parallel/pipeline/phase/log/args/budget). No imports, no filesystem."
        )
    )
    args: dict[str, Any] | list[Any] | str | int | float | bool | None = Field(
        default=None,
        description="Optional value passed verbatim to the script as `args`.",
    )


# ---------------------------------------------------------------------------
# WorkflowMiddleware
# ---------------------------------------------------------------------------


class WorkflowMiddleware(AgentMiddleware):
    """Middleware that registers the run_workflow tool and injects opt-in guidance.

    Turns any ``create_agent`` into a workflow orchestrator. The model decides,
    at its discretion, to call ``run_workflow`` with a Python script; the tool
    execs it in the constrained runtime and returns the structured result.

    .. code-block:: python

        from langchain.agents import create_agent
        from workflow_middleware import WorkflowMiddleware, WorkflowConfig

        agent = create_agent(
            "claude-sonnet-4-5",
            tools=[...],                # the orchestrator's tools; leaves inherit them
            middleware=[WorkflowMiddleware(WorkflowConfig(include_patterns=True))],
        )
    """

    state_schema = WorkflowState

    def __init__(
        self,
        config: WorkflowConfig | None = None,
        *,
        backend: LeafBackend | None = None,
        subagents: list[dict[str, Any]] | None = None,
        event_sink: EventSink | None = None,
    ) -> None:
        self._config: WorkflowConfig = config if config is not None else WorkflowConfig()

        # Optional sink fed each progress event (the authored ``script`` plus the
        # runtime's phase/log/agent_start/agent_end). Enables host-side live
        # streaming; ``None`` disables emission. Forwarded to run_workflow_script.
        self._event_sink: EventSink | None = event_sink

        # An explicit backend overrides the lazy per-request build. When None,
        # a LangChainLeafBackend is built from the live request at tool-call
        # time so leaves inherit the orchestrator's model + tools. The most
        # recent request seen in wrap_model_call is captured so the tool — which
        # is invoked without the live ModelRequest — can build that backend.
        # Captured PER LangGraph thread_id: one middleware instance is shared
        # by every conversation of the agent graph, and a single "last request"
        # slot let one conversation's leaves inherit another conversation's
        # system prompt and tools. Bounded like the executor's checkpointers.
        self._backend: LeafBackend | None = backend
        self._last_requests: dict[Any, ModelRequest] = {}

        # Optional named-subagent roster (agent_type -> spec). Normalized to the
        # {agent_type: {model?, tools?, system_prompt?}} mapping the backend wants.
        self._subagents: dict[str, dict[str, Any]] | None = self._normalize_subagents(subagents)

        # Per-run counter + a random per-instance id -> distinct thread_ids.
        # The checkpointer registry in executor.py is process-global, so the
        # instance id keeps two middleware instances (e.g. two users' agents
        # in one server) from ever sharing -- or resuming -- a checkpoint.
        self._lock = threading.Lock()
        self._run_counter = 0
        self._instance_id = uuid.uuid4().hex[:12]

        # Per-instance run accounting. LangChain 1.2.x ignores
        # ``Command(update={...})`` returned from middleware, so (like
        # AdvisorMiddleware's _ThreadAdvisorState.events / total_uses) the
        # WorkflowEvent history and the lifetime run counter live on the
        # middleware instance. ``_run`` appends one event + bumps the counter
        # after every completed run_workflow execution.
        self._workflow_events: list[WorkflowEvent] = []
        self._workflow_runs_total = 0

        # The single tool this middleware registers.
        self.tools: list[BaseTool] = [self._create_run_workflow_tool()]

    # --- Subagent roster ---

    @staticmethod
    def _normalize_subagents(
        subagents: list[dict[str, Any]] | None,
    ) -> dict[str, dict[str, Any]] | None:
        """Turn a list of named-subagent specs into an ``agent_type -> spec`` map.

        Each spec is expected to carry a ``name`` (the ``agent_type`` selector);
        the remaining keys (``model``, ``tools``, ``system_prompt``, ...) are kept
        verbatim so the backend can apply the ``.get(key, default)`` inherit idiom.
        """
        if not subagents:
            return None
        roster: dict[str, dict[str, Any]] = {}
        for spec in subagents:
            name = spec.get("name")
            if not name:
                continue
            roster[str(name)] = {k: v for k, v in spec.items() if k != "name"}
        return roster or None

    # --- System prompt injection ---

    @staticmethod
    def _append_to_system_message(
        system_message: SystemMessage | None,
        text: str,
    ) -> SystemMessage:
        """Append text to a system message (local implementation).

        A small local helper to append guidance to the system message,
        with no external dependency so the package works standalone.
        """
        new_content: list[ContentBlock] = (
            list(system_message.content_blocks) if system_message else []
        )
        if new_content:
            text = f"\n\n{text}"
        new_content.append({"type": "text", "text": text})
        return SystemMessage(content_blocks=new_content)

    def _inject_guidance(self, request: ModelRequest) -> ModelRequest:
        """Append WORKFLOW_GUIDANCE to the request's system message (opt-in).

        Returns the request unchanged when guidance injection is disabled.
        Never overwrites the existing system prompt — always appends a block
        via :meth:`_append_to_system_message` and ``request.override(...)``.
        """
        if not self._config.inject_workflow_guidance:
            return request

        text = get_workflow_guidance(
            include_patterns=self._config.include_patterns,
            override=self._config.system_prompt,
        )
        new_system = self._append_to_system_message(request.system_message, text)
        return request.override(system_message=new_system)

    # --- Core: wrap_model_call ---

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Intercept each LLM call to append the opt-in workflow guidance."""
        self._remember_request(request)
        request = self._inject_guidance(request)
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Async mirror of :meth:`wrap_model_call`."""
        self._remember_request(request)
        request = self._inject_guidance(request)
        return await handler(request)

    # --- Backend + thread-id resolution ---

    def _remember_request(self, request: ModelRequest) -> None:
        """Record ``request`` as the latest one for the current graph thread."""
        key = _current_graph_thread()
        with self._lock:
            self._last_requests.pop(key, None)
            self._last_requests[key] = request
            while len(self._last_requests) > _MAX_TRACKED_REQUESTS:
                self._last_requests.pop(next(iter(self._last_requests)))

    def _resolve_backend(self, request: ModelRequest | None) -> LeafBackend:
        """Return the leaf backend for a run.

        Uses the explicitly-supplied backend when present; otherwise builds a
        :class:`LangChainLeafBackend` from the live request (or the last request
        captured in ``wrap_model_call``) so leaves inherit the orchestrator's
        model and tools (subagent idiom). ``config.leaf_model`` overrides the
        inherited model when set (else leaves inherit ``request.model``). Named
        subagents, when configured, are passed through as ``named_subagents``.
        """
        if self._backend is not None:
            return self._backend

        if request is None:
            with self._lock:
                request = self._last_requests.get(_current_graph_thread())
        if request is None:
            raise RuntimeError(
                "WorkflowMiddleware has no backend and no request to build one "
                "from; pass backend=... or run inside a model call."
            )

        # leaf_model overrides the inherited orchestrator model when configured;
        # None => inherit request.model (the documented default).
        leaf_model = self._config.leaf_model if self._config.leaf_model is not None else request.model
        # Only override the leaf addendum when config supplies one; otherwise let
        # LangChainLeafBackend apply its LEAF_PROMPT_ADDENDUM default.
        kwargs: dict[str, Any] = {
            "model": leaf_model,
            "tools": list(request.tools or []),
            "system_prompt": _system_message_text(request.system_message),
            "named_subagents": self._subagents,
        }
        if self._config.leaf_prompt_addendum is not None:
            kwargs["leaf_prompt_addendum"] = self._config.leaf_prompt_addendum
        return LangChainLeafBackend(**kwargs)

    def _next_thread_id(self, script: str) -> str:
        """Derive a fresh checkpointer thread_id for one run.

        Combines a random per-instance id, a per-instance run counter and a
        hash of the script, so every ``run_workflow`` call gets its own thread
        and no two middleware instances can collide on the process-global
        checkpointer registry.
        """
        with self._lock:
            idx = self._run_counter
            self._run_counter = idx + 1
        digest = hashlib.sha256(script.encode("utf-8")).hexdigest()[:12]
        return f"workflow_{self._instance_id}_{idx}_{digest}"

    # --- run_workflow tool ---

    def _create_run_workflow_tool(self) -> BaseTool:
        """Create the ``run_workflow`` tool (sync + async closures).

        The async path resolves the backend (explicit, or built from the live
        request's model + tools), derives a stable ``thread_id``, runs the
        script through :func:`run_workflow_script`, and returns the result
        JSON-encoded as the tool's string output.
        """
        middleware = self  # closure reference

        async def run_workflow_async(
            script: str,
            args: dict[str, Any] | list[Any] | str | int | float | bool | None = None,
        ) -> str:
            """Execute a multi-agent workflow script (async)."""
            return await middleware._run(script, args, request=None)

        def run_workflow_sync(
            script: str,
            args: dict[str, Any] | list[Any] | str | int | float | bool | None = None,
        ) -> str:
            """Execute a multi-agent workflow script (sync wrapper).

            Safe to call from any context. If there is no running event loop
            (the common case for the sync tool path) it uses ``asyncio.run``.
            If a loop is already running on this thread — e.g. the tool was
            invoked synchronously from inside async code — ``asyncio.run``
            would raise ``RuntimeError``; instead the coroutine is run to
            completion on a short-lived worker thread with its own loop.
            """
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                # No running loop on this thread: the normal sync path.
                return asyncio.run(run_workflow_async(script, args))

            # A loop is already running here: offload to a worker thread that
            # owns its own loop so we never call asyncio.run() re-entrantly.
            # Copy the context so the worker still sees the LangGraph run
            # config (thread_id, callbacks) that ContextVars carry.
            ctx = contextvars.copy_context()
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    ctx.run, lambda: asyncio.run(run_workflow_async(script, args))
                )
                return future.result()

        return StructuredTool.from_function(
            name="run_workflow",
            func=run_workflow_sync,
            coroutine=run_workflow_async,
            description=RUN_WORKFLOW_DESCRIPTION,
            infer_schema=False,
            args_schema=RunWorkflowToolSchema,
        )

    async def _run(
        self,
        script: str,
        args: dict[str, Any] | list[Any] | str | int | float | bool | None,
        *,
        request: ModelRequest | None,
    ) -> str:
        """Resolve the backend, run the script, and JSON-encode the result.

        On a successful run, records one :class:`WorkflowEvent` (the run
        summary) and bumps the lifetime run counter on the middleware instance
        (mirroring ``AdvisorMiddleware._record_event`` — instance state because
        LangChain 1.2.x ignores ``Command(update={...})`` from middleware).
        """
        backend = self._resolve_backend(request)
        thread_id = self._next_thread_id(script)

        # Emit the authored script to the optional sink BEFORE running, so a host
        # can show what the orchestrator wrote (best-effort meta name).
        if self._event_sink is not None:
            script_name: str | None = None
            try:
                from workflow_middleware.executor import extract_meta

                meta_name = extract_meta(script).get("name")
                if isinstance(meta_name, str):
                    script_name = meta_name
            except Exception:  # noqa: BLE001 - meta is best-effort for the event
                script_name = None
            with contextlib.suppress(Exception):  # a broken sink must not break a run
                self._event_sink(
                    {"type": "script", "script": script, "name": script_name}
                )

        try:
            result, summary = await run_workflow_script(
                script,
                args=args,
                backend=backend,
                config=self._config,
                thread_id=thread_id,
                event_sink=self._event_sink,
            )
        except Exception as exc:  # surface failures to the model as readable text
            logger.warning("run_workflow failed: %s", exc, exc_info=True)
            return f"Workflow failed: {exc}"

        self._record_run(script, summary)
        return _to_tool_output(result)

    def _record_run(self, script: str, summary: dict[str, Any]) -> None:
        """Append one :class:`WorkflowEvent` and bump the lifetime run counter.

        Reads ``meta["name"]`` for the event detail (best-effort; falls back to
        ``"workflow"`` if the script's meta cannot be parsed) and copies the
        run-summary numbers out of :meth:`Runtime.summary`.
        """
        detail = "workflow"
        try:
            from workflow_middleware.executor import extract_meta

            meta = extract_meta(script)
            name = meta.get("name")
            if isinstance(name, str) and name:
                detail = name
        except Exception:  # noqa: BLE001 - meta is best-effort for the event label
            pass

        event = WorkflowEvent(
            kind="run",
            detail=detail,
            agents_spawned=int(summary.get("agents_spawned", 0)),
            tokens_spent=int(summary.get("tokens_spent", 0)),
            phases=list(summary.get("phases", [])),
        )
        with self._lock:
            self._workflow_events.append(event)
            self._workflow_runs_total += 1

    # --- Introspection ---

    def get_events(self) -> list[WorkflowEvent]:
        """Return the recorded run_workflow events for this middleware instance."""
        with self._lock:
            return list(self._workflow_events)

    def get_total_runs(self) -> int:
        """Return the lifetime count of completed run_workflow executions."""
        with self._lock:
            return self._workflow_runs_total


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


# Upper bound on per-thread captured requests (oldest evicted first).
_MAX_TRACKED_REQUESTS = 256


def _current_graph_thread() -> Any:
    """Return the LangGraph ``thread_id`` of the running graph, or ``None``.

    ``None`` outside a runnable context (or when the graph was invoked without
    a thread_id), which keeps the single-conversation behaviour unchanged.
    """
    try:
        from langgraph.config import get_config

        config = get_config()
    except Exception:  # noqa: BLE001 - not inside a runnable context
        return None
    configurable = config.get("configurable") or {}
    return configurable.get("thread_id")


def _system_message_text(system_message: SystemMessage | None) -> str | None:
    """Flatten a SystemMessage's content blocks to plain text, or None."""
    if system_message is None:
        return None
    parts: list[str] = []
    for block in system_message.content_blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    text = "\n\n".join(p for p in parts if p)
    return text or None


def _json_default(obj: object) -> object:
    """``json.dumps`` fallback that serializes pydantic models to real objects.

    A leaf ``schema`` result is a pydantic ``BaseModel``; ``json.dumps`` cannot
    encode it natively and would otherwise stringify it to its ``repr``. We
    convert it to a JSON-ready dict via ``model_dump(mode="json")`` so the model
    receives a structured object (recursively — nested models are dumped too).
    Anything else falls back to ``str`` as before.
    """
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    return str(obj)


def _to_tool_output(result: object) -> str:
    """JSON-encode the workflow result; fall back to ``str`` for non-JSON values.

    Pydantic ``BaseModel`` results (and nested ones) serialize to real JSON
    objects via :func:`_json_default`, not their ``repr`` string.
    """
    try:
        return json.dumps(result, ensure_ascii=False, default=_json_default)
    except (TypeError, ValueError):
        return str(result)
