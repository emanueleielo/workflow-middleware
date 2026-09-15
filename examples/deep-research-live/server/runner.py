"""The run orchestration core: drive a workflow run and stream wire events.

``run_research`` builds a per-run ``asyncio.Queue`` and a plain SYNC
``event_sink`` (``queue.put_nowait``) that the workflow runtime calls mid-run. A
separate consumer task drains the queue, runs each PRIMITIVE event through the
ADAPTER (PROTOCOL.md section 2b) -- deriving ``role`` + ``title`` from ``label``,
truncating text to <= 700 chars, and mapping a synth ``agent_end`` to BOTH an
``agent_end`` and a ``report`` wire event -- and awaits ``send`` for each.

Two modes (PROTOCOL.md section 3):
* ``anthropic`` -- a real ``create_agent`` orchestrator + ``WorkflowMiddleware``
  + DuckDuckGo; invoked with ``await orch.ainvoke(...)`` so the ``run_workflow``
  tool's async path runs in THIS event loop (making the sync ``put_nowait``
  safe). The run summary is read from the middleware via ``get_events()[-1]``.
* ``fake`` -- the canned script run directly through ``run_workflow_script``
  with :class:`ScriptedResearchBackend`. There is no middleware, so the runner
  emits the ``script`` wire event itself and reads the summary from the
  ``(result, summary)`` tuple.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import TYPE_CHECKING, Any, Awaitable, Callable

import workflow_middleware.executor as wf_executor
from workflow_middleware import WorkflowConfig, run_workflow_script

from server.backends import ScriptedResearchBackend
from server.canned_script import CANNED_SCRIPT

if TYPE_CHECKING:
    from server.config import Settings

# Wire-event send signature: an async callable taking one dict.
Send = Callable[[dict[str, Any]], Awaitable[None]]

_TEXT_LIMIT = 8000
_RUN_NAME = "deep_research"
_MAX_AGENTS_TOTAL = 1000

# Sentinel pushed onto the queue to tell the consumer the run is finished.
_DONE = object()


# ---------------------------------------------------------------------------
# Event adapter: PRIMITIVE event (runtime) -> WIRE event(s) (browser)
# ---------------------------------------------------------------------------


def _truncate(text: str) -> str:
    """Truncate ``text`` to <= _TEXT_LIMIT chars so the inspector shows the
    full leaf result (a generous cap, not the old 700-char teaser)."""
    if len(text) <= _TEXT_LIMIT:
        return text
    return text[: _TEXT_LIMIT - 1].rstrip() + "…"


def _role_title(label: Any) -> tuple[str, str]:
    """Derive ``(role, title)`` from a label (``label.split(":", 1)``).

    No colon => role is the whole label, title is empty. Falsy label => role
    ``"leaf"`` (the front-end's graceful-degradation default).
    """
    if not label or not isinstance(label, str):
        return "leaf", ""
    role, _, title = label.partition(":")
    return (role or "leaf"), title


def adapt_event(ev: dict[str, Any]) -> list[dict[str, Any]]:
    """Map ONE primitive event to a list of wire events.

    Most primitives map 1:1. A synth ``agent_end`` (role ``"synth"``) maps to
    BOTH an ``agent_end`` and a ``report`` wire event. Unknown primitive types
    are dropped (return ``[]``).
    """
    kind = ev.get("type")

    if kind == "script":
        # Real-mode script event from the middleware; the wire shape drops name.
        return [{"type": "script", "script": ev.get("script", "")}]

    if kind == "phase":
        return [{"type": "phase", "index": ev.get("index", 0), "title": ev.get("title", "")}]

    if kind == "log":
        return [{"type": "log", "message": ev.get("message", "")}]

    if kind == "agent_start":
        label = ev.get("label")
        role, title = _role_title(label)
        return [
            {
                "type": "agent_start",
                "id": ev.get("id", ""),
                "role": role,
                "title": title,
                "label": label if isinstance(label, str) else "",
                "agent_type": ev.get("agent_type"),
                "phase": ev.get("phase"),
                "prompt": ev.get("prompt", ""),
            }
        ]

    if kind == "agent_end":
        label = ev.get("label")
        role, _title = _role_title(label)
        text = _truncate(str(ev.get("text", "")))
        out: list[dict[str, Any]] = [
            {
                "type": "agent_end",
                "id": ev.get("id", ""),
                "role": role,
                "phase": ev.get("phase"),
                "tokens": int(ev.get("tokens", 0) or 0),
                "text": text,
            }
        ]
        if role == "synth" and not ev.get("error"):
            # The synth leaf's text IS the final report (full, untruncated).
            out.append(
                {
                    "type": "report",
                    "title": "Research Report",
                    "markdown": str(ev.get("text", "")),
                }
            )
        return out

    # Unknown primitive type: drop it.
    return []


# ---------------------------------------------------------------------------
# Run orchestration
# ---------------------------------------------------------------------------


async def run_research(question: str, settings: Settings, send: Send) -> None:
    """Drive one research run for ``question`` and stream wire events via ``send``.

    Emits ``run_start`` first, runs the workflow (real or fake) while a consumer
    task streams adapted primitive events, then emits ``done`` with the run
    summary. Any failure is reported as an ``error`` wire event -- this coroutine
    never raises out to the WebSocket handler.
    """
    try:
        await send(
            {
                "type": "run_start",
                "run_name": _RUN_NAME,
                "thread_id": None,
                "resume": bool(wf_executor.RESUME_SUPPORTED),
                "max_parallel": settings.max_parallel,
                "max_agents_total": _MAX_AGENTS_TOTAL,
                "question": question,
                "mode": settings.mode,
            }
        )

        if settings.mode == "anthropic":
            await _run_anthropic(question, settings, send)
        else:
            await _run_fake(question, settings, send)

    except Exception as exc:  # never let the handler see a raw traceback
        await send({"type": "error", "message": str(exc) or repr(exc)})


# --- consumer task (drains the queue through the adapter) ---


async def _consume(queue: asyncio.Queue[Any], send: Send) -> None:
    """Drain ``queue`` until the ``_DONE`` sentinel, sending adapted wire events."""
    while True:
        ev = await queue.get()
        try:
            if ev is _DONE:
                return
            for wire in adapt_event(ev):
                await send(wire)
        finally:
            queue.task_done()


# --- Beat 1: tolerant streaming-script extraction ---

# Matches the opening of the "script" key's string value in a partial JSON
# tool-args fragment, e.g. `..."script": "` — capturing up to the opening quote.
_SCRIPT_KEY_RE = re.compile(r'"script"\s*:\s*"')


def _extract_script_delta(buf: str, prev_emitted: int) -> str | None:
    """Tolerantly extract the growing value of the 'script' key from a partial JSON fragment.

    Handles ``\\n``, ``\\t``, ``\\"``, ``\\\\`` escape sequences that appear literally
    in the streamed args. Returns the NEW decoded characters beyond ``prev_emitted``,
    or ``None`` if the key hasn't started in the fragment.
    """
    m = _SCRIPT_KEY_RE.search(buf)
    if not m:
        return None  # key not yet visible
    value_start = m.end()
    raw_value = buf[value_start:]
    # Decode the partial value tolerantly — stop at an unescaped closing quote.
    decoded = _decode_partial_json_string(raw_value)
    if len(decoded) <= prev_emitted:
        return ""
    return decoded[prev_emitted:]


def _decode_partial_json_string(raw: str) -> str:
    """Decode JSON string escape sequences from a partial/unterminated JSON string value.

    Processes character by character; stops at an unescaped closing quote.
    Safe to call on incomplete input — never raises.
    """
    out: list[str] = []
    i = 0
    while i < len(raw):
        c = raw[i]
        if c == '"':
            break  # real closing quote — value complete
        if c == "\\" and i + 1 >= len(raw):
            # A lone trailing backslash = an escape sequence split across stream
            # chunks (e.g. the "\\" of "\\n"/'\\"'). DON'T emit it — stopping here
            # holds it back so the NEXT call decodes the full escape. Emitting it
            # would leak a stray backslash that corrupts the script text (and any
            # phase/label parsed from it) downstream.
            break
        if c == "\\" and i + 1 < len(raw):
            nc = raw[i + 1]
            if nc == "n":
                out.append("\n"); i += 2; continue
            if nc == "t":
                out.append("\t"); i += 2; continue
            if nc == '"':
                out.append('"'); i += 2; continue
            if nc == "\\":
                out.append("\\"); i += 2; continue
            if nc == "r":
                out.append("\r"); i += 2; continue
            # Unknown escape — keep as-is.
            out.append(nc); i += 2; continue
        out.append(c)
        i += 1
    return "".join(out)


# --- anthropic mode ---


async def _run_anthropic(question: str, settings: Settings, send: Send) -> None:
    """Real path: orchestrator agent + WorkflowMiddleware + DuckDuckGo."""
    if not settings.has_anthropic_key:
        await send(
            {
                "type": "error",
                "message": (
                    "ANTHROPIC_API_KEY is not set. Add it to "
                    "examples/deep-research-live/.env (or switch DEEP_RESEARCH_MODE=fake "
                    "to run the offline demo)."
                ),
            }
        )
        return

    # Imported lazily so `fake` mode and the syntax gate never need these deps.
    from langchain.agents import create_agent
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import HumanMessage

    from server.prompts import LEAF_SYSTEM_PROMPT, ORCHESTRATOR_SYSTEM_PROMPT
    from server.search import web_search
    from workflow_middleware import LangChainLeafBackend, WorkflowMiddleware

    queue: asyncio.Queue[Any] = asyncio.Queue()

    def event_sink(ev: dict[str, Any]) -> None:
        # SYNC sink: safe because the workflow runs in THIS event loop.
        queue.put_nowait(ev)

    consumer = asyncio.create_task(_consume(queue, send))

    # Concrete model INSTANCE avoids provider inference.
    model = ChatAnthropic(model=settings.model, max_tokens=4096)

    # Leaves get an EXPLICIT, lean backend: the same model + web_search, but a
    # small focused LEAF_SYSTEM_PROMPT — NOT the orchestrator's big
    # workflow-authoring prompt. (The middleware's default would make every leaf
    # inherit the orchestrator system prompt + WORKFLOW_GUIDANCE, ~7k tokens,
    # which is slow, costly, and confuses the leaf into authoring scripts.)
    leaf_backend = LangChainLeafBackend(
        model=model, tools=[web_search], system_prompt=LEAF_SYSTEM_PROMPT
    )
    middleware = WorkflowMiddleware(
        WorkflowConfig(max_concurrency=settings.max_parallel),
        backend=leaf_backend,
        event_sink=event_sink,
    )
    orch = create_agent(
        model,
        tools=[web_search],
        system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
        middleware=[middleware],
    )

    try:
        # --- Beat 1: stream the orchestrator so we can intercept tool_call_chunks ---
        # We watch the streamed `run_workflow` tool argument and emit a
        # `script_start` then incremental `script_delta` events directly via
        # `send` (bypassing the queue, same as fake mode's `script`). The
        # middleware still emits the canonical full `script` event afterwards.
        from langchain_core.messages import AIMessageChunk

        _script_started = False
        _script_buf = ""          # raw accumulated tool-call args fragment
        _script_emitted = 0       # decoded chars already sent as script_delta

        async for chunk, _meta in orch.astream(
            {"messages": [HumanMessage(content=f"Research question: {question}")]},
            stream_mode="messages",
        ):
            if not isinstance(chunk, AIMessageChunk):
                continue
            for tc in (chunk.tool_call_chunks or []):
                # Accept chunks belonging to run_workflow (name present on the
                # first chunk, None on continuations). A name mismatch on a
                # first chunk means a different tool — skip it.
                name = tc.get("name")
                if name is not None and name != "run_workflow":
                    continue
                raw_args = tc.get("args") or ""
                if not raw_args:
                    continue
                _script_buf += raw_args
                new_text = _extract_script_delta(_script_buf, _script_emitted)
                if new_text is None:
                    continue  # "script" key not visible yet
                if not _script_started and new_text:
                    _script_started = True
                    await send({"type": "script_start"})
                if new_text:
                    _script_emitted += len(new_text)
                    await send({"type": "script_delta", "text": new_text})
    finally:
        # Signal the consumer and wait for the queue to fully drain.
        queue.put_nowait(_DONE)
        await consumer

    await send({"type": "done", "summary": _summary_from_middleware(middleware)})


def _summary_from_middleware(middleware: Any) -> dict[str, Any]:
    """Read the last run summary off the WorkflowMiddleware instance.

    The middleware records one ``WorkflowEvent`` per completed run; the most
    recent is the run we just drove. Falls back to an empty summary if the
    orchestrator never actually called ``run_workflow``.
    """
    try:
        events = middleware.get_events()
    except Exception:
        events = []
    if not events:
        return {"agents_spawned": 0, "tokens_spent": 0, "phases": []}
    last = events[-1]
    return {
        "agents_spawned": int(last.get("agents_spawned", 0)),
        "tokens_spent": int(last.get("tokens_spent", 0)),
        "phases": list(last.get("phases", [])),
    }


# --- fake mode ---


async def _run_fake(question: str, settings: Settings, send: Send) -> None:
    """Offline path: run the canned script directly (no middleware)."""
    queue: asyncio.Queue[Any] = asyncio.Queue()

    def event_sink(ev: dict[str, Any]) -> None:
        queue.put_nowait(ev)

    consumer = asyncio.create_task(_consume(queue, send))

    # No middleware emits the `script` event in fake mode, so do it ourselves so
    # the front-end's script drawer fills.
    await send({"type": "script", "script": CANNED_SCRIPT})

    try:
        _result, summary = await run_workflow_script(
            CANNED_SCRIPT,
            args={"question": question},
            backend=ScriptedResearchBackend(),
            config=WorkflowConfig(max_concurrency=settings.max_parallel),
            # One thread per run: a fixed id would make every fake run in this
            # long-lived server append to the same in-memory checkpoint forever.
            thread_id=f"demo_fake_{uuid.uuid4().hex}",
            event_sink=event_sink,
        )
    finally:
        queue.put_nowait(_DONE)
        await consumer

    await send(
        {
            "type": "done",
            "summary": {
                "agents_spawned": int(summary.get("agents_spawned", 0)),
                "tokens_spent": int(summary.get("tokens_spent", 0)),
                "phases": list(summary.get("phases", [])),
            },
        }
    )
