# Deep Research Live — build contract

This is the **single source of truth** for wiring the `workflow-middleware` package
to a live browser demo. The demo: a user types a research question → a real
**orchestrator agent** (Claude + `WorkflowMiddleware`) authors a Python workflow
script → the script fans out **leaf agents** that do real **DuckDuckGo** web
searches → the graph is drawn **live from real agent-spawn events** → a cited
markdown report streams back. Everything in **English**. Tracing via **LangSmith**.

Package lives at `../../workflow-middleware/` (importable as `workflow_middleware`).
Demo app lives at `examples/deep-research-live/`.

---

## 0. Decisions (locked)

- **Orchestration = agent-authored.** A real `create_agent` orchestrator with
  `WorkflowMiddleware` decides to call the `run_workflow` tool with a script *it*
  writes. This is the product path; do NOT hard-code the executed script in the
  real path. (A canned script exists ONLY for the keyless `fake` mode.)
- **Search = DuckDuckGo only**, via the `ddgs` package. No API key. Wrap calls
  defensively (DDG rate-limits): on failure return a short "no results" string,
  never raise.
- **Leaves return TEXT** (no `schema=`). The sandbox cannot define pydantic
  classes, so the agent-authored script must use text-only leaves. Structure is
  carried in the prose (summaries with URLs; the synth leaf returns markdown).
- **Models:** Anthropic. Orchestrator + leaves default to `claude-sonnet-4-6`
  (one model for all; leaves inherit the orchestrator's model + tools).
- **Two run modes**, chosen by env `DEEP_RESEARCH_MODE`:
  - `anthropic` (default): real orchestrator agent + middleware + DDG. Needs
    `ANTHROPIC_API_KEY`.
  - `fake`: no key. Runs the canned script directly through
    `run_workflow_script` with a `ScriptedResearchBackend` so the whole UI
    animates offline. Used for development and smoke tests.

---

## 1. Package instrumentation (the event sink) — owner: agent `pkg`

The runtime currently emits nothing mid-run. Add an **optional, backward-compatible
event sink** so a host can stream a run live. ALL 100 existing tests must stay green;
`ruff` + `mypy --strict` must stay clean. **Do not modify existing tests** — add a new
one. Run the package's own suite from `workflow-middleware/` to verify.

### 1a. `workflow_middleware/runtime.py`

Add a public type alias near the top (after the `__future__` import block):

```python
EventSink = "Callable[[dict[str, Any]], None]"   # see note below
```

Because `Callable` is only imported under `TYPE_CHECKING`, define the alias as a
real runtime name without importing at module top-level. Concretely: add
`from collections.abc import Callable` is NOT wanted at runtime (keep the
TYPE_CHECKING import). Instead annotate with a string forward-ref. Implementation:

- `Runtime.__init__` gains a keyword-only param `event_sink: EventSink | None = None`
  (typed via `if TYPE_CHECKING` import already present). Store `self._event_sink`.
- Add a private helper that NEVER raises:

  ```python
  def _emit(self, event: dict[str, Any]) -> None:
      if self._event_sink is None:
          return
      try:
          self._event_sink(event)
      except Exception:  # a broken sink must never break a run
          pass
  ```

- In `agent(...)`: right after `self._agents_spawned += 1`, capture
  `agent_id = f"a{self._agents_spawned}"` and `current_phase = self._phases[-1] if self._phases else None`.
  Emit **before** acquiring the semaphore:

  ```python
  self._emit({"type": "agent_start", "id": agent_id, "label": label,
              "agent_type": agent_type, "phase": current_phase, "prompt": prompt})
  ```

  After the budget aggregation (just before the `if schema is not None` return), emit:

  ```python
  self._emit({"type": "agent_end", "id": agent_id, "label": label,
              "phase": current_phase, "tokens": result.tokens,
              "text": result.text, "structured": result.structured})
  ```

  (Pass `result.structured` raw — the host serializes it. Runtime stays pydantic-free.)
- In `phase(title)`: after appending, emit
  `{"type": "phase", "index": len(self._phases) - 1, "title": title}`.
- In `log(message)`: after appending, emit `{"type": "log", "message": message}`.

`event_sink` is a plain **sync** callable. The host (FastAPI) pushes onto an
`asyncio.Queue` via `put_nowait`; since the workflow runs in the same event loop as
the WebSocket handler, that is safe.

### 1b. `workflow_middleware/executor.py`

`run_workflow_script(...)` gains a keyword-only param `event_sink: EventSink | None = None`
and forwards it to `Runtime(backend=..., args=..., config=..., event_sink=event_sink)`.
Update the docstring. No other change.

### 1c. `workflow_middleware/middleware.py`

- `WorkflowMiddleware.__init__` gains a keyword-only param
  `event_sink: EventSink | None = None`; store `self._event_sink`.
- In `_run(...)`, **before** calling `run_workflow_script`, emit the authored script
  (best-effort meta name) if a sink is set:

  ```python
  if self._event_sink is not None:
      name = None
      try:
          name = extract_meta(script).get("name")
      except Exception:
          pass
      try:
          self._event_sink({"type": "script", "script": script, "name": name})
      except Exception:
          pass
  ```

  (Import `extract_meta` locally as `_record_run` already does.)
- Pass `event_sink=self._event_sink` into the `run_workflow_script(...)` call.

### 1d. `workflow_middleware/__init__.py`

Export `EventSink` in `__all__` (and import it from `runtime`).

### 1e. `workflow-middleware/tests/test_events.py` (NEW)

Add a test that runs a tiny script through `run_workflow_script` with a
`FakeLeafBackend` and a list-collecting sink; assert the sequence contains a
`phase`, a `log`, and matched `agent_start`/`agent_end` with the same `id`, that
`agent_end` carries `tokens` and `text`, and that a broken sink (raising callable)
does not break the run. Keep it offline (no keys).

---

## 2. Event protocol — primitive (runtime) vs wire (server)

### 2a. Primitive events (emitted by `Runtime._emit`)
- `{"type":"script","script":str,"name":str|None}`  (from middleware, real mode only)
- `{"type":"phase","index":int,"title":str}`
- `{"type":"log","message":str}`
- `{"type":"agent_start","id":str,"label":str|None,"agent_type":str|None,"phase":str|None,"prompt":str}`
- `{"type":"agent_end","id":str,"label":str|None,"phase":str|None,"tokens":int,"text":str,"structured":Any,"error":str|None}`
  (every `agent_start` is closed by exactly one `agent_end`; `error` is the `repr` of the exception when the leaf failed, else `null`)

### 2b. Wire events (server → browser, JSON over WebSocket)
The server **adapter** (`runner.py`) shapes primitive events into these. It derives
`role` + `title` from `label` (`label.split(":",1)`; no colon → role=label, title=""),
truncates long text, and detects the synth leaf → `report`.

> **Two-beat authoring model**: In real mode, Beat 1 (authoring) produces `script_start`
> followed by `script_delta*` followed by `script`. Beat 2 (execution) then produces the
> existing `phase/agent_start/agent_end` sequence. In fake mode only the canonical events
> fire; the browser handles ghost-node growth via client-side fallback.

- `{"type":"run_start","run_name":str,"thread_id":str|None,"resume":bool,"max_parallel":int,"max_agents_total":int,"question":str,"mode":str}`
- `{"type":"script","script":str}`  _(also serves as `script_end`)_
- `{"type":"script_start"}`  
  Fired once when the orchestrator begins streaming the `run_workflow` tool argument (real/anthropic mode only). Browser should clear the code drawer and reset ghost-node state.
- `{"type":"script_delta","text":str}`  
  Fired for each incremental chunk of script text as it streams. `text` contains only the NEW characters since the last delta (already decoded: `\n`, `\t`, `\"`, `\\` resolved). Browser appends to its local buffer, re-renders the drawer, and scans for new `phase()` / `agent()` calls to create ghost nodes.
- `{"type":"phase","index":int,"title":str}`
- `{"type":"log","message":str}`
- `{"type":"agent_start","id":str,"role":str,"title":str,"label":str,"agent_type":str|None,"phase":str|None,"prompt":str}`
- `{"type":"agent_end","id":str,"role":str,"phase":str|None,"tokens":int,"text":str}`  (text truncated ≤ 700 chars)
- `{"type":"report","title":str,"markdown":str}`  (when an `agent_end` with role `synth` arrives; markdown = its text)
- `{"type":"done","summary":{"agents_spawned":int,"tokens_spent":int,"phases":[str]}}`
- `{"type":"error","message":str}`

Client → server: `{"type":"start","question":str}`.

### 2c. Label convention (roles the front-end understands)
- `scope`  → the hub node ("Scope")
- `leaf:<title>`  → a search leaf on the arc (role `leaf`)
- `verify` → the verify node
- `leaf+:<title>` → a leaf grown at runtime (role `leaf+`; triggers the growth beat)
- `synth`  → the synthesize node; its text is the final report

Unknown/absent roles → the front-end treats them as `leaf` (graceful degradation).

---

## 3. Backend app — owner: agent `backend`

All files under `examples/deep-research-live/server/`. Python 3.13. Async throughout;
the orchestrator MUST be invoked with `await agent.ainvoke(...)` so the tool's async
path runs in the WebSocket event loop (so `event_sink` → `queue.put_nowait` is safe).

### `server/__init__.py` — empty.

### `server/config.py`
`load_dotenv()` (python-dotenv) from `examples/deep-research-live/.env`. Expose a
`Settings` object/dataclass read from env:
- `mode` = `DEEP_RESEARCH_MODE` (default `anthropic`)
- `model` = `DEEP_RESEARCH_MODEL` (default `claude-sonnet-4-6`)
- `max_parallel` = `DEEP_RESEARCH_MAX_PARALLEL` (default `8`)
- `host`/`port` (default `127.0.0.1` / `8000`)
- pass-through presence checks for `ANTHROPIC_API_KEY`, LangSmith vars.
Do NOT print secrets. If `mode==anthropic` and no `ANTHROPIC_API_KEY`, the
`/ws` handler should emit an `error` event telling the user to set it in `.env`.

### `server/search.py`
A LangChain tool `web_search` (use `@tool` from `langchain_core.tools`):
`web_search(query: str) -> str` — top ~5 DuckDuckGo results via `ddgs`
(`from ddgs import DDGS`; `DDGS().text(query, max_results=5)`), formatted as a
readable list of `title — url — snippet`. Wrap in try/except; on any failure return
`"web_search unavailable right now (no results)."`. Run the blocking `ddgs` call in a
thread (`anyio.to_thread.run_sync` or `asyncio.to_thread`) since the tool may be
awaited. Provide both sync + async via `@tool` (a plain function tool is fine;
`create_agent` will call it). Keep snippets short.

### `server/prompts.py`
`ORCHESTRATOR_SYSTEM_PROMPT` — the demo system prompt (verbatim below). It is passed
as `system_prompt=` to the orchestrator `create_agent`; `WorkflowMiddleware` will
append `WORKFLOW_GUIDANCE` on top.

> You are a Deep Research orchestrator. For the user's question you MUST conduct
> the research by calling the `run_workflow` tool exactly once with a Python
> orchestration script that you author — never answer from your own knowledge.
>
> Author the script as a Deep Research pipeline. Mark each stage with `phase(...)`
> and start each with a short `log(...)` sentence:
> 1. `phase("Scope")` — ONE `agent(...)` call that breaks the question into about 5
>    distinct, non-overlapping research angles. `label="scope"`.
> 2. `phase("Search")` — a `parallel([...])` fan-out: one `agent(...)` per angle,
>    each instructed to use the `web_search` tool and return a short grounded
>    summary INCLUDING the source URLs it used. `agent_type="researcher"`,
>    `label="leaf:<short angle title>"`.
> 3. `phase("Verify")` — ONE `agent(...)` call that adversarially reviews the
>    findings, flags weak/unsupported claims, and names UP TO 2 important MISSING
>    angles not yet covered. `label="verify"`.
> 4. `phase("Search+")` — ONLY if the verify step named missing angles: a
>    `parallel([...])` of one `agent(...)` per missing angle (same researcher
>    pattern). `label="leaf+:<short title>"`. This grows the graph at runtime.
> 5. `phase("Synthesize")` — ONE final `agent(...)` that writes a concise markdown
>    report answering the question, grounding every claim in the findings with
>    `[n]` citation markers and ending with a numbered `Sources` list of the URLs.
>    `label="synth"`. `return` its text from `main()`.
>
> Sandbox rules: the script is a pure-literal `meta = {...}` (name, description)
> then `async def main(): ...`. Use ONLY the injected primitives — `agent`,
> `parallel`, `pipeline`, `phase`, `log`, `args`, `budget`. No imports, no file or
> network access (the leaves get `web_search` as an inherited tool). Read the
> question from `args["question"]`. Leaves return TEXT — do NOT pass `schema=`.
> Each leaf sees ONLY the prompt you give it (no shared memory): pass any prior
> result you need explicitly inside the prompt string. Use the exact `label`
> strings above so the live graph renders correctly.

### `server/canned_script.py`
`CANNED_SCRIPT: str` — a valid sandbox script matching the pattern + label
convention above, text-only leaves, reading `args["question"]`, with a fixed
5-angle scope, a `Search` parallel of 5, a `Verify`, a `Search+` parallel of 2
(unconditional in fake mode so the growth beat always shows), and a `synth` return.
Used by `fake` mode. `ScriptedResearchBackend` (below) provides its content.

### `server/backends.py`
`ScriptedResearchBackend` implementing the `LeafBackend` protocol
(`async def run(self, prompt, *, schema=None, agent_type=None, label=None) -> LeafResult`).
Parse the role from `label`. Return curated, plausible **English** `LeafResult.text`
per role (scope → "5 angles"; leaf/leaf+ → a 1-2 sentence finding with a fake but
plausible URL; verify → flags + 2 gaps; synth → a short markdown report that
references the question from the prompt). `tokens = len(prompt)`. Small `asyncio.sleep`
(e.g. 0.25–0.7s, vary by role) so the offline animation paces nicely. No network.

### `server/runner.py`
The core. `async def run_research(question: str, settings, send) -> None` where
`send` is `async (dict) -> None` (sends a wire event to the browser).
- Build a per-run `asyncio.Queue`. Define the **sync** `event_sink(ev)` =
  `queue.put_nowait(ev)`.
- Start a consumer task that drains the queue, runs each primitive event through the
  **adapter** (§2b mapping: derive role/title, truncate text ≤700, synth→`report`),
  and `await send(wire_event)`.
- Emit `run_start` first (run_name `deep_research`, `resume` =
  `workflow_middleware.executor.RESUME_SUPPORTED`, `max_parallel` =
  `settings.max_parallel`, `max_agents_total` = 1000, `question`, `mode`).
- `anthropic` mode: build `web_search` tool; build the model as a concrete
  instance to avoid provider inference: `from langchain_anthropic import ChatAnthropic`
  → `model = ChatAnthropic(model=settings.model, max_tokens=4096)`. Build orchestrator
  `create_agent(model, tools=[web_search], system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
  middleware=[WorkflowMiddleware(WorkflowConfig(max_concurrency=settings.max_parallel,
  include_patterns=True), event_sink=event_sink)])`. (Passing the instance means leaves
  inherit the SAME model object + `web_search` tool via the middleware's per-request
  backend — that is the subagent inheritance idiom.) Then
  `await orch.ainvoke({"messages":[HumanMessage(content=f"Research question: {question}")]})`.
  (Leaves inherit model + `web_search` via the middleware's per-request backend.)
- `fake` mode: `await run_workflow_script(CANNED_SCRIPT, args={"question": question},
  backend=ScriptedResearchBackend(), config=WorkflowConfig(max_concurrency=settings.max_parallel),
  thread_id=f"demo_fake_{uuid4().hex}", event_sink=event_sink)`. (No middleware → emit a `script`
  wire event yourself with CANNED_SCRIPT so the drawer fills.)
- When the workflow returns: drain remaining queue, emit `done` with the run summary
  (in fake mode `run_workflow_script` returns `(result, summary)`; in anthropic mode
  read it from the middleware instance via `get_events()[-1]`), then close.
- Wrap everything; on exception `await send({"type":"error","message":str(exc)})`.

### `server/app.py`
FastAPI app. `GET /` serves `static/index.html`; mount `static/`. `WS /ws`:
on `{"type":"start","question":...}` call `run_research(question, settings,
send=ws.send_json)`. Add a `if __name__ == "__main__": uvicorn.run(...)` using
`settings.host/port`. CORS not needed (same origin).

---

## 4. Front-end rewire — owner: handled by the lead (NOT a build agent)

`static/index.html` is transformed by the session lead. Build agents must NOT touch it.

---

## 5. Scaffolding & docs — owner: agent `scaffold`

Under `examples/deep-research-live/`:
- `requirements.txt` (or rely on the package's deps + extras). Pin:
  `fastapi`, `uvicorn[standard]`, `websockets`, `python-dotenv`, `ddgs`,
  `langchain`, `langgraph`, `langchain-anthropic`, and the local package via
  `-e ../../workflow-middleware`. (The package brings langchain/langgraph; still
  list `langchain-anthropic` for the Anthropic model.)
- `.env.example` — `ANTHROPIC_API_KEY=`, `DEEP_RESEARCH_MODE=anthropic`,
  `DEEP_RESEARCH_MODEL=claude-sonnet-4-6`, `DEEP_RESEARCH_MAX_PARALLEL=8`,
  LangSmith block: `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY=`,
  `LANGSMITH_PROJECT=workflow-middleware-demo`. Comment that `.env` is gitignored.
- `.gitignore` — `.env`, `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`.
- `README.md` — what it is, the architecture (one paragraph), how the live graph maps
  to real agent-spawn events, setup with `uv` (create py3.13 venv, install
  requirements), how to add the key to `.env`, how to run (`fake` and `anthropic`
  modes), the LangSmith note, and an HONESTY section: the graph + per-leaf
  prompt/result + token counts are now REAL (live agent events + `usage_metadata`),
  not mocked. English.

---

## 6. Honesty (now that it's real)

Because the demo now runs real searches, a real model, and reads real
`usage_metadata`, the front-end's old mock disclaimers are replaced with accurate
framing: the graph is built **live from real agent-spawn events**; per-leaf
prompt/result are the **real** prompt and result; tokens are **real**
(`usage_metadata`). Do NOT invent metrics the runtime doesn't emit (no tok/s, no
phase %, no live queue depth beyond what events carry).
