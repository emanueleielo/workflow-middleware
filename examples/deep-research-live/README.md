# Deep Research Live

A live browser demo that wires the [`workflow-middleware`](../..)
package to a real research pipeline. You type a research question; a real
**orchestrator agent** authors a Python workflow script, fans out **leaf agents**
that do real **DuckDuckGo** web searches, and the graph is drawn **live from real
agent-spawn events** while a cited markdown report streams back. Everything runs in
English, with optional tracing via **LangSmith**.

![Deep Research Live — the graph and phase rail built live from real agent-spawn events](docs/deep-research.png)

## What it is

A FastAPI app that exposes a single page and a WebSocket. The browser sends a
question; the server runs a Deep Research pipeline and streams events back over the
socket. The front-end animates a graph of the running agents and renders the final
report. There are two run modes: a real one backed by Claude + live web search, and
a keyless `fake` mode that animates the whole UI offline.

## Architecture (one paragraph)

A real `create_agent` **orchestrator** (Claude + `WorkflowMiddleware`) decides to
call the `run_workflow` tool with a Python orchestration script *it authors* — the
script is not hard-coded, and **neither is the pipeline shape**. The orchestrator
chooses, per question, how many phases to run, what each does, and how wide each
fan-out is (it declares them in `meta.phases` and marks them with `phase(...)`). A
typical plan: break the question into research angles, fan out one **leaf agent**
per angle (each calling the inherited `web_search` tool against **DuckDuckGo** via
`ddgs` and returning a grounded, URL-bearing summary), adversarially verify and
name gaps, optionally research those gaps, then write a concise **cited markdown
report** with `[n]` markers and a numbered `Sources` list — but a narrow question
may use fewer phases and a broad one more. As the runtime spawns each agent it
emits events; the server adapter shapes them into wire events, and the browser
**draws the graph and the phase rail live from those real events** — the rail is
built from the phases the orchestrator actually declared, not a fixed list.

## How the live graph maps to real agent events

The graph is not pre-baked — every node corresponds to a real agent the runtime
actually spawned. The package's `Runtime` emits primitive events through an optional
**event sink**; the server's adapter turns them into wire events for the browser:

- `agent_start` → a node appears the moment a leaf agent is spawned, placed in the
  column of its `phase`. Its `label` (`"<role>:<title>"`) gives the node its title;
  the role is free text the orchestrator chose. A phase with a single agent renders
  as a larger always-labelled **anchor** (planner/critic/writer); a multi-agent
  phase renders as a fan-out of small leaf dots — both derived live from the data,
  not from hardcoded roles.
- `agent_end` → the same node (matched by `id`) is marked complete and carries the
  **real** result text and **real** token count from the model's `usage_metadata`.
- `phase` / `log` → declare a new column + rail step (built live from the phases the
  orchestrator authored) and drive the running log.
- The final agent's `agent_end` becomes the `report` event whose markdown is the
  answer; the node that produced it gets the "Open full report" affordance.
- `done` carries the run summary (agents spawned, tokens spent, phases).

So the entire shape of the graph — how many phases, their names, how wide each
fan-out, where it grows — reflects what the orchestrator decided on this run, not a
template written here.

## Setup (with `uv`)

Create a Python 3.13 virtual environment and install the requirements:

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

This installs FastAPI, the DuckDuckGo client, the Anthropic model adapter, and the
local `workflow-middleware` package in editable mode (`-e ../..`, the package root
two levels up).

## Add your key to `.env`

Copy the example file and fill in your Anthropic key:

```bash
cp .env.example .env
```

Then edit `.env` and set `ANTHROPIC_API_KEY=...`. **`.env` is gitignored and must
never be committed.** The `fake` mode below needs no key.

## Running

The app reads its mode from `DEEP_RESEARCH_MODE` (default `anthropic`).

**Keyless `fake` mode** — runs the canned script directly through
`run_workflow_script` with a scripted backend, so the whole UI animates offline. No
API key, no network:

```bash
DEEP_RESEARCH_MODE=fake python -m server.app
```

**Default `anthropic` mode** — the real orchestrator agent authors the script, leaves
do real DuckDuckGo searches, and tokens come from the model. Needs
`ANTHROPIC_API_KEY` in `.env`:

```bash
python -m server.app
```

Then open <http://127.0.0.1:8000> and type a research question. (Host and port come
from `settings.host` / `settings.port`.)

## LangSmith tracing

Tracing is optional. Set the LangSmith block in `.env`
(`LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY=...`,
`LANGSMITH_PROJECT=workflow-middleware-demo`) and every orchestrator and leaf run is
traced to your LangSmith project. Leave `LANGSMITH_TRACING` unset/false to disable it.

## Honesty

Now that the demo runs real searches, a real model, and reads real `usage_metadata`,
the framing is accurate — nothing is mocked in `anthropic` mode:

- **The graph is built live from real agent-spawn events** — each node is an agent the
  runtime actually spawned (`agent_start` / `agent_end`).
- **Per-leaf prompt and result are real** — the prompt shown is the exact prompt the
  orchestrator gave the leaf, and the result is the leaf's real output.
- **Token counts are real** — they come from the model's `usage_metadata`, not an
  estimate.

No invented metrics: the demo does not show tok/s, phase percentages, or any live
queue depth beyond what the events themselves carry. (The `fake` mode is the only
offline path; it exists for keyless development and smoke tests and is clearly a
canned script.)
