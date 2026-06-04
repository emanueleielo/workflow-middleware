"""Prompt and tool-description constants for the Workflow Middleware.

Adapted from Claude Code's Workflow tool to the Python primitive surface
(``await agent(...)``, ``pipeline``/``parallel`` coroutines, ``meta = {...}``
dict literal). The JS-only surface (``export const``, arrow thunks, ``opts``
objects, ``Date``/``Math.random()``) is intentionally not carried over.

Source: WORKFLOW_REVERSE_ENGINEERING.md (upstream behavioral spec) via
WORKFLOW_PROMPT_ASSETS.md (paste-ready constants).

Defines:
- ``RUN_WORKFLOW_DESCRIPTION`` — the ``run_workflow`` tool-description body
  (keeps the hard "ONLY when explicitly opted in" gate).
- ``WORKFLOW_GUIDANCE`` — opt-in system-prompt block (discretionary, no hard gate).
- ``LEAF_PROMPT_ADDENDUM`` — appended to each leaf prompt ("final text IS the
  return value").
- ``SCRIPT_AUTHORING_CONTRACT`` — reference contract the executor enforces;
  NOT injected at runtime.
- ``PATTERNS`` — reusable script shapes; opt-in via ``include_patterns``.

Plus the assembly helper ``get_workflow_guidance()``.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# run_workflow tool description (consumed in middleware.py)
# ---------------------------------------------------------------------------

RUN_WORKFLOW_DESCRIPTION: str = """\
Run a multi-agent workflow. You author a PYTHON orchestration script (passed as the `script` argument); this tool execs it in a sandboxed asyncio runtime — injected globals + reduced builtins, no filesystem, no imports — and returns the script's structured result for you to read, judge, and summarize.

A workflow structures work across many agents — to be comprehensive (decompose and cover in parallel), to be confident (independent perspectives and adversarial checks before committing), or to take on scale one context can't hold (migrations, audits, broad sweeps). The script is where you encode that structure: what fans out, what verifies, what synthesizes.

ONLY call this tool when the user has explicitly opted into multi-agent orchestration. Workflows can spawn dozens of agents and consume a large amount of tokens; the user must request that scale, not have it inferred. For any other task — even one that would clearly benefit from parallelism — do NOT call this tool; do it inline, or briefly describe what a multi-agent workflow could do and roughly what it would cost, and ask. The right move is often hybrid: scout inline first (list the files, find the channels, scope the diff) to discover the work-list, then call this tool to pipeline over it. Scale to the ask: "find any bugs" -> a few finders, single-vote verify; "thoroughly audit this" or "be comprehensive" -> larger finder pool, 3-5 vote adversarial pass, synthesis stage.

INJECTED PRIMITIVES (all coroutines must be awaited):
- await agent(prompt, schema=None, agent_type=None, label=None) -> spawn a subagent. Each leaf INHERITS this orchestrator's tools and model by default. Without `schema`, returns its final text. With `schema` (a Pydantic model / JSON Schema), the subagent is FORCED to emit structured output and agent() returns the validated object. `agent_type` selects a named subagent (optional); `label` tags it in progress output. Returns None if the user skips the agent. Subagents emit raw data as their final text — it IS the return value, not prose for a human.
- await pipeline(items, *stages) -> run each item through all stages independently, NO barrier between stages. Item A can be in stage 3 while item B is still in stage 1. This is the DEFAULT for multi-stage work. Each stage is called as stage(prev_result, item, index). A stage that raises drops that item to None.
- await parallel(thunks) -> run zero-arg coroutine-returning thunks concurrently. This is a BARRIER: it awaits all of them. A thunk that raises resolves to None (the call never raises), so filter out falsy values before using results. Use ONLY when you need all results together.
- phase(title) -> start a new progress group. log(message) -> emit a progress line.
- args -> the value passed to run_workflow, verbatim.
- budget -> token ceiling: budget.total, budget.spent(), budget.remaining(). Once spent reaches total, further agent() calls raise.

META: the script must begin with a `meta` dict literal — `meta = {...}` — at module top. Required keys: "name", "description". Optional: "when_to_use", "phases". It must be a PURE LITERAL: no variables, calls, comprehensions, or f-strings. Use the SAME phase titles in meta["phases"] as in your phase() calls — titles are matched exactly. (This static block drives the permission gate, so it must be readable without running the script.)

CONCURRENCY: concurrent agent() calls are capped at min(16, cores-2); lifetime cap is 1000 agents.

DETERMINISM (best-effort, not a sandbox): the runtime intercepts the obvious nondeterministic entry points BY NAME — the wall-clock reader (time.time / datetime.now), the RNG (random.random et al.), and the no-argument date/datetime constructor — and raises on them. This blocks ACCIDENTAL nondeterminism that would break resume; it is NOT a security boundary, and a deliberately crafted script can still reach the real clock via object introspection (hard guarantees need the OS-level sandbox). So treat it as a contract you keep, not a wall: don't read the clock or draw randomness in the body. Pass timestamps in via `args`; stamp results after the workflow returns; for variation, vary the agent prompt/label by index.

RESUME: same script + same args -> the longest unchanged prefix of agent() calls returns cached results instantly; the first edited or new call and everything after it runs live.\
"""


# ---------------------------------------------------------------------------
# Workflow guidance (opt-in system-prompt injection in wrap_model_call)
# ---------------------------------------------------------------------------

WORKFLOW_GUIDANCE: str = """\
## Workflow Orchestration (optional)

The instructions above from your operator remain fully in force. The lines below
add ONE capability you may use at your discretion: the `run_workflow` tool, which
runs a Python orchestration script you write to coordinate many subagents.

A workflow structures work across many agents — to be **comprehensive** (decompose
and cover in parallel), to be **confident** (independent perspectives and
adversarial checks before committing), or to take on **scale** one context can't
hold (migrations, audits, broad sweeps). The script is where you encode that
structure: what fans out, what verifies, what synthesizes.

### When a workflow helps
- The task is large or repetitive enough that one pass would be shallow or slow,
  and the pieces are independent — `pipeline` each item through its stages, or
  `parallel` a fan-out and synthesize.
- Confidence matters more than speed: spawn independent perspectives or an
  adversarial/voting verify pass before you commit to an answer.
- The work spans more material than a single context holds: a migration, an audit,
  a broad sweep across files, channels, or records.

### When NOT to call `run_workflow`
- For a trivial or single-step task — even one that would clearly benefit from
  parallelism — do NOT call this tool. Answer directly, inline, with the tools you
  already have. Workflows can spawn dozens of agents and consume a large amount of
  tokens; that scale must be warranted by the task, not reached for by reflex.
- When in doubt about whether the cost is justified, do the work inline, or briefly
  describe what a multi-agent workflow could do and roughly what it would cost, and
  let the user decide.

### Scout inline first, then orchestrate
The right move is often hybrid: **scout inline first** (list the files, find the
channels, scope the diff) to discover the work-list, then call `run_workflow` to
`pipeline` over it. Don't orchestrate to find the work; orchestrate to do it.

### Scale to what was asked
Match the shape of the workflow to the request. "Find any bugs" → a few finders,
single-vote verify. "Thoroughly audit this" or "be comprehensive" → a larger finder
pool, a 3–5-vote adversarial pass, and a synthesis stage. Don't quietly cap a
"comprehensive" ask at a handful of agents, and don't inflate a quick ask into a
fleet.\
"""


# ---------------------------------------------------------------------------
# Leaf prompt addendum (appended to each leaf agent in leaves.py)
# ---------------------------------------------------------------------------

LEAF_PROMPT_ADDENDUM: str = """\
## Workflow Leaf Agent

You are a leaf agent spawned by a workflow orchestrator via the `run_workflow` tool. The instructions above from your operator remain fully in force — this is added guidance for how you report back, NOT a new identity.

Your final message IS the return value of the `agent(...)` call that spawned you — it is consumed programmatically by the orchestration script, NOT read by a human. Return raw data, not a human-facing reply. Do NOT add greetings, preamble, framing ("Here is what I found...", "Sure, I can help..."), or closing remarks. Emit only the result itself.

**When no schema was requested**, your final message is returned verbatim as text. Make it the data the caller asked for and nothing else.

**When a schema WAS requested** (the spawning call passed `schema=...`), you MUST return data that matches that schema exactly. Validation happens at the tool-call layer, so a mismatch is not silently accepted — you will be asked to retry until the output conforms. Populate every required field; do not invent fields the schema does not define; do not wrap the object in prose.

Use the tools available to you to gather what you need before answering. Do the work, then return the result.\
"""


# ---------------------------------------------------------------------------
# Script authoring contract (reference spec enforced by the executor; not injected)
# ---------------------------------------------------------------------------

SCRIPT_AUTHORING_CONTRACT: str = """\
SCRIPT AUTHORING CONTRACT — workflow-middleware (run_workflow, Python)

Everything you write goes into a single Python source string and is handed to the
run_workflow tool. The runtime exec()s that string in a constrained asyncio
sandbox with the primitives below injected as globals. Follow this contract
exactly; deviations either fail the permission gate or break deterministic resume.

────────────────────────────────────────────────────────────────────────────
1. THE meta DICT LITERAL (must be the first statement)
────────────────────────────────────────────────────────────────────────────
The script MUST open with a module-level assignment binding `meta` to a dict
LITERAL. It is read structurally — parsed WITHOUT running the body — to drive the
permission dialog and the workflow list, so it must be knowable by inspection
alone.

    meta = {
        "name": "security-sweep",
        "description": "Audit the auth module for injection and authz bugs across 6 dimensions",
        "phases": [
            {"title": "Review",     "detail": "One reviewer per dimension"},
            {"title": "Verify",     "detail": "Adversarial refute pass on each finding"},
            {"title": "Synthesize", "detail": "Merge surviving findings"},
        ],
    }

Fields:
    name        REQUIRED  str   — identifies the workflow (list / nested label).
    description REQUIRED  str   — the one line shown in the permission dialog;
                                  state what the run does. Keep it one line.
    when_to_use OPTIONAL  str   — advisory text for the list view.
    phases      OPTIONAL  list  — list of {"title", "detail"?} dict literals,
                                  pre-declaring progress groups.

PURE LITERAL — none of the following may appear anywhere inside `meta`:
    - variable / name references           ("name": PROJECT_NAME)
    - function or method calls             ("description": build_desc())
    - dict/list unpacking                  (**base_meta, *defaults)
    - f-strings or any interpolation       (f"audit-{target}")
    - comprehensions or conditionals
Only str / int / float / bool / None and nested list/dict literals of the same.
The values are read as written. All dynamic parameterization belongs in the BODY
via `args` and `budget`, never in `meta`. (Cite WORKFLOW_REVERSE_ENGINEERING.md §3
for the full permission-gate rationale.)

phase() titles are matched EXACTLY (string equality) against meta["phases"][i]
["title"] — identical spelling, casing, and whitespace, or you get two separate
groups. Declaring phases in meta is optional; a phase() call with no meta entry
still gets its own group.

────────────────────────────────────────────────────────────────────────────
2. THE main() ENTRYPOINT (required convention our runtime execs)
────────────────────────────────────────────────────────────────────────────
After `meta`, define exactly one coroutine named `main` taking no arguments. The
runtime awaits it and treats its return value as the workflow result handed back
to the orchestrator. Do not call main() yourself; do not return at module level.

    async def main():
        phase("Review")
        findings = await parallel([
            (lambda d=d: agent(f"Review the diff for {d} issues", label=d))
            for d in ("correctness", "security", "perf")
        ])
        return {"findings": [f for f in findings if f]}

`agent`, `parallel`, `pipeline`, `phase`, `log`, `args`, and `budget` are
in scope inside main() without import or declaration. (Their full contracts are
in WORKFLOW_REVERSE_ENGINEERING.md primitive quick-ref, lines 9–19, and §§4–12;
do not re-derive them — the signatures below are the calling surface.)

Primitive signatures (async ones must be awaited):
    await agent(prompt, schema=None, agent_type=None, label=None)
        Spawn one leaf subagent. It inherits the orchestrator's tools and model
        by default; pass agent_type to select a named subagent. Without schema,
        returns the subagent's final text. With schema (a JSON Schema dict), the
        subagent is FORCED to emit a structured object and agent() returns the
        validated value. Returns None if the agent is skipped.
    await parallel(thunks)
        BARRIER. `thunks` is an iterable of zero-arg callables each returning an
        agent() coroutine. Awaits all; a thunk that raises resolves to None (the
        call never raises), so filter falsy before use. Use ONLY when you need all
        results together.
    await pipeline(items, *stages)
        NO barrier — DEFAULT for multi-stage work. Each item flows through every
        stage independently (item A may be in stage 3 while item B is in stage 1).
        Each stage is called (prev_result, original_item, index). A stage that
        raises drops that item to None.
    phase(title)   start a named progress group (title must match meta exactly).
    log(message)   emit one progress line.
    args           the value passed to run_workflow, verbatim.
    budget         token ceiling: budget.total, budget.spent(), budget.remaining();
                   once spent reaches total, further agent() calls raise.

Each agent's FINAL TEXT IS THE RETURN VALUE — instruct leaves to emit raw data,
not human-facing prose (cite §16, lines 417–428).

────────────────────────────────────────────────────────────────────────────
3. REDUCED BUILTINS POSTURE
────────────────────────────────────────────────────────────────────────────
The body runs with a REDUCED builtins set and no module system. NOT available:
    - import / __import__ (any form)         — no module imports
    - open and any filesystem access         — delegate all outside work to agent()
    - eval / exec / compile
    - os / sys / subprocess / network / process introspection
Safe builtins remain (len, range, enumerate, sorted, min, max, sum, zip, map,
filter, list/dict/set/tuple/str/int/float/bool, comprehensions, f-strings for
NON-meta code, etc.). All I/O, tools, and the outside world are reached ONLY
through agent(); all parameterization arrives ONLY through args.

────────────────────────────────────────────────────────────────────────────
4. DETERMINISM RULES (required for resume)
────────────────────────────────────────────────────────────────────────────
Resume replays the longest unchanged prefix of agent() calls from cache and runs
only the first new/edited call and everything after it live. Same script + same
args MUST produce the same sequence of calls and arguments. So treat three
nondeterministic operations as FORBIDDEN in the body:

    - the wall-clock "now" reader              (e.g. time.time(), datetime.now())
    - any RNG / random draw                    (e.g. random.random())
    - the no-argument date constructor         (e.g. datetime.now()/utcnow() with
                                                 no fixed instant)

These would change the path or the prompts on replay and defeat the cache
(cite §4, lines 339–349).

THE GUARD IS BEST-EFFORT, NOT A SECURITY BOUNDARY. The runtime intercepts these
obvious entry points BY NAME and raises on them, which blocks the ACCIDENTAL use
that would silently break resume — but it is NOT a sandbox. A deliberately
crafted script can still reach the real clock via object introspection, so a
raise is a guardrail you should not lean on, not a wall. Hard determinism /
isolation guarantees require the OS-level sandbox (see sandbox.py / Phase 4
stub). Keep the contract because it keeps resume correct, not because the runtime
can force it. Workarounds:

    - TIME: never read the clock in the body. Pass any timestamp through args, and
      apply "now" AFTER the workflow returns — stamp the result in the orchestrator
      turn, where wall-clock reads are allowed.

          as_of = args["as_of"]   # e.g. "2026-05-31T00:00:00Z", supplied by caller

    - RANDOMNESS: never draw a random number to vary an agent. Vary the prompt or
      label by loop INDEX — a deterministic function of position gives per-agent
      variation that still replays identically.

          ANGLES = ["MVP-first", "risk-first", "user-first"]
          attempts = await parallel([
              (lambda i=i, a=a: agent(f"Attempt #{i} from a {a} angle: ...", label=a))
              for i, a in enumerate(ANGLES)
          ])

Concurrency caps are enforced by the runtime (concurrent agent() calls capped at
min(16, cores-2); 1000-agent lifetime cap) — do not attempt to raise them.\
"""


# ---------------------------------------------------------------------------
# PATTERNS — reusable script shapes the orchestrator can lean on
# ---------------------------------------------------------------------------
# DEFAULT TO pipeline(). A barrier (parallel between stages) is correct ONLY
# when stage N needs cross-item context from ALL of stage N-1: dedup/merge
# across the full set; early-exit if total count is zero; stage N's prompt
# references "the other findings". NOT justified by "I need to flatten/map/
# filter first" (do that inside a pipeline stage) or "it's cleaner code"
# (barrier latency is real).
#
# Subagents are told their final text IS the return value (not a human-facing
# message), so they return raw data. For structured output pass schema=... —
# validation happens at the tool-call layer, so the model retries on mismatch.

PATTERNS: str = '''\
Pipeline-default (each item verifies as soon as its own review completes, NO barrier):
  await pipeline(DIMENSIONS,
      lambda d: agent(d["prompt"], schema=FINDINGS),
      lambda review, d, i: parallel([
          (lambda f: lambda: agent("Adversarially verify: " + f["title"], schema=VERDICT))(f)
          for f in review["findings"]
      ]))

When-a-barrier-is-correct (parallel as a true barrier — needs the full set together):
  findings = await parallel([(lambda d: lambda: agent(d["prompt"], schema=FINDINGS))(d) for d in DIMENSIONS])
  merged = dedup([f for r in findings if r for f in r["findings"]])   # cross-item merge
  if not merged: return []                                            # early-exit on zero total

Loop-until-count (spawn until you have N):
  bugs = []
  while len(bugs) < N:
      r = await agent(FIND_PROMPT, schema=BUGS)
      bugs += r["bugs"]

Loop-until-budget (guard on budget.total so it is a no-op when unset):
  while budget.total and budget.remaining() > 50_000:
      bugs += (await agent(FIND_PROMPT, schema=BUGS))["bugs"]

Loop-until-dry (stop after K consecutive empty rounds; dedup vs a 'seen' set, NOT vs the
confirmed set — else rejected findings reappear forever and it never converges):
  seen, dry = set(), 0
  while dry < K:
      fresh = [f for f in (await agent(FIND_PROMPT, schema=BUGS))["bugs"] if f["id"] not in seen]
      seen.update(f["id"] for f in fresh)
      dry = dry + 1 if not fresh else 0

Adversarial verify (N independent skeptics per finding, each prompted to REFUTE; kill if >= majority refute):
  verdicts = await parallel([(lambda: agent("REFUTE this finding: " + f["title"], schema=VERDICT)) for _ in range(N)])
  if sum(1 for v in verdicts if v and v["refuted"]) >= (N // 2 + 1): drop(f)

Perspective-diverse verify (give each verifier a distinct lens):
  await parallel([(lambda lens: lambda: agent(f"Verify for {lens}: " + f["title"], schema=VERDICT))(lens)
                  for lens in ("correctness", "security", "performance", "reproducibility")])

Judge panel (N attempts from different angles, scored by parallel judges, synthesize the winner):
  attempts = await parallel([(lambda a: lambda: agent(a, schema=ANSWER))(a) for a in ANGLES])
  scores = await parallel([(lambda x: lambda: agent("Score this answer: " + x["text"], schema=SCORE))(x)
                           for x in attempts if x])
  winner = await agent("Synthesize the best answer from these: " + dump(attempts, scores), schema=ANSWER)

Multi-modal sweep (parallel agents each searching a different way):
  await parallel([(lambda m: lambda: agent(f"Search {m}: " + args["query"], schema=HITS))(m)
                  for m in ("by-container", "by-content", "by-entity", "by-time")])

Completeness critic (a final agent asking what is missing):
  await agent("What's missing — a modality not run, a claim unverified, a source unread? " + dump(results),
              schema=GAPS)

No-silent-caps (if you bound coverage, log() what was dropped):
  if len(items) > TOP_N:
      log(f"capped to top {TOP_N} of {len(items)} items; dropped {len(items) - TOP_N}")
      items = items[:TOP_N]
'''


# ---------------------------------------------------------------------------
# Assembly helper
# ---------------------------------------------------------------------------


def get_workflow_guidance(include_patterns: bool = False, override: str | None = None) -> str:
    """Assemble the system-prompt guidance block.

    Returns ``override`` if given; otherwise WORKFLOW_GUIDANCE, with PATTERNS
    appended (separated by a blank line) when include_patterns is True.
    """
    if override is not None:
        return override
    if include_patterns:
        return f"{WORKFLOW_GUIDANCE}\n\n{PATTERNS}"
    return WORKFLOW_GUIDANCE
