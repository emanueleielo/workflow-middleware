# Security Policy

## The threat model you must understand before using this package

`workflow-middleware` **compiles and executes a Python script written by an
LLM** (the orchestrator model). That is the entire point of the package — it is
not an accident. Read this before deploying it anywhere that matters.

### What the runtime guard *does* protect against

The executor (`workflow_middleware/executor.py`) runs the script with:

- **Reduced builtins** — `__import__`, `open`, `eval`, `exec`, `compile`,
  `input`, `globals`, `locals`, `vars`, `dir`, `getattr`, `setattr`, `type`,
  and similar are **removed** from the script's `__builtins__`.
- **A static AST introspection guard** — the script is rejected before
  execution if it references any **dunder attribute or name**
  (`__class__`, `__bases__`, `__subclasses__`, `__globals__`, `__builtins__`,
  `__import__`, …). This closes the classic
  `().__class__.__bases__[0].__subclasses__()` and
  `getattr(type(x), "__globals__")` breakout chains.
- **A determinism guard** — the clock, the RNG, and the no-arg
  `datetime`/`date` constructors are bound to sentinels that raise, so an
  *accidentally* nondeterministic script fails fast instead of breaking resume.

Together these turn the guard from "advisory" into a real barrier against the
common one-line escapes.

### What it does **NOT** protect against

The in-process guard is **not a substitute for OS-level isolation**. It does
not bound CPU, memory, wall-clock, or recursion; it cannot stop every
conceivable escape from a determined adversary sharing your interpreter; and by
default (`SandboxConfig(enabled=False)`) the script runs **in your own Python
process**.

> **⚠️ Do not feed scripts from untrusted sources to a default-configured
> `WorkflowMiddleware`.** The orchestrator model is assumed to be one *you*
> chose and prompt. If you need to run genuinely untrusted scripts, run the
> whole process inside an OS sandbox / container with CPU+memory limits. The
> `SandboxConfig` seam (`workflow_middleware/sandbox.py`) is the intended hook
> for an IPC-isolated backend, but it ships as a **no-op stub** today.

## Reporting a vulnerability

If you find a sandbox-escape or other security issue, please **do not open a
public issue**. Email the maintainer at **emanuele@oraion.com** with a
description and, ideally, a minimal reproducing script. You'll get an
acknowledgement within a few days.
