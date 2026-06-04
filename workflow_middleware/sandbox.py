"""Sandbox seam (Phase 4 STUB).

Documents the planned ``srt`` (Seatbelt/bubblewrap) OS-isolation + IPC-bridge
spike (WORKFLOW_MIDDLEWARE_PLAN.md Q2/Phase 4): the model's deterministic
control-flow runs *isolated* while each ``agent()`` call marshals across an IPC
bridge to the host that owns the durable ``@entrypoint``/``@task`` engine and
the real leaves. Today this is a **no-op passthrough** so the executor already
calls through the future boundary — flipping the seam to a real implementation
becomes a single-spot change.

Why a seam now, isolation later
-------------------------------
``executor.run_workflow_script`` wraps its ``compile + exec`` step in
:func:`run_in_sandbox`::

    sandbox.run_in_sandbox(lambda: exec(code, g), config=config.sandbox)

So the trust boundary between "model-written code" and "host process" is
already drawn in the call graph. The executor's :func:`build_reduced_builtins`
+ AST ``meta`` validation + determinism sentinels are *in-process* defence; this
module is where *OS-level* defence (the second wall) will land.

Planned architecture (Phase 4 — ``srt`` + IPC bridge)
-----------------------------------------------------
The model script is pure deterministic control-flow; the only side effects it
can request are the injected primitives (``agent`` / ``parallel`` / ``pipeline``
/ ``phase`` / ``log``), all of which ultimately funnel into one host-owned leaf
call. That asymmetry is what makes isolation tractable:

1. **Isolated child.** ``compile + exec`` of the script + the synchronous /
   ``asyncio`` control-flow runs inside an OS sandbox:
       * macOS: Seatbelt (``sandbox-exec`` profile) — the ``srt`` backend.
       * Linux: ``bubblewrap`` (``bwrap``) — also the ``srt`` backend.
   The child gets an **ephemeral, writable-only-in-/tmp** filesystem view, no
   network, and a tight syscall surface.
2. **IPC bridge.** ``agent(...)`` inside the child does NOT run a leaf; it
   serialises ``(prompt, schema-spec, agent_type, label)`` over a pipe / unix
   socket to the **host** process. The host owns the durable
   ``@entrypoint``/``@task`` engine, the checkpointer, the live model client,
   and the API keys. It runs the real leaf, then marshals a msgpack-safe
   :class:`workflow_middleware.leaves.LeafResult` back across the bridge. The
   child never holds a Semaphore, a client, or a secret — only the host does.
3. **Host stays authoritative.** Resume / memoization / budget / concurrency
   cap all remain host-side exactly as today; the child is replaceable and
   untrusted.

Security checklist (the contract the real backend must satisfy)
---------------------------------------------------------------
The no-op below satisfies *none* of these yet — they are the acceptance
criteria for replacing the stub:

* **No secrets in the sandbox.** API keys, tokens, env, and the model client
  live ONLY in the host. The child receives prompts/results over the bridge,
  never credentials. Scrub the child environment (empty ``env``).
* **Reduced builtins / no import.** Defence-in-depth on top of the executor's
  :func:`build_reduced_builtins`: the OS sandbox must also deny ``import`` of
  native modules and block ``ctypes``/``__import__`` escape paths even if a
  builtin leaks.
* **Ephemeral filesystem.** Read-only root; a fresh ``tmpfs`` (or a throwaway
  temp dir) for the only writable mount; nothing persists across runs; no
  access to the user's home, cwd, or project tree.
* **CPU / memory / time limits.** ``RLIMIT_CPU``, ``RLIMIT_AS`` (address space),
  and a wall-clock deadline (kill the child past it). Bounded child count.
* **No network.** Deny all sockets in the sandbox profile; the only egress is
  the single host-controlled IPC channel.
* **AST validation.** Keep the executor's literal-only ``meta`` check and the
  node-whitelist; the sandbox is the *second* wall, never the first. Validate
  before exec, isolate during exec.

Until every box above is checked, callers MUST keep
``config.sandbox.enabled = False``. With ``enabled`` left False (the default),
:func:`run_in_sandbox` is a transparent passthrough and the executor behaves
exactly as it does in-process.

.. note::
   Real OS isolation is **NotImplemented**. See the ``NotImplementedError``
   raised by :func:`run_in_sandbox` when ``config.enabled`` is set with a
   non-``"none"`` backend — it is the marker for the Phase 4 work.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

    from workflow_middleware.config import SandboxConfig

T = TypeVar("T")

# --- Phase 4 marker -------------------------------------------------------
#: Whether real OS-level isolation is wired. Always ``False`` until the
#: ``srt`` + IPC-bridge spike (WORKFLOW_MIDDLEWARE_PLAN.md Q2/Phase 4) lands.
#: The executor reads nothing from this today; it documents the seam's status.
SANDBOX_AVAILABLE: bool = False


def run_in_sandbox(
    fn: Callable[[], T],
    *,
    config: SandboxConfig,
) -> T:
    """Execute ``fn()`` under OS isolation.

    STUB: currently calls ``fn()`` directly (no-op passthrough) regardless of
    ``config`` when ``config.enabled`` is False (the default). The executor
    wraps its ``compile + exec`` step in this call so the isolation boundary
    already exists in the call graph; flipping the stub to a real backend is a
    single-spot change.

    When ``config.enabled`` is True and ``config.backend != "none"``, a
    :class:`NotImplementedError` is raised with a pointer to Phase 4 — callers
    must keep ``config.sandbox.enabled = False`` until the ``srt`` + IPC bridge
    lands (see this module's docstring for the security checklist that the real
    backend must satisfy).

    Args:
        fn: A zero-argument callable to run inside the (future) sandbox. In the
            executor this is ``lambda: exec(code, g)``.
        config: The :class:`workflow_middleware.config.SandboxConfig` for this
            run. ``enabled`` gates the seam; ``backend`` selects the future
            isolation mechanism (``"srt"`` = Seatbelt/bubblewrap).

    Returns:
        The value returned by ``fn()``.

    Raises:
        NotImplementedError: If real isolation is requested
            (``config.enabled`` and ``config.backend != "none"``) — OS-level
            isolation is not implemented yet.
    """
    if config.enabled and config.backend != "none":
        raise NotImplementedError(
            "OS-level sandbox isolation is not implemented yet "
            f"(requested backend={config.backend!r}). This is the Phase 4 seam: "
            "the srt (Seatbelt/bubblewrap) + IPC-bridge spike "
            "(WORKFLOW_MIDDLEWARE_PLAN.md Q2/Phase 4). Keep "
            "WorkflowConfig.sandbox.enabled=False until that work lands. See the "
            "workflow_middleware.sandbox module docstring for the security checklist."
        )
    # No-op passthrough: run in-process. The executor's reduced __builtins__,
    # AST meta validation, and determinism sentinels remain the active defence.
    return fn()
