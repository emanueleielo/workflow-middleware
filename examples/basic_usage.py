"""Offline usage example for workflow-middleware.

Drives the workflow runtime directly against ``FakeLeafBackend`` — no
``create_agent``, no model, no network, no API keys. Running this file
exercises the full executor pipeline:

* ``meta`` extraction (AST literal-only validation),
* the ``parallel`` barrier (gather all leaf results),
* the error->None policy applied by ``parallel`` (a thunk that raises
  becomes ``None`` in its slot),
* budget aggregation across leaves,

and prints the workflow result plus the run summary.

Run with::

    python examples/basic_usage.py
"""

from __future__ import annotations

import asyncio

from workflow_middleware import FakeLeafBackend, WorkflowConfig, run_workflow_script

# The model-written orchestration script. It sees ONLY the injected primitives
# (agent / parallel / pipeline / phase / log / args / budget) — never @task or
# @entrypoint, and no imports. One reviewer per dimension, fanned out under the
# parallel barrier; failed slots come back as None and are filtered out.
SCRIPT = '''\
meta = {
    "name": "demo-fanout",
    "description": "Fan out three reviewers and collect their findings",
    "phases": [{"title": "Review", "detail": "one reviewer per dimension"}],
}

async def main():
    phase("Review")
    log(f"reviewing {args['target']}")
    findings = await parallel([
        (lambda d=d: agent(f"Review {args['target']} for {d}", label=d))
        for d in ("correctness", "security", "perf")
    ])
    return {"findings": [f for f in findings if f]}
'''


async def run() -> None:
    """Execute the offline workflow script and print its result + summary."""

    result, summary = await run_workflow_script(
        SCRIPT,
        args={"target": "auth.py"},
        backend=FakeLeafBackend(),
        config=WorkflowConfig(),
        thread_id="demo-1",
    )
    print("result:", result)
    print("summary:", summary)


if __name__ == "__main__":
    asyncio.run(run())
