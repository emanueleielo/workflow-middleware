"""Real usage example for workflow-middleware.

Plug ``WorkflowMiddleware`` into a real ``create_agent`` and let an Anthropic
model decide when to call the ``run_workflow`` tool. The middleware appends the
workflow guidance to the system prompt, registers the ``run_workflow`` tool, and
leaf agents inherit the orchestrator's model and tools.

This script is GUARDED: it only invokes the model when ``ANTHROPIC_API_KEY`` is
set. Otherwise it prints how to run it (no network, no keys required to import).

Run::

    export ANTHROPIC_API_KEY=sk-ant-...
    python examples/real_usage.py
"""

from __future__ import annotations

import os

from langchain.agents import create_agent

from workflow_middleware import WorkflowConfig, WorkflowMiddleware

# The orchestrator's tools; leaf agents inherit them. Empty here for a minimal,
# dependency-free example — add your own BaseTool instances as needed.
TOOLS: list = []

# Build the agent once at import time: this exercises tool registration and
# guidance injection without any network call.
agent_graph = create_agent(
    "claude-sonnet-4-5",  # or any model id; needs ANTHROPIC_API_KEY
    tools=TOOLS,  # the orchestrator's tools; leaves inherit them
    middleware=[WorkflowMiddleware(WorkflowConfig(include_patterns=True))],
)


def run() -> None:
    """Invoke the orchestrator on an audit task that benefits from a workflow."""
    out = agent_graph.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Thoroughly audit auth.py for security bugs using a workflow.",
                }
            ]
        }
    )
    print(out["messages"][-1].content)


if __name__ == "__main__":
    if os.environ.get("ANTHROPIC_API_KEY"):
        run()
    else:
        print(
            "ANTHROPIC_API_KEY is not set — skipping the live model call.\n"
            "\n"
            "To run this example against a real Anthropic model:\n"
            "    export ANTHROPIC_API_KEY=sk-ant-...\n"
            "    python examples/real_usage.py\n"
            "\n"
            "The agent graph was still constructed above, so WorkflowMiddleware\n"
            "registered the run_workflow tool and is ready to inject guidance.\n"
            "For a fully offline demo (no keys, FakeLeafBackend), see\n"
            "examples/basic_usage.py."
        )
