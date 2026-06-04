"""Workflow Middleware for DeepAgents.

Turn any LangChain ``create_agent`` into a multi-agent workflow orchestrator
(a Python port of Claude Code's Workflow tool). The orchestrator model writes a
small Python script — a ``meta = {...}`` literal plus ``async def main()`` — that
fans work out across cheap leaf agents using only the injected primitives
(``agent``/``parallel``/``pipeline``/``phase``/``log``/``args``/``budget``). The
middleware registers the ``run_workflow`` tool that compiles and executes that
script in a guarded runtime, and (opt-in) appends ``WORKFLOW_GUIDANCE`` to the
orchestrator's system prompt.

Usage::

    from langchain.agents import create_agent
    from workflow_middleware import WorkflowMiddleware

    agent = create_agent(
        "claude-sonnet-4-5",
        tools=[...],
        middleware=[WorkflowMiddleware()],
    )
"""

from workflow_middleware.config import BudgetConfig, SandboxConfig, WorkflowConfig
from workflow_middleware.executor import (
    MetaError,
    ScriptError,
    SecurityError,
    run_workflow_script,
)
from workflow_middleware.leaves import (
    FakeLeafBackend,
    LangChainLeafBackend,
    LeafBackend,
    LeafResult,
)
from workflow_middleware.middleware import RunWorkflowToolSchema, WorkflowMiddleware
from workflow_middleware.prompts import get_workflow_guidance
from workflow_middleware.runtime import EventSink, Runtime
from workflow_middleware.state import WorkflowEvent, WorkflowState

__all__ = [
    "BudgetConfig",
    "EventSink",
    "FakeLeafBackend",
    "LangChainLeafBackend",
    "LeafBackend",
    "LeafResult",
    "MetaError",
    "RunWorkflowToolSchema",
    "Runtime",
    "SandboxConfig",
    "ScriptError",
    "SecurityError",
    "WorkflowConfig",
    "WorkflowEvent",
    "WorkflowMiddleware",
    "WorkflowState",
    "get_workflow_guidance",
    "run_workflow_script",
]
