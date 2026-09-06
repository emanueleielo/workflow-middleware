"""State types for the Workflow Middleware.

Defines the workflow-run event structure and the state schema tracking
run_workflow invocations and leaf-agent spawns across the session.

Mirrors ``advisor_middleware.state`` (AdvisorEvent + AdvisorState): a typed
per-run event plus a private state schema. As in the advisor package the
event history is actually written by the middleware on each run; see
:meth:`workflow_middleware.middleware.WorkflowMiddleware._run`.
"""

from __future__ import annotations

from typing import Annotated, NotRequired

from langchain.agents.middleware.types import AgentState, PrivateStateAttr
from typing_extensions import TypedDict


class WorkflowEvent(TypedDict):
    """A single completed run_workflow invocation.

    Attributes:
        kind: Event category, ``"run"`` for a completed run_workflow execution.
        detail: Human-readable label (the executed script's ``meta["name"]``).
        agents_spawned: Total leaf ``agent()`` calls made during the run.
        tokens_spent: Aggregated leaf output tokens (``usage_metadata``) for the run.
        phases: Ordered list of ``phase(...)`` titles recorded by the run.
    """

    kind: str
    detail: str
    agents_spawned: int
    tokens_spent: int
    phases: list[str]


class WorkflowState(AgentState):
    """State schema for the Workflow Middleware.

    Extends AgentState with private fields tracking workflow runs.
    All fields use ``PrivateStateAttr`` so they are not leaked to parent graphs.
    """

    _workflow_events: Annotated[NotRequired[list[WorkflowEvent] | None], PrivateStateAttr]
    """History of run_workflow invocations in this session."""

    _workflow_runs_total: Annotated[NotRequired[int], PrivateStateAttr]
    """Lifetime count of run_workflow invocations."""
