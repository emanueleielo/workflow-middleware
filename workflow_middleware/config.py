"""Configuration for the Workflow Middleware.

Defines ``WorkflowConfig`` controlling concurrency, agent caps, default leaf
model, token budget, opt-in guidance injection, and sandbox options. Reuses
Claude Code Workflow defaults; see WORKFLOW_MIDDLEWARE_PLAN.md (D5/D6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from langchain.chat_models import BaseChatModel


@dataclass
class BudgetConfig:
    """Token-ceiling controls for a single workflow run."""

    total: int | None = None
    """Lifetime token ceiling across all leaf agents in one run. None = unlimited."""

    def __post_init__(self) -> None:
        if self.total is not None and self.total < 0:
            raise ValueError(f"BudgetConfig.total must be >= 0 or None, got {self.total!r}")


@dataclass
class SandboxConfig:
    """OS-isolation options (Phase 4 stub seam; currently no-op)."""

    enabled: bool = False
    """When True, route exec through the sandbox seam. Currently a no-op passthrough."""

    backend: Literal["none", "srt"] = "none"
    """Isolation backend. 'srt' (Seatbelt/bubblewrap) reserved for Phase 4."""


@dataclass
class WorkflowConfig:
    """Master configuration for the Workflow Middleware."""

    # --- Leaf model ---
    leaf_model: str | BaseChatModel | None = None
    """Model for leaf agents. None => inherit the orchestrator's model (subagent default)."""

    # --- Concurrency ---
    max_concurrency: int | None = None
    """Cap on concurrent agent() calls. None => min(16, os.cpu_count()-2) resolved at runtime."""

    max_agents_total: int = 1000
    """Lifetime cap on total agent() spawns per workflow run."""

    # --- Budget ---
    budget: BudgetConfig = None  # type: ignore[assignment]
    """Token budget controls."""

    # --- Opt-in guidance ---
    inject_workflow_guidance: bool = True
    """Append WORKFLOW_GUIDANCE to the orchestrator system prompt in wrap_model_call."""

    include_patterns: bool = False
    """When True, also append the PATTERNS library to the injected guidance."""

    system_prompt: str | None = None
    """Override text appended instead of WORKFLOW_GUIDANCE. None => use WORKFLOW_GUIDANCE."""

    # --- Leaf behavior ---
    leaf_prompt_addendum: str | None = None
    """Override LEAF_PROMPT_ADDENDUM appended to each leaf. None => use the default."""

    # --- Sandbox ---
    sandbox: SandboxConfig = None  # type: ignore[assignment]
    """OS-isolation options (Phase 4)."""

    def __post_init__(self) -> None:
        if self.budget is None:
            self.budget = BudgetConfig()
        if self.sandbox is None:
            self.sandbox = SandboxConfig()
        # asyncio.Semaphore(0) would make every agent() call wait forever, and
        # a negative value only fails later, deep inside the run.
        if self.max_concurrency is not None and self.max_concurrency < 1:
            raise ValueError(
                f"WorkflowConfig.max_concurrency must be >= 1 or None, got {self.max_concurrency!r}"
            )
        if self.max_agents_total < 0:
            raise ValueError(
                f"WorkflowConfig.max_agents_total must be >= 0, got {self.max_agents_total!r}"
            )
