"""Validation tests for :mod:`workflow_middleware.config`."""

from __future__ import annotations

import pytest

from workflow_middleware.config import BudgetConfig, SandboxConfig, WorkflowConfig


def test_defaults_are_filled_in() -> None:
    cfg = WorkflowConfig()
    assert cfg.budget == BudgetConfig()
    assert cfg.sandbox == SandboxConfig()
    assert cfg.max_concurrency is None
    assert cfg.max_agents_total == 1000


@pytest.mark.parametrize("value", [0, -1])
def test_non_positive_max_concurrency_rejected(value: int) -> None:
    # Semaphore(0) would deadlock every agent() call instead of failing.
    with pytest.raises(ValueError, match="max_concurrency"):
        WorkflowConfig(max_concurrency=value)


def test_negative_max_agents_total_rejected() -> None:
    with pytest.raises(ValueError, match="max_agents_total"):
        WorkflowConfig(max_agents_total=-1)


def test_negative_budget_total_rejected() -> None:
    with pytest.raises(ValueError, match="total"):
        BudgetConfig(total=-5)


@pytest.mark.parametrize("kwargs", [{"max_concurrency": 1}, {"max_agents_total": 0}])
def test_boundary_values_accepted(kwargs: dict[str, int]) -> None:
    WorkflowConfig(**kwargs)
    BudgetConfig(total=0)
