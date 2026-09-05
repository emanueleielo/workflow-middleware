"""Tests for the sandbox seam (``workflow_middleware.sandbox``)."""

from __future__ import annotations

import pytest

from workflow_middleware import FakeLeafBackend, WorkflowConfig, run_workflow_script
from workflow_middleware.config import SandboxConfig
from workflow_middleware.sandbox import run_in_sandbox

_SCRIPT = 'meta = {"name": "s", "description": "d"}\nasync def main():\n    return 7\n'


def test_disabled_is_a_passthrough() -> None:
    assert run_in_sandbox(lambda: 41 + 1, config=SandboxConfig()) == 42


def test_enabled_with_none_backend_is_a_passthrough() -> None:
    assert run_in_sandbox(lambda: "ok", config=SandboxConfig(enabled=True, backend="none")) == "ok"


def test_requesting_real_isolation_raises_not_implemented() -> None:
    # The documented contract: asking for OS isolation must fail loudly,
    # never silently run the script in-process.
    ran = []
    with pytest.raises(NotImplementedError):
        run_in_sandbox(lambda: ran.append(1), config=SandboxConfig(enabled=True, backend="srt"))
    assert ran == []


async def test_executor_refuses_to_run_when_srt_requested() -> None:
    config = WorkflowConfig(sandbox=SandboxConfig(enabled=True, backend="srt"))
    with pytest.raises(NotImplementedError):
        await run_workflow_script(
            _SCRIPT, args=None, backend=FakeLeafBackend(), config=config, thread_id="sbx"
        )
