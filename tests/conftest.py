"""Shared pytest fixtures for the Workflow Middleware test suite.

Provides offline, deterministic building blocks every test module reuses: a
default :class:`~workflow_middleware.config.WorkflowConfig`, a
:class:`~workflow_middleware.leaves.FakeLeafBackend` (no model, no keys), a
:class:`~workflow_middleware.leaves.FakeLeafBackend`-backed
:class:`~workflow_middleware.runtime.Runtime`, and a paste-ready workflow
script string exercising ``meta``, ``parallel``, the error->None filter, and
budget aggregation.

Async tests need no marker: ``asyncio_mode = "auto"`` is set in
``pyproject.toml`` (``[tool.pytest.ini_options]``).
"""

from __future__ import annotations

import pytest

from workflow_middleware.config import WorkflowConfig
from workflow_middleware.leaves import FakeLeafBackend
from workflow_middleware.runtime import Runtime

# ---------------------------------------------------------------------------
# Sample script
# ---------------------------------------------------------------------------

# A complete model-shaped workflow script: a pure-literal ``meta`` block plus an
# ``async def main()`` using only the injected primitives. Exercises meta
# extraction, the ``parallel`` barrier, the error->None filter, and budget
# aggregation -- runs green offline against FakeLeafBackend, zero env vars.
SAMPLE_SCRIPT = '''\
meta = {
    "name": "demo-fanout",
    "description": "Fan out three reviewers and collect their findings",
    "phases": [{"title": "Review", "detail": "one reviewer per dimension"}],
}

async def main():
    phase("Review")
    log("starting review")
    findings = await parallel([
        (lambda d=d: agent(f"Review for {d}", label=d))
        for d in ("correctness", "security", "perf")
    ])
    return {"findings": [f for f in findings if f]}
'''


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def config() -> WorkflowConfig:
    """A default :class:`WorkflowConfig` (unlimited budget, default caps)."""
    return WorkflowConfig()


@pytest.fixture
def fake_backend() -> FakeLeafBackend:
    """A deterministic offline :class:`FakeLeafBackend` (no model, no keys)."""
    return FakeLeafBackend()


@pytest.fixture
def runtime(fake_backend: FakeLeafBackend, config: WorkflowConfig) -> Runtime:
    """A :class:`Runtime` wired to the :class:`FakeLeafBackend`.

    Uses the default leaf runner (``backend.run`` directly) so primitive tests
    do not need the executor's ``@task`` seam. ``args`` is an empty dict.
    """
    return Runtime(backend=fake_backend, args={}, config=config)


@pytest.fixture
def sample_script() -> str:
    """The paste-ready offline workflow script (see :data:`SAMPLE_SCRIPT`)."""
    return SAMPLE_SCRIPT
