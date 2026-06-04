"""Runtime configuration for the Deep Research Live demo.

Reads settings from the environment (after loading ``.env`` via python-dotenv)
into a frozen :class:`Settings` dataclass. Secrets are never printed; only
boolean presence flags are exposed for the API key and LangSmith vars.

See PROTOCOL.md section 3 (``server/config.py``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load demos/deep-research-live/.env (this file lives in .../server/config.py,
# so the .env sits one directory up). Missing file => no-op (override=False).
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH)


def _env(name: str, default: str) -> str:
    """Return ``os.environ[name]`` stripped, falling back to ``default``."""
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def _env_int(name: str, default: int) -> int:
    """Return an int env var, falling back to ``default`` on absence/parse error."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Resolved demo settings (read once from the environment).

    Attributes:
        mode: Run mode -- ``"anthropic"`` (real orchestrator) or ``"fake"``.
        model: Anthropic model id used by the orchestrator + inherited leaves.
        max_parallel: Concurrency cap forwarded to ``WorkflowConfig``.
        host/port: uvicorn bind address.
        has_anthropic_key: Presence flag for ``ANTHROPIC_API_KEY`` (never the value).
        langsmith_tracing: Presence/truthiness flag for ``LANGSMITH_TRACING``.
        has_langsmith_key: Presence flag for ``LANGSMITH_API_KEY``.
    """

    mode: str
    model: str
    max_parallel: int
    host: str
    port: int
    has_anthropic_key: bool
    langsmith_tracing: bool
    has_langsmith_key: bool


def load_settings() -> Settings:
    """Build a :class:`Settings` from the current environment."""
    return Settings(
        mode=_env("DEEP_RESEARCH_MODE", "anthropic").lower(),
        model=_env("DEEP_RESEARCH_MODEL", "claude-haiku-4-5"),
        max_parallel=_env_int("DEEP_RESEARCH_MAX_PARALLEL", 8),
        host=_env("DEEP_RESEARCH_HOST", "127.0.0.1"),
        port=_env_int("DEEP_RESEARCH_PORT", 8000),
        has_anthropic_key=bool(os.environ.get("ANTHROPIC_API_KEY", "").strip()),
        langsmith_tracing=_env("LANGSMITH_TRACING", "").lower() in {"1", "true", "yes", "on"},
        has_langsmith_key=bool(os.environ.get("LANGSMITH_API_KEY", "").strip()),
    )


# A module-level singleton is convenient for the FastAPI app + runner.
settings = load_settings()
