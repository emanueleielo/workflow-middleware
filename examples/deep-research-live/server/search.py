"""The ``web_search`` tool: defensive DuckDuckGo search via the ``ddgs`` package.

Exposed as a LangChain tool (sync + async) so ``create_agent`` (and thus every
inherited leaf agent) can call it. The blocking ``ddgs`` call is offloaded to a
worker thread on the async path; any failure (DuckDuckGo rate-limits
aggressively) is swallowed and a short "no results" sentinel is returned -- this
tool NEVER raises.

See PROTOCOL.md section 3 (``server/search.py``) and section 0 (search policy).
"""

from __future__ import annotations

import asyncio

from langchain_core.tools import StructuredTool

_MAX_RESULTS = 5
_SNIPPET_CHARS = 240
_UNAVAILABLE = "web_search unavailable right now (no results)."

_DESCRIPTION = (
    "Search the web (DuckDuckGo) and return up to five results formatted as "
    "'title — url — snippet' lines. Use this to ground every factual claim and "
    "to collect the source URLs."
)


def _search_blocking(query: str) -> str:
    """Run the blocking DuckDuckGo search and format the results.

    Returns a readable ``title -- url -- snippet`` list, or the unavailable
    sentinel on any failure (import error, rate-limit, empty results, ...).
    Never raises.
    """
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=_MAX_RESULTS))
    except Exception:
        return _UNAVAILABLE

    if not results:
        return _UNAVAILABLE

    lines: list[str] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip() or "(untitled)"
        url = str(item.get("href") or item.get("url") or "").strip() or "(no url)"
        snippet = str(item.get("body") or item.get("snippet") or "").strip()
        if len(snippet) > _SNIPPET_CHARS:
            snippet = snippet[: _SNIPPET_CHARS - 1].rstrip() + "…"
        lines.append(f"- {title} — {url} — {snippet}")

    if not lines:
        return _UNAVAILABLE
    return "\n".join(lines)


def _web_search(query: str) -> str:
    """Sync tool entry point (no running loop): call the blocking search directly."""
    return _search_blocking(query)


async def _web_search_async(query: str) -> str:
    """Async tool entry point: offload the blocking ``ddgs`` call to a thread."""
    return await asyncio.to_thread(_search_blocking, query)


# A StructuredTool carrying BOTH a sync func and an async coroutine so leaves
# inherit a tool that works on whichever path create_agent drives.
web_search = StructuredTool.from_function(
    name="web_search",
    func=_web_search,
    coroutine=_web_search_async,
    description=_DESCRIPTION,
)
