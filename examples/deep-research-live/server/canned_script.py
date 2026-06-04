"""The canned orchestration script for ``fake`` mode.

A VALID sandbox script (pure-literal ``meta`` + ``async def main()`` using only
the injected primitives) matching the Deep Research pipeline + label convention
from PROTOCOL.md sections 2c and 3. ``fake`` mode runs this directly through
``run_workflow_script`` with the :class:`~server.backends.ScriptedResearchBackend`
so the whole UI animates offline -- no model, no network, no key.

The ``Search+`` growth fan-out is UNCONDITIONAL here (unlike the real path,
which only grows when the verify step names missing angles) so the runtime
graph-growth beat always shows in the offline demo.
"""

from __future__ import annotations

CANNED_SCRIPT: str = '''
meta = {
    "name": "deep_research_canned",
    "description": "Offline Deep Research pipeline: scope -> search -> verify -> search+ -> synth.",
    "phases": [
        {"title": "Scope", "detail": "break into angles"},
        {"title": "Search", "detail": "parallel research"},
        {"title": "Verify", "detail": "review and refute"},
        {"title": "Search+", "detail": "fill the gaps"},
        {"title": "Synthesize", "detail": "cited report"},
    ],
}


async def main():
    question = args["question"]

    phase("Scope")
    log("Breaking the question into distinct research angles.")
    scope = await agent(
        "Break this research question into 5 distinct, non-overlapping angles: "
        + question,
        None,
        "planner",
        "scope",
    )

    phase("Search")
    log("Fanning out one researcher per angle.")
    angles = [
        "Background and definitions",
        "Current state and key players",
        "Evidence and data",
        "Risks and criticisms",
        "Outlook and what comes next",
    ]
    findings = await parallel([
        (lambda a=a: agent(
            "Use web_search to research this angle and return a short grounded "
            "summary with source URLs. Angle: " + a + ". Question: " + question,
            None,
            "researcher",
            "leaf:" + a,
        ))
        for a in angles
    ])

    phase("Verify")
    log("Adversarially reviewing the findings for weak claims and gaps.")
    verdict = await agent(
        "Adversarially review these findings, flag weak or unsupported claims, "
        "and name up to 2 important missing angles. Findings: "
        + str(findings),
        None,
        "verifier",
        "verify",
    )

    phase("Search+")
    log("Growing the graph: researching the missing angles named by verify.")
    missing = [
        "Regulatory and policy context",
        "Comparable cases and precedents",
    ]
    more = await parallel([
        (lambda m=m: agent(
            "Use web_search to research this newly identified angle and return a "
            "short grounded summary with source URLs. Angle: " + m
            + ". Question: " + question,
            None,
            "researcher",
            "leaf+:" + m,
        ))
        for m in missing
    ])

    phase("Synthesize")
    log("Writing the final cited markdown report.")
    report = await agent(
        "Write a concise markdown report answering the question, grounding every "
        "claim in these findings with [n] citation markers and a numbered Sources "
        "list. Question: " + question + " Findings: " + str(findings) + " "
        + str(more) + " Review: " + str(verdict),
        None,
        "synthesizer",
        "synth",
    )

    return report
'''
