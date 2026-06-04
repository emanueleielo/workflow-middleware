"""Offline leaf backend for ``fake`` mode.

:class:`ScriptedResearchBackend` implements the ``LeafBackend`` protocol with
curated, plausible ENGLISH text per role (parsed from ``label``) and small
per-role ``asyncio.sleep`` pacing so the offline UI animation feels alive. No
network, no model, no keys. ``tokens = len(prompt)`` so the budget aggregation
is exercised exactly as it would be with real ``usage_metadata``.

Role parsing follows PROTOCOL.md section 2c (``label.split(":", 1)``): the part
before the first colon is the role (``scope`` / ``leaf`` / ``verify`` /
``leaf+`` / ``synth``); the part after, when present, is a short title.

See PROTOCOL.md section 3 (``server/backends.py``).
"""

from __future__ import annotations

import asyncio
from typing import Any

from workflow_middleware.leaves import LeafResult

# Per-role pacing (seconds) so the offline animation breathes. Search leaves are
# the busy fan-out, so they pace a touch slower; synth lingers longest.
_PACING: dict[str, float] = {
    "scope": 0.45,
    "leaf": 0.6,
    "leaf+": 0.55,
    "verify": 0.5,
    "synth": 0.7,
}
_DEFAULT_PACE = 0.4


def _parse_role_title(label: str | None) -> tuple[str, str]:
    """Derive ``(role, title)`` from a label (``label.split(":", 1)``).

    No colon => the whole label is the role and the title is empty. ``None`` =>
    role ``"leaf"`` (graceful degradation per the front-end convention).
    """
    if not label:
        return "leaf", ""
    role, _, title = label.partition(":")
    return role, title


class ScriptedResearchBackend:
    """Deterministic, offline ``LeafBackend`` producing curated research prose.

    Returns plausible English ``LeafResult.text`` keyed off the role parsed from
    ``label`` (scope / leaf / leaf+ / verify / synth). Uses fake-but-plausible
    URLs; performs NO I/O beyond ``asyncio.sleep`` pacing.
    """

    async def run(
        self,
        prompt: str,
        *,
        schema: Any | None = None,
        agent_type: str | None = None,
        label: str | None = None,
    ) -> LeafResult:
        """Return a curated :class:`LeafResult` for the role parsed from ``label``."""
        role, title = _parse_role_title(label)
        await asyncio.sleep(_PACING.get(role, _DEFAULT_PACE))

        text = self._text_for(role, title, prompt)
        return LeafResult(text=text, structured=None, tokens=len(prompt))

    # --- per-role copy ---

    def _text_for(self, role: str, title: str, prompt: str) -> str:
        """Dispatch to the per-role prose generator."""
        if role == "scope":
            return self._scope_text()
        if role == "verify":
            return self._verify_text()
        if role == "synth":
            return self._synth_text(prompt)
        # leaf / leaf+ / unknown -> a grounded-looking finding for the title.
        return self._finding_text(title or "this angle")

    @staticmethod
    def _scope_text() -> str:
        return (
            "I split the question into 5 distinct, non-overlapping research angles:\n"
            "1. Background and core definitions\n"
            "2. Current state of the field and the key players\n"
            "3. The strongest supporting evidence and data\n"
            "4. Risks, criticisms, and open disagreements\n"
            "5. Outlook and what is likely to happen next\n"
            "Each angle is independent enough to research in parallel without "
            "overlap."
        )

    @staticmethod
    def _finding_text(title: str) -> str:
        slug = "".join(c.lower() if c.isalnum() else "-" for c in title).strip("-") or "topic"
        return (
            f"On \"{title}\": the most credible sources converge on a clear, "
            f"if still-evolving, picture. Reported figures and timelines are "
            f"broadly consistent across independent outlets, though a few claims "
            f"rest on a single primary source and should be treated as "
            f"provisional.\n"
            f"Sources:\n"
            f"- https://example.org/research/{slug}\n"
            f"- https://news.example.com/2026/{slug}-overview"
        )

    @staticmethod
    def _verify_text() -> str:
        return (
            "Adversarial review of the findings:\n"
            "- Weak claim: several quantitative figures trace back to a single "
            "primary source and lack independent corroboration.\n"
            "- Weak claim: one causal assertion is stated more confidently than "
            "the cited evidence supports.\n"
            "Missing angles worth covering (up to 2):\n"
            "1. Regulatory and policy context\n"
            "2. Comparable cases and historical precedents"
        )

    @staticmethod
    def _synth_text(prompt: str) -> str:
        question = ScriptedResearchBackend._extract_question(prompt)
        return (
            f"# Research Report\n\n"
            f"**Question:** {question}\n\n"
            f"## Summary\n"
            f"The evidence points to a coherent answer with a few well-marked "
            f"caveats. Background and definitions are settled [1], the current "
            f"landscape is dominated by a small set of established players [2], "
            f"and the supporting data is broadly consistent across independent "
            f"sources [3]. The main open questions concern the documented risks "
            f"[4] and the medium-term outlook [5].\n\n"
            f"## Key findings\n"
            f"- Foundations are well established and uncontested [1].\n"
            f"- Momentum is real but concentrated; watch the leading players [2].\n"
            f"- Quantitative claims are mostly corroborated, with a few resting "
            f"on a single source [3].\n"
            f"- Regulatory and policy context remains the largest uncertainty [4].\n\n"
            f"## Sources\n"
            f"1. https://example.org/research/background\n"
            f"2. https://news.example.com/2026/current-state\n"
            f"3. https://data.example.org/evidence\n"
            f"4. https://policy.example.gov/context\n"
            f"5. https://example.org/research/outlook"
        )

    @staticmethod
    def _extract_question(prompt: str) -> str:
        """Best-effort pull of the research question out of the synth prompt.

        The canned synth prompt embeds ``Question: <q> Findings: ...``; grab the
        slice in between. Falls back to a trimmed prompt when the markers are
        absent so the report always references the user's ask.
        """
        marker = "Question:"
        if marker in prompt:
            after = prompt.split(marker, 1)[1]
            question = after.split("Findings:", 1)[0].strip()
            if question:
                return question[:300]
        trimmed = prompt.strip()
        return (trimmed[:200] + "…") if len(trimmed) > 200 else trimmed
