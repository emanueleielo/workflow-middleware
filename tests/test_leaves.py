"""Tests for :mod:`workflow_middleware.leaves`."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from workflow_middleware.leaves import _aggregate_tokens


def _ai(usage: dict[str, int] | None) -> AIMessage:
    msg = AIMessage(content="x")
    if usage is not None:
        msg.usage_metadata = usage  # type: ignore[assignment]
    return msg


class TestAggregateTokens:
    def test_sums_output_tokens_across_ai_messages(self) -> None:
        msgs = [
            HumanMessage(content="hi"),
            _ai({"input_tokens": 100, "output_tokens": 7, "total_tokens": 107}),
            ToolMessage(content="r", tool_call_id="t1"),
            _ai({"input_tokens": 200, "output_tokens": 5, "total_tokens": 205}),
        ]
        assert _aggregate_tokens(msgs) == 12

    def test_zero_output_tokens_counts_zero_not_total(self) -> None:
        # A turn that generated nothing must not be billed its input tokens.
        msgs = [_ai({"input_tokens": 500, "output_tokens": 0, "total_tokens": 500})]
        assert _aggregate_tokens(msgs) == 0

    def test_falls_back_to_total_tokens_when_output_missing(self) -> None:
        msgs = [_ai({"total_tokens": 42})]
        assert _aggregate_tokens(msgs) == 42

    def test_no_usage_is_zero(self) -> None:
        assert _aggregate_tokens([_ai(None), HumanMessage(content="x")]) == 0
