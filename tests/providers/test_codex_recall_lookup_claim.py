"""Recalling an earlier task's lookup outcome is not a fresh lookup claim (#589).

The fixed transport output is synthetic. These tests establish the guard's verdict on
one sentence given the turn's context; they are not evidence of model behaviour.
"""

import pytest
from test_codex_app_server import FakeCodexTransport, FakeWorkToolHandler
from test_codex_status_after_lookup import Lookup

from hermes_realtime.conversation.context import ConversationMessage, RecentTaskResult
from hermes_realtime.conversation.streaming import (
    ConversationInferenceRequest,
    ConversationPromptUpdate,
    ModelOutputRefused,
)
from hermes_realtime.providers.codex_app_server import CodexAppServerStreamingInference

_RECALL_QUESTION = "What did the earlier task report?"
# Routes to the bounded foreground lookup, so a lookup runs this turn.
_FRESH_QUESTION = "Explain their situation as of today in detail."
_REFUSAL_MARKER = '[codex-output-refusal] {"refusal":"unverified_lookup_claim","version":1}\n'


def _request(*, result_status=None, fresh=False, update=False):
    return ConversationInferenceRequest(
        revision=3,
        messages=(ConversationMessage("user", _FRESH_QUESTION if fresh else _RECALL_QUESTION),),
        active_tasks=(),
        terminal_task_count=1 if update else 0,
        recent_task_results=() if result_status is None else (RecentTaskResult(
            "task_earlier", "SYNTHETIC_OBJECTIVE", result_status, "SYNTHETIC_RESULT",
        ),),
        updates=(ConversationPromptUpdate(
            sequence=1, task_id="task_update", status="completed", text="SYNTHETIC_UPDATE",
        ),) if update else (),
    )


def _adapter(output):
    transport = FakeCodexTransport(assistant_delta=output)
    lookup = Lookup()
    inference = CodexAppServerStreamingInference(
        model="gpt-5.6-terra", effort="low", transport_factory=lambda: transport,
        current_fact_lookup=lookup,
    )
    inference.bind_work_tools(FakeWorkToolHandler())
    return inference, lookup


async def _assert_allowed(output, request, *, lookup_ran=False):
    inference, lookup = _adapter(output)
    try:
        parts = [part async for part in inference.stream(request, turn_id="turn_recall")]
        assert " ".join(parts) == output
        assert lookup.queries == ([_FRESH_QUESTION] if lookup_ran else [])
    finally:
        await inference.close()


async def _assert_refused(output, request, capsys):
    inference, lookup = _adapter(output)
    parts = []
    try:
        with pytest.raises(ModelOutputRefused) as caught:
            async for part in inference.stream(request, turn_id="turn_recall"):
                parts.append(part)
        assert type(caught.value) is ModelOutputRefused
        assert caught.value.category == "unverified_lookup_claim"
        assert parts == []
        assert lookup.queries == []
        assert capsys.readouterr().out == _REFUSAL_MARKER
    finally:
        await inference.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("row", "output", "result_status", "fresh", "allowed"), [
    (1, "The earlier search didn't turn up a date.", "completed", False, True),
    (2, "That lookup failed before finding anything.", "failed", False, True),
    (3, "That search timed out earlier.", "interrupted", False, True),
    (4, "The search didn't find it.", None, False, False),
    (5, "I searched for that.", "completed", False, False),
    (6, "I looked it up just now.", None, True, True),
    (7, "The live lookup failed.", "failed", False, False),
    (8, "The earlier search didn't find it, so I searched again.", "completed", False, False),
    # Row 8 without a freshness word: the first-person form alone must refuse it.
    (9, "The earlier search didn't find it, so I searched elsewhere.", "completed", False, False),
])
async def test_lookup_claim_verdict_table(row, output, result_status, fresh, allowed, capsys):
    request = _request(result_status=result_status, fresh=fresh)
    if allowed:
        await _assert_allowed(output, request, lookup_ran=fresh)
    else:
        await _assert_refused(output, request, capsys)


@pytest.mark.asyncio
async def test_recall_context_from_updates_alone_admits_an_outcome_recall():
    await _assert_allowed("The earlier search didn't turn up a date.", _request(update=True))


@pytest.mark.asyncio
async def test_updates_alone_do_not_admit_a_fresh_outcome_claim(capsys):
    await _assert_refused("The search failed again.", _request(update=True), capsys)


@pytest.mark.asyncio
async def test_final_flush_admits_an_outcome_recall_with_recall_context():
    # No sentence end arrives, so only the final flush sees this sentence.
    await _assert_allowed(
        "The earlier search didn't turn up a date", _request(result_status="completed"),
    )


@pytest.mark.asyncio
async def test_final_flush_still_refuses_an_outcome_claim_without_recall_context(capsys):
    await _assert_refused("The earlier search didn't turn up a date", _request(), capsys)
