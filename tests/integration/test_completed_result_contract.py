"""Model-free API result delivery through authoritative task and host projections."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from hermes_realtime.client import BrowserEventProjection
from hermes_realtime.conversation import (
    ConversationContextStore,
    ConversationTaskController,
    TaskTerminalOutcome,
)
from hermes_realtime.conversation.result_projection import _browser_safe_task_result
from hermes_realtime.conversation.updates import UpdatePolicyInput
from hermes_realtime.host_launcher import ProactiveCompletionUpdatePolicy
from hermes_realtime.result_limits import UNUSABLE_RESULT_NOTICE
from tests.integration.test_hermes_api_result import _MARKER, _RUN_ID, _envelope, _session

_UNSPOKEN = "I couldn't read the answer aloud. Check the task details."


@asynccontextmanager
async def _delivered(output: str) -> AsyncIterator[SimpleNamespace]:
    """Carry one API answer to the page, the speech, the update and the later context."""
    api, authority = _session()
    effects = SimpleNamespace(dispatches=0, cancellations=0)

    class Session:
        async def dispatch(self, request):
            effects.dispatches += 1
            assert request.task_id == authority.task_id
            return api._dispatch_ack(
                request, accepted=True, run_id=authority.protocol_run_id,
            )

        async def next_update(self):
            return await api.next_update()

        async def cancel(self, _request):
            effects.cancellations += 1
            raise AssertionError("completed result must not cause cancellation")

        async def close(self):
            await api.close()

    context = ConversationContextStore()
    controller = ConversationTaskController(
        context=context, session=Session(), session_id="session_api_1",
        id_factory=iter(("release_check", "dispatch_contract")).__next__,
    )
    controller.start()
    try:
        admission = await controller.dispatch(
            objective="Inspect the report.", utterance_id="utterance_1",
        )
        assert admission.accepted
        await api._consume_event(authority, {
            "event": "run.completed", "run_id": _RUN_ID, "output": output,
        })
        completion = await controller.next_completion()
        assert completion.status == "completed"
        assert context.snapshot().active_tasks == ()
        projection = BrowserEventProjection()
        directive = await ProactiveCompletionUpdatePolicy(projection=projection).decide(
            UpdatePolicyInput(sequence=1, completion=completion, context=context.snapshot())
        )
        assert effects.dispatches == 1 and effects.cancellations == 0
        assert authority.terminal and api._record_admitted == []
        yield SimpleNamespace(
            summary=completion.summary,
            page=projection.events_after(0)[-1].data["text"],
            spoken=directive.speech_text,
            update=directive.text,
            later=context.snapshot().recent_task_results[0].text,
        )
    finally:
        await controller.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("character", ["x", "\U0001f30a"])
async def test_maximum_api_result_reaches_browser_without_losing_trailing_source(character):
    tail = "\nObserved at 12:53 local time. Source: https://example.invalid/report"
    detail = character * (1800 - len(tail)) + tail
    output = _envelope("R" * 220, detail)
    async with _delivered(output) as answer:
        assert answer.summary == output
        assert answer.page == detail
        assert len(answer.later) <= 1024


@pytest.mark.asyncio
async def test_whitespace_between_elements_changes_nothing_the_user_gets(capsys):
    output = _envelope("The check passed.", "The check passed twice.")
    async with _delivered(output) as answer:
        expected = answer
    async with _delivered(output.replace("</voice>", "</voice>\r\n \t")) as answer:
        for channel in ("page", "spoken", "update", "later"):
            assert getattr(answer, channel) == getattr(expected, channel), channel
    assert answer.spoken == "The check passed."
    assert capsys.readouterr().out == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(("voice", "replaced"), [
    ("x" * 221, ["length"]),
    ("Open `check.py` first.", ["backtick"]),
    ("`check.py` " * 40, ["backtick", "length"]),
], ids=["length", "backtick", "both"])
async def test_detail_survives_a_spoken_part_that_only_cannot_be_read_aloud(
    voice, replaced, capsys,
):
    detail = "Run `check.py` twice.\n\n- <b>Both</b> runs passed."
    async with _delivered(_envelope(voice, detail)) as answer:
        assert answer.summary == _envelope(_UNSPOKEN, detail)
        assert answer.page == detail
        assert answer.spoken == _UNSPOKEN
        assert answer.update == answer.later == " ".join(detail.split())
    (line,) = capsys.readouterr().out.splitlines()
    assert json.loads(line.removeprefix(_MARKER)) == {
        "category": "voice",
        "characters": len(_envelope(voice, detail)),
        "replaced": replaced,
        "version": 1,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("detail", ["\u2022", "No displayable result was returned."])
async def test_the_fixed_sentence_never_stands_in_for_a_detail_with_nothing_to_say(detail):
    async with _delivered(_envelope("Open `check.py` first.", detail)) as answer:
        assert answer.page == detail
        assert answer.spoken == _UNSPOKEN
        assert answer.update == answer.later == "No displayable result was returned."


@pytest.mark.asyncio
async def test_full_plain_result_preserves_4096_scalars_in_browser():
    tail = " Observed at 12:53. https://example.invalid/source"
    detail = "\U0001f30a" * (4096 - len(tail)) + tail
    projection = BrowserEventProjection()
    completion = TaskTerminalOutcome(task_id="task_full_result", status="completed", summary=detail)
    await ProactiveCompletionUpdatePolicy(projection=projection).decide(UpdatePolicyInput(
        sequence=1, completion=completion, context=ConversationContextStore().snapshot(),
    ))
    assert projection.events_after(0)[-1].data["text"] == detail


@pytest.mark.parametrize("text", ["x" * 4097, "\ud800", "\udfff"])
def test_invalid_completed_result_is_rejected_before_task_settlement(text):
    with pytest.raises(ValueError):
        TaskTerminalOutcome(task_id="task_invalid_result", status="completed", summary=text)


@pytest.mark.parametrize("text,category", [("run_abcdefgh " * 315, "bound"), ("\ud800", "unicode")])
def test_display_projection_reports_unusable_content_without_cutting_it(text, category, capsys):
    assert _browser_safe_task_result(text, completed=True) == UNUSABLE_RESULT_NOTICE
    line = capsys.readouterr().out
    assert json.loads(line.removeprefix("[task-result-display] ")) == {
        "version": 1, "category": category,
    }
    assert "run_abcdefgh" not in line
