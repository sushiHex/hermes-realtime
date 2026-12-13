"""An idle completion announcement never starts while the user is speaking (#631).

The idle mention drain treats an utterance in progress as a busy floor. The mention stays
queued, is not dropped, and is delivered exactly once after the utterance: carried by the
turn the utterance starts, or spoken on the idle floor once an utterance that starts no
turn has ended.
"""

from __future__ import annotations

import asyncio

import pytest

from tests.conversation.test_idle_cancel_note import _until
from tests.conversation.test_playback_stop_word import (
    _FRAMES,
    _Stack,
    _stack,
    _start_speaking,
    _start_task,
)
from tests.conversation.test_tasks import terminal_event

_DONE = "The synthetic work is done."


def _spoken(played: list[str]) -> int:
    return sum("synthetic work is done" in text for text in played)


def _settled(stack: _Stack) -> list[str]:
    return [
        record.disposition
        for record in stack.executor.action_records()
        if record.disposition != "requeued"
    ]


async def _settle() -> None:
    for _ in range(500):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_idle_completion_does_not_start_over_an_utterance_in_progress() -> None:
    async with _stack(((), "What is the weather like?")) as stack:
        task = await _start_task(stack)
        assert stack.executor.foreground_active is False

        # Speech onset: the user holds the floor, though no turn exists yet.
        await stack.worker.receive_audio("browser_user", 7, _FRAMES[0])
        await stack.session.updates.put(
            terminal_event(task_id=task.task_id, summary=_DONE)
        )
        await _until(lambda: bool(stack.executor._director.pending_mentions()), "mention")
        await _settle()
        assert _spoken(stack.playback.played) == 0
        assert stack.executor._director.pending_mentions()

        # The utterance ends as a turn, which carries the deferred mention, once.
        await stack.worker.receive_audio("browser_user", 7, _FRAMES[1])
        await asyncio.wait_for(stack.worker.wait_for_responses(), timeout=2)
        await _until(lambda: bool(_settled(stack)), "mention delivered")
        await _settle()
        assert _settled(stack) == ["delivered"]
        assert _spoken(stack.playback.played) == 0
        assert not stack.executor._director.pending_mentions()
        assert len(stack.inference.requests) == 1


@pytest.mark.asyncio
async def test_mention_released_by_an_abandoned_utterance_is_spoken_once_after_it() -> None:
    """An utterance that starts no turn releases the drain only once its voice has ended."""

    async with _stack((("Wait",), "Echoed words."), hold_second=True) as stack:
        stack.guard._transcript_echoes = frozenset({"Echoed words."})

        async def declined_resume() -> bool:
            return False

        stack.executor.resume_foreground = declined_resume  # type: ignore[method-assign]
        task = await _start_task(stack)
        await _start_speaking(stack)
        # The reply owns the floor, so the completion waits as a mention.
        await stack.session.updates.put(
            terminal_event(task_id=task.task_id, summary=_DONE)
        )
        await _until(lambda: bool(stack.executor._director.pending_mentions()), "mention")

        await stack.speak()
        await asyncio.wait_for(stack.worker.wait_for_responses(), timeout=2)
        await _until(lambda: _spoken(stack.playback.played) == 1, "completion spoken")
        await _settle()
        assert _spoken(stack.playback.played) == 1
        assert _settled(stack) == ["delivered"]
        assert not stack.executor._director.pending_mentions()
        assert len(stack.inference.requests) == 1
