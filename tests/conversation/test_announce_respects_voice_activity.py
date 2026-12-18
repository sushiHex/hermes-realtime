"""An idle completion announcement never starts while the user is speaking (#631).

The idle mention drain treats an utterance in progress as a busy floor. The mention stays
queued, is not dropped, and is delivered exactly once after the utterance: carried by the
turn the utterance starts, or spoken on the idle floor once an utterance that starts no
turn has ended.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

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


async def _post_done_and_await_mention(stack: _Stack, task) -> None:  # type: ignore[no-untyped-def]
    await stack.session.updates.put(terminal_event(task_id=task.task_id, summary=_DONE))
    await _until(lambda: bool(stack.executor._director.pending_mentions()), "mention")
    await _settle()


async def _mention_held_by_onset(stack: _Stack) -> None:
    """Start a task, send a speech onset, and finish it while the voice holds the floor."""
    task = await _start_task(stack)
    await stack.worker.receive_audio("browser_user", 7, _FRAMES[0])
    await _post_done_and_await_mention(stack, task)


@pytest.mark.asyncio
async def test_idle_completion_does_not_start_over_an_utterance_in_progress() -> None:
    async with _stack(((), "What is the weather like?")) as stack:
        task = await _start_task(stack)
        assert stack.executor.foreground_active is False

        # Speech onset: the user holds the floor, though no turn exists yet.
        await stack.worker.receive_audio("browser_user", 7, _FRAMES[0])
        await _post_done_and_await_mention(stack, task)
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


@pytest.mark.asyncio
async def test_onset_held_for_echo_confirmation_still_holds_the_idle_floor() -> None:
    """Right after playback the onset awaits echo confirmation; it is still the user's."""

    async with _stack(((), "What is the weather like?"), recent_playback=True) as stack:
        task = await _start_task(stack)
        await stack.worker.receive_audio("browser_user", 7, _FRAMES[0])
        assert stack.worker._echo_suppressed is True
        await _post_done_and_await_mention(stack, task)
        assert _spoken(stack.playback.played) == 0

        await stack.worker.receive_audio("browser_user", 7, _FRAMES[1])
        await asyncio.wait_for(stack.worker.wait_for_responses(), timeout=2)
        await _until(lambda: bool(_settled(stack)), "mention delivered")
        await _settle()
        assert _settled(stack) == ["delivered"]
        assert stack.executor._speech._voice_activity_holds == 0


@pytest.mark.asyncio
async def test_the_idle_floor_is_reported_free_once_the_last_hold_ends() -> None:
    """One release for every idle-only caller: when the last voice hold ends (#672)."""

    async with _stack(((), "What is the weather like?")) as stack:
        speech = stack.executor._speech
        freed: list[int] = []
        speech.on_idle_floor_free(lambda: freed.append(speech._voice_activity_holds))
        speech._set_user_voice_activity(True)
        speech._set_user_voice_activity(True)  # A second binding's utterance.
        speech._set_user_voice_activity(False)
        assert freed == []
        speech._set_user_voice_activity(False)
        assert freed == [0]


@pytest.mark.asyncio
async def test_an_idle_floor_listener_past_capacity_is_refused_with_evidence(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from hermes_realtime.conversation.streaming import _MAX_IDLE_FLOOR_LISTENERS

    async with _stack(((), "What is the weather like?")) as stack:
        speech = stack.executor._speech
        while len(speech._idle_floor_listeners) < _MAX_IDLE_FLOOR_LISTENERS:
            speech.on_idle_floor_free(lambda: None)
        capsys.readouterr()
        with pytest.raises(RuntimeError, match="idle floor listener capacity exhausted"):
            speech.on_idle_floor_free(lambda: None)
        refusals = [
            line
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("[idle-floor-listener-refusal] ")
        ]
        assert refusals == [
            '[idle-floor-listener-refusal] {"category":"capacity","listeners":'
            + str(_MAX_IDLE_FLOOR_LISTENERS)
            + "}"
        ]
        assert len(speech._idle_floor_listeners) == _MAX_IDLE_FLOOR_LISTENERS


@pytest.mark.asyncio
async def test_mention_deferred_to_a_turn_that_is_cancelled_is_still_spoken_once() -> None:
    """A deferral handed to the admitted turn survives that turn ending in any outcome."""

    async with _stack(((), "What is the weather like?")) as stack:
        await _mention_held_by_onset(stack)

        # The admitted turn is cancelled before it generates anything, so it neither
        # carries the mention nor leaves a resumable reply behind.
        generating = asyncio.Event()

        async def held_stream(snapshot: object, *, turn_id: str) -> AsyncIterator[str]:
            del snapshot, turn_id
            generating.set()
            await asyncio.Event().wait()
            yield ""

        stack.inference._stream = held_stream  # type: ignore[method-assign]
        await stack.worker.receive_audio("browser_user", 7, _FRAMES[1])
        await asyncio.wait_for(generating.wait(), timeout=2)
        await stack.executor.cancel_foreground()
        await asyncio.wait_for(stack.worker.wait_for_responses(), timeout=2)
        await _until(lambda: _spoken(stack.playback.played) == 1, "completion spoken")
        await _settle()
        assert _spoken(stack.playback.played) == 1
        assert _settled(stack) == ["delivered"]
        assert not stack.executor._director.pending_mentions()


@pytest.mark.asyncio
async def test_rebinding_mid_utterance_releases_the_hold_and_delivers_once() -> None:
    async with _stack(((), "What is the weather like?")) as stack:
        await _mention_held_by_onset(stack)
        assert _spoken(stack.playback.played) == 0

        # The binding goes away; the shared executor stays for the next one.
        await stack.worker.close_binding()
        await _settle()
        assert stack.executor._closed is False
        assert stack.executor._speech._voice_activity_holds == 0
        # Not dropped: still pending; the next binding's idle trigger speaks it once.
        assert stack.executor._director.pending_mentions()
        assert "delivered" not in _settled(stack)
        await stack.executor.input_resolved_without_turn(speak_pending=True)
        await _until(lambda: "delivered" in _settled(stack), "mention delivered")
        await _settle()
        assert _settled(stack) == ["delivered"]
        assert not stack.executor._director.pending_mentions()


@pytest.mark.asyncio
async def test_closing_a_binding_mid_utterance_releases_its_hold() -> None:
    async with _stack(((), "What is the weather like?")) as stack:
        await _mention_held_by_onset(stack)
        assert _spoken(stack.playback.played) == 0

        await stack.worker.close()
        await _settle()
        # This worker owns its executor, so closing it closes the executor too: the
        # hold is released and nothing is spoken into the closed binding.
        assert stack.executor._closed is True
        assert stack.executor._speech._voice_activity_holds == 0
        assert _spoken(stack.playback.played) == 0
        assert "delivered" not in _settled(stack)


def _held_lines(output: str) -> list[dict[str, object]]:
    prefix = "[idle-floor-held] "
    return [
        json.loads(line[len(prefix):])
        for line in output.splitlines()
        if line.startswith(prefix)
    ]


@pytest.mark.asyncio
async def test_reserved_response_defers_a_mention_with_one_bounded_marker(
    capsys: pytest.CaptureFixture[str],
) -> None:
    async with _stack() as stack:
        task = await _start_task(stack)
        reservation = stack.executor.reserve_response()
        try:
            capsys.readouterr()
            await _post_done_and_await_mention(stack, task)
            assert _held_lines(capsys.readouterr().out) == [
                {"version": 1, "kind": "mention", "category": "response_reserved", "pending": 1}
            ]
            assert _spoken(stack.playback.played) == 0
        finally:
            stack.executor.release_response(reservation)
        await _until(lambda: bool(_settled(stack)), "mention delivered")
        assert _settled(stack) == ["delivered"]


@pytest.mark.asyncio
async def test_a_drain_held_by_the_voice_records_bounded_evidence(
    capsys: pytest.CaptureFixture[str],
) -> None:
    async with _stack(((), "What is the weather like?")) as stack:
        task = await _start_task(stack)
        await stack.worker.receive_audio("browser_user", 7, _FRAMES[0])
        capsys.readouterr()
        await _post_done_and_await_mention(stack, task)
        lines = _held_lines(capsys.readouterr().out)
        assert lines
        assert lines[0] == {
            "version": 1,
            "kind": "mention",
            "category": "user_voice_active",
            "pending": 1,
        }


@pytest.mark.asyncio
async def test_a_voice_that_ends_while_a_refused_announcement_settles_releases_it() -> None:
    """Refused for an onset, the drain restarts itself once the voice has already ended."""

    async with _stack() as stack:
        task = await _start_task(stack)
        speech = stack.executor._speech
        settle = speech._settle_owned_cleanups
        calls: list[int] = []

        async def settle_with_short_utterance() -> None:
            calls.append(1)
            if len(calls) == 1:
                # Onset during startup: the revalidation will refuse this announcement.
                stack.executor.voice_activity_changed(True)
            elif len(calls) == 2:
                # A no-turn utterance ends while the refused announcement settles, so its
                # release finds the drain still running and cannot restart it.
                stack.executor.voice_activity_changed(False)
            await settle()

        speech._settle_owned_cleanups = settle_with_short_utterance  # type: ignore[method-assign]
        await stack.session.updates.put(
            terminal_event(task_id=task.task_id, summary=_DONE)
        )
        await _until(lambda: len(calls) >= 2, "refused announcement settling")
        await _until(lambda: _spoken(stack.playback.played) == 1, "completion spoken")
        await _settle()
        assert _spoken(stack.playback.played) == 1
        assert _settled(stack) == ["delivered"]
        assert speech._voice_activity_holds == 0


@pytest.mark.asyncio
async def test_an_onset_during_idle_startup_cleanup_stops_the_announcement() -> None:
    """The hold is revalidated after the startup awaits, not only before them."""

    async with _stack() as stack:
        task = await _start_task(stack)
        speech = stack.executor._speech
        settle = speech._settle_owned_cleanups
        onsets: list[bool] = []

        async def settle_with_onset() -> None:
            # The user starts speaking while an idle announcement awaits startup cleanup.
            if not onsets and speech._priority_admissions == 0:
                onsets.append(True)
                stack.executor.voice_activity_changed(True)
            await settle()

        speech._settle_owned_cleanups = settle_with_onset  # type: ignore[method-assign]
        await stack.session.updates.put(
            terminal_event(task_id=task.task_id, summary=_DONE)
        )
        await _until(lambda: bool(onsets), "onset during startup")
        await _settle()
        assert _spoken(stack.playback.played) == 0
        assert stack.executor._director.pending_mentions()

        speech._settle_owned_cleanups = settle  # type: ignore[method-assign]
        stack.executor.voice_activity_changed(False)
        await _until(lambda: _spoken(stack.playback.played) == 1, "completion spoken")
        await _settle()
        assert _spoken(stack.playback.played) == 1
        assert _settled(stack) == ["delivered"]

@pytest.mark.asyncio
async def test_idle_announcement_waits_for_voice_and_reserved_response() -> None:
    async with _stack(((), "What is the weather like?")) as stack:
        executor = stack.executor
        speech = executor._speech
        released: list[bool] = []
        speech.on_idle_floor_free(lambda: released.append(True))
        executor.voice_activity_changed(True)
        reservation = executor.reserve_response()
        second_reservation = executor.reserve_response()
        try:
            executor.voice_activity_changed(False)
            assert not await speech.announce("restart_announcement", "Restarted.")
            assert released == []
        finally:
            executor.release_response(reservation)
        assert released == []
        executor.release_response(second_reservation)
        assert released == [True]
        assert await speech.announce("restart_announcement", "Restarted.")

@pytest.mark.asyncio
async def test_response_reserved_during_announcement_startup_refuses_opening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _stack(((), "What is the weather like?")) as stack:
        executor = stack.executor
        speech = executor._speech
        foreground = speech._foreground
        start = foreground.start
        reservations = []

        async def reserve_during_start(turn_id, runner):
            reservations.append(executor.reserve_response())
            return await start(turn_id, runner)

        monkeypatch.setattr(foreground, "start", reserve_during_start)
        try:
            assert not await speech.announce("restart_announcement", "Restarted.")
            assert stack.playback.played == []
        finally:
            executor.release_response(reservations[0])

@pytest.mark.asyncio
async def test_cancelled_worker_response_before_first_step_releases_floor() -> None:
    from hermes_realtime.speech import Transcript

    async with _stack(((), "What is the weather like?")) as stack:
        stack.worker._start_response(Transcript(text="What is the weather like?", final=True))
        operation, = stack.worker._response_operations
        operation.cancel()
        await _settle()
        assert not stack.executor._speech.idle_floor_held
        assert stack.executor.reserved_operation_count == 0
