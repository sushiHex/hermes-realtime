"""Interrupted speech never outlives the context or binding it was spoken in (#629).

An interrupted reply keeps its unheard suffix so an abandoned utterance can resume it.
Deleting the voice context or closing the binding ends that conversation: no suffix may
survive either boundary, or a later abandoned utterance would replay speech from it and
idle completion announcements would stay refused while the suffix exists.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import pytest

from hermes_realtime.client import BrowserEventProjection
from hermes_realtime.conversation import (
    ConversationContextStore,
    ConversationSessionWorker,
    ConversationTaskCommandRouter,
    ConversationTaskController,
    ConversationUpdateDirector,
    ConversationUpdateExecutor,
    ForegroundTurnCoordinator,
    ReconnectSafeConversationWorker,
    StreamingSpeechLoop,
)
from hermes_realtime.conversation.work_tools import ConversationWorkControlSurface
from hermes_realtime.host_launcher import ProactiveCompletionUpdatePolicy
from hermes_realtime.speech import (
    AudioFrame,
    DeliveredSpeechLedger,
    Transcript,
    VoiceActivity,
)
from tests.conversation.test_idle_cancel_note import _until
from tests.conversation.test_playback_stop_word import (
    _FRAMES,
    _TASK_TEXT,
    _BargeInPlayback,
    _TwoSegmentInference,
)
from tests.conversation.test_streaming import SegmentSynthesizer
from tests.conversation.test_tasks import QueuedUpdateSession, terminal_event
from tests.conversation.test_worker import ScriptedVad

_PARTICIPANT = "browser_user"
_FIRST = _TwoSegmentInference.first
_SECOND = _TwoSegmentInference.second


class _NoFinalTranscriber:
    """Every utterance ends without a final, so it is abandoned and offered a resume."""

    async def push(self, frame: AudioFrame) -> tuple[Transcript, ...]:
        del frame
        return ()

    async def finish_utterance(self) -> Transcript | None:
        return None

    async def cancel(self) -> None:
        return None


@dataclass
class _Harness:
    supervisor: ReconnectSafeConversationWorker
    executor: ConversationUpdateExecutor
    speech: StreamingSpeechLoop
    context: ConversationContextStore
    session: QueuedUpdateSession
    playback: _BargeInPlayback
    sequence: itertools.count[int]
    generation: int = 0

    async def bind(self) -> None:
        self.generation = await self.supervisor.bind(_PARTICIPANT)

    async def say(self, text: str) -> None:
        await self.supervisor.submit_final_transcript(
            participant_identity=_PARTICIPANT, session_generation=self.generation,
            typed_sequence=next(self.sequence), text=text,
        )

    async def frame(self, index: int) -> None:
        await self.supervisor.receive_audio(_PARTICIPANT, self.generation, _FRAMES[index])


@asynccontextmanager
async def _harness() -> AsyncIterator[_Harness]:
    context = ConversationContextStore()
    session = QueuedUpdateSession()
    counter = itertools.count(1)
    controller = ConversationTaskController(
        context=context, session=session, session_id="session_001",
        id_factory=lambda: f"{next(counter):04d}",
    )
    surface = ConversationWorkControlSurface(
        controller=controller, context=context, observer=lambda *_: None,
        reserve_observer_capacity=lambda: None,
    )
    playback = _BargeInPlayback(hold_second=True)
    speech = StreamingSpeechLoop(
        context=context, foreground=ForegroundTurnCoordinator(),
        inference=_TwoSegmentInference(), synthesizer=SegmentSynthesizer(),
        playback=playback, ledger=DeliveredSpeechLedger(),
    )

    async def record_command_input(text: str) -> None:
        await speech.record_user_input(Transcript(text=text, final=True))

    router = ConversationTaskCommandRouter(
        surface=surface, observer=lambda *_: None, reserve_observer_capacity=lambda: None,
        validate_user_input=context.validate_user_text, record_user_input=record_command_input,
    )
    director = ConversationUpdateDirector(
        context=context, completions=controller,
        policy=ProactiveCompletionUpdatePolicy(projection=BrowserEventProjection()),
    )
    executor = ConversationUpdateExecutor(director=director, speech=speech)

    def binding_factory(
        participant_identity: str, generation: int, actions: ConversationUpdateExecutor,
    ) -> ConversationSessionWorker:
        # No echo guard: speech onset over the reply is the committed barge-in.
        return ConversationSessionWorker(
            participant_identity=participant_identity, session_generation=generation,
            vad=ScriptedVad(VoiceActivity.SPEECH_STARTED, VoiceActivity.SPEECH_ENDED),
            stt=_NoFinalTranscriber(), actions=actions, command_router=router,
        )

    supervisor = ReconnectSafeConversationWorker(
        actions=executor, binding_factory=binding_factory
    )
    harness = _Harness(
        supervisor, executor, speech, context, session, playback, itertools.count(1)
    )
    await harness.bind()
    try:
        yield harness
    finally:
        playback.release.set()
        await supervisor.close()
        await surface.close()
        await director.close()
        await controller.close()


async def _barge_in_with_unheard_suffix(harness: _Harness) -> str:
    """Interrupt a reply whose first segment was heard; return the running task id."""

    await harness.say(_TASK_TEXT)
    await _until(lambda: bool(harness.context.snapshot().active_tasks), "task_active")
    (task,) = harness.context.snapshot().active_tasks
    harness.playback.armed = True
    await harness.say("Tell me something while that runs.")
    await asyncio.wait_for(harness.playback.started.wait(), timeout=2)
    assert harness.playback.played == [_FIRST, _SECOND]
    # Speech onset: the barge-in stops the reply and keeps its unheard suffix.
    await harness.frame(0)
    assert harness.executor.foreground_active is False
    resumable = harness.speech._resumable_speech
    assert resumable is not None
    assert [segment.text for segment in resumable.segments] == [_SECOND]
    return task.task_id


@pytest.mark.asyncio
async def test_context_delete_closes_the_resume_window() -> None:
    async with _harness() as harness:
        await _barge_in_with_unheard_suffix(harness)

        await harness.supervisor.quiesce_for_delete(
            participant_identity=_PARTICIPANT, session_generation=harness.generation
        )

        assert harness.speech._resumable_speech is None
        # The interrupting utterance now ends abandoned and is offered a resume, which
        # finds nothing of the deleted reply to play.
        await asyncio.wait_for(harness.frame(1), timeout=2)
        assert harness.playback.played == [_FIRST, _SECOND]
        assert harness.speech._resumable_speech is None


@pytest.mark.asyncio
async def test_binding_close_closes_the_resume_window() -> None:
    async with _harness() as harness:
        task_id = await _barge_in_with_unheard_suffix(harness)

        # A reconnect mid-barge-in closes the old binding before the new one opens.
        await harness.bind()

        assert harness.generation == 2
        assert harness.speech._resumable_speech is None
        # On the new binding the idle floor is free: a completion is announced, and
        # nothing of the old binding's reply is replayed.
        await harness.session.updates.put(
            terminal_event(task_id=task_id, summary="The synthetic work is done.")
        )
        await _until(
            lambda: any("synthetic work is done" in text for text in harness.playback.played),
            "completion spoken",
        )
        assert harness.playback.played[:2] == [_FIRST, _SECOND]
        assert _SECOND not in harness.playback.played[2:]
