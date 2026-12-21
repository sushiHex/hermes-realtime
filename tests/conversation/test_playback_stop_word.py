"""A bare "stop" during playback silences speech and starts no model turn (#576).

Moonshine can finish a short word without ever raising a partial, so the streaming-evidence
rule refused a spoken "Stop" during playback. Only that exact single word is relieved of the
partial-evidence requirement, and only after echo promotion with an explicit verifier that
confirmed speech, when no transcript in the capture matched outbound text, and when no
recently played assistant text contains the word. Every other short final without evidence
stays refused (R2-14).

However it was admitted, an exact stop word is speech-only (owner decision) when there is a
reply to silence: a foreground was speaking at the capture's onset or is speaking when the
word is consumed. In the playback tail with nothing speaking it behaves exactly as on main.
Speech-only, it stops the current speech exactly as any barge-in does, is shown as the user's
final, and is then consumed. It silences whatever foreground is playing when it is consumed,
retires a pending proposal as any non-confirmation input does, and is never evaluated as a
confirmation. It starts no model turn, so it can never become a cancel selection; background
tasks are untouched. Outside playback it is an ordinary turn.
"""

from __future__ import annotations

import asyncio
import itertools
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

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
    StreamingSpeechLoop,
)
from hermes_realtime.conversation import worker as worker_module
from hermes_realtime.conversation.context import ConversationContextSnapshot
from hermes_realtime.conversation.task_proposals import (
    ConversationTaskProposals,
    HostTaskProposalRequest,
)
from hermes_realtime.conversation.work_tools import (
    ConversationWorkControlSurface,
    WorkCommandAdmission,
)
from hermes_realtime.host_launcher import ProactiveCompletionUpdatePolicy
from hermes_realtime.providers.moonshine import MoonshineStreamingTranscriber
from hermes_realtime.speech import (
    AudioFrame,
    DeliveredSpeechLedger,
    SpeechPresence,
    Transcript,
    VoiceActivity,
)
from tests.conversation.test_actions import RecordingInference
from tests.conversation.test_deferred_cancel_note import _GatedPlayback
from tests.conversation.test_idle_cancel_note import _until
from tests.conversation.test_proposal_capture import CommandSurface
from tests.conversation.test_streaming import SegmentSynthesizer
from tests.conversation.test_tasks import QueuedUpdateSession, terminal_event
from tests.conversation.test_worker import (
    ScriptedEchoGuard,
    ScriptedSpeechPresenceVerifier,
    ScriptedVad,
    action_executor_probe,
)
from tests.providers.test_moonshine import ScriptedMoonshineBackend

_FRAMES = tuple(
    AudioFrame(pcm=bytes([i, 0]) * 480, sample_rate_hz=48_000, channels=1) for i in (3, 4)
)
_REFUSAL_PREFIX = "[playback-final-refused] "


async def _capture(
    final: str,
    *partials: str,
    verify: bool = True,
    presence: SpeechPresence = SpeechPresence.CONFIRMED_SPEECH,
    endpoint_echo: bool = False,
    echoes: tuple[str, ...] = (),
    outbound_words: tuple[str, ...] = (),
    foreground: bool = True,
    recent_playback: bool = True,
    guard: bool = True,
    late_foreground: bool = False,
    reply_ends_naturally: bool = False,
) -> tuple[list[str], bool, list[str]]:
    actions, cancelled, responses = action_executor_probe()
    if reply_ends_naturally:
        actions._speech._interruption_settled_naturally = lambda _: True  # type: ignore[attr-defined]
    actions._speech.foreground_active = foreground  # type: ignore[attr-defined]
    actions._speech.active_turn_id = "foreground_1" if foreground else None  # type: ignore[attr-defined]
    observed: list[str] = []
    worker = ConversationSessionWorker(
        participant_identity="participant",
        session_generation=1,
        vad=ScriptedVad(VoiceActivity.SPEECH_STARTED, VoiceActivity.SPEECH_ENDED),
        stt=MoonshineStreamingTranscriber(
            backend=ScriptedMoonshineBackend(*partials, final=final), max_add_bytes=960
        ),
        actions=actions,
        echo_guard=ScriptedEchoGuard(
            False,
            endpoint_echo,
            recent_playback=recent_playback,
            transcript_echoes=echoes,
            outbound_words=outbound_words,
        ) if guard else None,
        speech_presence_verifier=(
            ScriptedSpeechPresenceVerifier(presence) if verify else None
        ),
        observer=lambda kind, _data: observed.append(kind),
    )
    try:
        worker.start()
        await worker.receive_audio("participant", 1, _FRAMES[0])
        if late_foreground:
            # Speech (a proactive update, say) starts after this capture's onset.
            actions._speech.foreground_active = True  # type: ignore[attr-defined]
            actions._speech.active_turn_id = "foreground_late"  # type: ignore[attr-defined]
        if reply_ends_naturally:
            # The reply that was speaking at onset finishes on its own before the endpoint.
            actions._speech.foreground_active = False  # type: ignore[attr-defined]
            actions._speech.active_turn_id = None  # type: ignore[attr-defined]
        await worker.receive_audio("participant", 1, _FRAMES[1])
        await worker.wait_for_responses()
        interrupted = cancelled.is_set()  # before close, which ends the foreground
        return [transcript.text for _turn, transcript in responses], interrupted, observed
    finally:
        await worker.close()


def _refusals(output: str) -> list[dict[str, object]]:
    return [
        json.loads(line[len(_REFUSAL_PREFIX) :])
        for line in output.splitlines()
        if line.startswith(_REFUSAL_PREFIX)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("final", ["Stop.", "stop", "STOP!", " Stop ", "Stop?", "stop!!"])
async def test_final_only_stop_word_interrupts_playback_and_starts_no_turn(
    final: str, capsys: pytest.CaptureFixture[str]
) -> None:
    texts, interrupted, observed = await _capture(final)

    assert texts == []
    assert interrupted is True
    assert observed.count("interrupt_requested") == 1
    assert "playback_silenced" in observed
    assert observed.count("transcript_final") == 1
    # Admitted, so it is not reported as missing evidence.
    assert _refusals(capsys.readouterr().out) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("partial", ["St", "No"])
async def test_a_subthreshold_partial_neither_helps_nor_blocks_the_stop_word(partial: str) -> None:
    texts, interrupted, observed = await _capture("Stop.", partial)

    assert texts == []
    assert interrupted is True
    assert observed.count("transcript_final") == 1


@pytest.mark.asyncio
async def test_stop_word_with_streaming_evidence_is_speech_only_too() -> None:
    # The partial path: "Stop" is evidence enough on its own and confirms the barge-in.
    texts, interrupted, observed = await _capture("Stop.", "Stop")

    assert texts == []
    assert interrupted is True
    assert observed.count("interrupt_requested") == 1
    assert observed.count("transcript_final") == 1


@pytest.mark.asyncio
async def test_stop_word_with_a_partial_in_the_playback_tail_is_an_ordinary_turn() -> None:
    # Nothing is speaking at onset or at the endpoint: there is no reply to silence, so a
    # consumed "stop" would silently drop the user's input. It is a turn, as on main.
    texts, interrupted, observed = await _capture("Stop.", "Stop", foreground=False)

    assert texts == ["Stop."]
    assert interrupted is False
    assert "interrupt_requested" not in observed
    assert observed.count("transcript_final") == 1


@pytest.mark.asyncio
async def test_stop_word_without_a_partial_in_the_playback_tail_is_refused_as_on_main(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The partial-less admission exists only to silence a reply; with none it never
    # creates a turn that main would not have created.
    await _assert_refused(capsys, foreground=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("partials", [(), ("Stop",)], ids=["no-partial", "streaming-partial"])
async def test_stop_word_is_consumed_when_the_interrupted_reply_ended_before_the_endpoint(
    partials: tuple[str, ...],
) -> None:
    texts, interrupted, observed = await _capture("Stop.", *partials, reply_ends_naturally=True)

    assert texts == []
    assert interrupted is False  # nothing left to cancel
    assert observed.count("transcript_final") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("final", ["Stop.", "stop"])
async def test_stop_word_outside_playback_is_an_ordinary_turn(final: str) -> None:
    texts, interrupted, observed = await _capture(final, foreground=False, recent_playback=False)

    assert texts == [final]
    assert interrupted is False
    assert observed.count("transcript_final") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("partials", [(), ("Stop",)], ids=["no-partial", "streaming-partial"])
async def test_stop_word_silences_a_foreground_that_started_after_onset(
    partials: tuple[str, ...],
) -> None:
    # The capture began in the playback tail with nothing speaking; speech started before
    # its endpoint. "Stop" silences whatever is playing when it is consumed.
    texts, interrupted, observed = await _capture(
        "Stop.", *partials, foreground=False, late_foreground=True
    )

    assert texts == []
    assert interrupted is True
    assert observed.count("interrupt_requested") == 1
    assert "playback_silenced" in observed
    assert observed.count("transcript_final") == 1


@pytest.mark.asyncio
async def test_stop_word_without_an_echo_guard_is_speech_only_too() -> None:
    # No guard: the barge-in cancels at onset and no streaming evidence is required.
    texts, interrupted, observed = await _capture("Stop.", guard=False)

    assert texts == []
    assert interrupted is True
    assert observed.count("transcript_final") == 1


@pytest.mark.asyncio
async def test_a_longer_final_starting_with_stop_is_unchanged_during_playback() -> None:
    texts, interrupted, observed = await _capture("Stop that task.", "Stop that")

    assert texts == ["Stop that task."]
    assert interrupted is True
    assert observed.count("transcript_final") == 1


async def _assert_refused(
    capsys: pytest.CaptureFixture[str], *, reaches_stt: bool = True, **kwargs: object
) -> None:
    final = kwargs.pop("final", "Stop.")
    partials = kwargs.pop("partials", ())
    assert type(final) is str and type(partials) is tuple
    texts, interrupted, observed = await _capture(final, *partials, **kwargs)  # type: ignore[arg-type]

    assert texts == []
    assert interrupted is False
    assert "interrupt_requested" not in observed
    assert "transcript_final" not in observed
    refusals = _refusals(capsys.readouterr().out)
    if reaches_stt:
        assert [row["category"] for row in refusals] == ["streaming_evidence_missing"]
    else:
        assert refusals == []


@pytest.mark.asyncio
async def test_echo_dominated_endpoint_still_refuses_the_stop_word(
    capsys: pytest.CaptureFixture[str],
) -> None:
    await _assert_refused(capsys, endpoint_echo=True, reaches_stt=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "presence", [SpeechPresence.UNCERTAIN, SpeechPresence.CONFIRMED_NON_SPEECH]
)
async def test_unconfirmed_speech_still_refuses_the_stop_word(
    presence: SpeechPresence, capsys: pytest.CaptureFixture[str]
) -> None:
    await _assert_refused(capsys, presence=presence, reaches_stt=False)


@pytest.mark.asyncio
async def test_no_explicit_verifier_still_refuses_the_stop_word(
    capsys: pytest.CaptureFixture[str],
) -> None:
    await _assert_refused(capsys, verify=False)


@pytest.mark.asyncio
async def test_a_text_echo_in_the_same_capture_refuses_the_stop_word(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The capture's own partial matched outbound text (long enough for the real guard's
    # text match): its final is not trusted as the user's.
    echo = "yes i can switch models"
    await _assert_refused(capsys, partials=(echo,), echoes=(echo,))


@pytest.mark.asyncio
@pytest.mark.parametrize("outbound", ["stop", "stopped", "stops", "stopping"])
async def test_recently_played_stop_word_refuses_the_final_only_stop_word(
    outbound: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # Self-interruption: the assistant's own "stop" (or "stopped", which a short-word STT
    # can clip to "stop") could leak back as a partial-less final.
    await _assert_refused(capsys, outbound_words=(outbound,))


@pytest.mark.asyncio
async def test_recently_played_stop_word_does_not_affect_the_partial_path() -> None:
    texts, interrupted, observed = await _capture("Stop.", "Stop", outbound_words=("stop",))

    assert texts == []
    assert interrupted is True
    assert observed.count("transcript_final") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "final",
    [
        # Other short words: the closed set is the single word "stop".
        "No.", "Go.", "Wait.", "Halt.", "Chapter 3.", "Stops.", "Stopp.", "Sto.",
        # More than one token, even when one of them is "stop".
        "Don't stop.", "Stop now.", "Stop stop.", "Stop, please.", "S top.", "Stop-stop.",
        # Punctuation outside the fixed ASCII set is not stripped.
        "¡Stop!", "“Stop.”",
    ],
)
async def test_any_other_final_without_evidence_is_still_refused(
    final: str, capsys: pytest.CaptureFixture[str]
) -> None:
    await _assert_refused(capsys, final=final)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Stop.", True), (" stop ", True), ("\tSTOP!\n", True), ("'Stop.'", True),
        ("stop...", True), ("Stop stop", False), ("st op", False), ("ſtop", False),
        ("Ｓtop", False), ("", False), ("Stops", False),
    ],
)
def test_stop_word_normalisation_is_one_ascii_token(text: str, expected: bool) -> None:
    assert worker_module._is_playback_stop_word(text) is expected


@pytest.mark.asyncio
async def test_refusal_and_admission_evidence_stays_content_free(
    capsys: pytest.CaptureFixture[str],
) -> None:
    await _capture("Stop.")
    await _capture("Stop PRIVATE-BAIT.")
    output = capsys.readouterr().out
    assert _refusals(output) == [{
        "version": 1, "category": "streaming_evidence_missing",
        "short_partial_chars": 0, "final_chars": 18, "speech_verifier": True,
    }]
    assert "PRIVATE-BAIT" not in output


class _CancellableEndpointTranscriber:
    """First capture: one text-echo partial, then an endpoint that never finishes."""

    def __init__(self, echo: str) -> None:
        self._pushes: list[tuple[Transcript, ...]] = [
            (Transcript(text=echo, final=False),), (), (), (),
        ]
        self._finals = iter((None, Transcript(text="Stop.", final=True)))
        self.first_endpoint = asyncio.Event()

    async def push(self, frame: AudioFrame) -> tuple[Transcript, ...]:
        del frame
        return self._pushes.pop(0)

    async def finish_utterance(self) -> Transcript | None:
        final = next(self._finals)
        if final is None:
            self.first_endpoint.set()
            await asyncio.Event().wait()
        return final

    async def cancel(self) -> None:
        return None


@pytest.mark.asyncio
async def test_a_text_echo_from_an_unfinished_capture_does_not_refuse_the_next_stop_word() -> None:
    # The text-echo latch is reset at speech onset, not only at the endpoint: a caller that
    # cancels the endpoint leaves the worker usable, and the next capture starts clean.
    echo = "yes i can switch models"
    actions, cancelled, responses = action_executor_probe()
    observed: list[str] = []
    stt = _CancellableEndpointTranscriber(echo)
    worker = ConversationSessionWorker(
        participant_identity="participant",
        session_generation=1,
        vad=ScriptedVad(
            VoiceActivity.SPEECH_STARTED, VoiceActivity.SPEECH_ENDED,
            VoiceActivity.SPEECH_STARTED, VoiceActivity.SPEECH_ENDED,
        ),
        stt=stt,
        actions=actions,
        echo_guard=ScriptedEchoGuard(False, False, False, False, transcript_echoes=(echo,)),
        speech_presence_verifier=ScriptedSpeechPresenceVerifier(
            SpeechPresence.CONFIRMED_SPEECH, SpeechPresence.CONFIRMED_SPEECH
        ),
        observer=lambda kind, _data: observed.append(kind),
    )
    try:
        worker.start()
        await worker.receive_audio("participant", 1, _FRAMES[0])
        endpoint = asyncio.create_task(worker.receive_audio("participant", 1, _FRAMES[1]))
        await asyncio.wait_for(stt.first_endpoint.wait(), timeout=2)
        endpoint.cancel()
        with pytest.raises(asyncio.CancelledError):
            await endpoint
        assert "transcript_echo_suppressed" in observed
        assert cancelled.is_set() is False

        for frame in _FRAMES:
            await worker.receive_audio("participant", 1, frame)
        await worker.wait_for_responses()

        assert cancelled.is_set() is True
        assert observed.count("transcript_final") == 1
        assert responses == []
    finally:
        await worker.close()


# --- Production wiring: a running background task survives a spoken "Stop." -------------

_TASK_TEXT = "task: Keep working on the synthetic background task."


class _TwoSegmentInference(RecordingInference):
    first = "The first complete answer has enough words to stay separately spoken."
    second = "The second complete answer has enough words to stay separately spoken."

    async def _stream(
        self, snapshot: ConversationContextSnapshot, *, turn_id: str
    ) -> AsyncIterator[str]:
        del turn_id
        self.requests.append(snapshot)  # type: ignore[arg-type]
        yield self.first
        yield self.second


class _BargeInPlayback(_GatedPlayback):
    """Held playback that records what it played and accepts finish-the-word.

    Armed, it holds the next chunk; with ``hold_second`` it plays the first segment
    through (delivered) and holds the second, leaving a resumable unheard suffix.
    """

    def __init__(self, *, hold_second: bool = False) -> None:
        super().__init__()
        self.hold_second = hold_second
        self.played: list[str] = []
        self.barge_in_turn_ids: list[str] = []

    def finish_word_on_cancel(self, turn_id: str) -> None:
        self.barge_in_turn_ids.append(turn_id)

    async def play(self, chunk: Any, *, is_valid: Any) -> None:
        if not is_valid():
            raise asyncio.CancelledError
        self.played.append(chunk.text)
        if not self.armed or (self.hold_second and chunk.text != _TwoSegmentInference.second):
            return
        self.armed = False
        self.started.set()
        await self.release.wait()
        if not is_valid():
            raise asyncio.CancelledError


@dataclass
class _Stack:
    worker: ConversationSessionWorker
    executor: ConversationUpdateExecutor
    context: ConversationContextStore
    session: QueuedUpdateSession
    inference: RecordingInference
    playback: _BargeInPlayback
    states: list[dict[str, object]]
    guard: ScriptedEchoGuard
    sequence: itertools.count[int]

    async def say(self, text: str) -> None:
        await self.worker.submit_final_transcript(
            participant_identity="browser_user", session_generation=7,
            typed_sequence=next(self.sequence), text=text,
        )

    async def speak(self) -> None:
        for frame in _FRAMES:
            await self.worker.receive_audio("browser_user", 7, frame)


class _ScriptedTranscriber:
    """Per-capture scripted STT: a capture's partials arrive on its first push."""

    def __init__(self, *captures: tuple[tuple[str, ...], str]) -> None:
        self._captures = list(captures)
        self._partials_sent = False

    async def push(self, frame: AudioFrame) -> tuple[Transcript, ...]:
        del frame
        if self._partials_sent:
            return ()
        self._partials_sent = True
        return tuple(Transcript(text=text, final=False) for text in self._captures[0][0])

    async def finish_utterance(self) -> Transcript:
        _partials, final = self._captures.pop(0)
        self._partials_sent = False
        return Transcript(text=final, final=True)

    async def cancel(self) -> None:
        return None


@asynccontextmanager
async def _stack(
    *captures: tuple[tuple[str, ...], str],
    recent_playback: bool = False,
    hold_second: bool = False,
) -> AsyncIterator[_Stack]:
    context = ConversationContextStore()
    session = QueuedUpdateSession()
    counter = itertools.count(1)
    controller = ConversationTaskController(
        context=context, session=session, session_id="session_001",
        id_factory=lambda: f"{next(counter):04d}",
    )
    states: list[dict[str, object]] = []

    def observe(kind: str, data: dict[str, object]) -> None:
        if kind == "task_state":
            states.append(dict(data))

    surface = ConversationWorkControlSurface(
        controller=controller, context=context, observer=observe,
        reserve_observer_capacity=lambda: None,
    )
    inference = _TwoSegmentInference() if hold_second else RecordingInference()
    playback = _BargeInPlayback(hold_second=hold_second)
    speech = StreamingSpeechLoop(
        context=context, foreground=ForegroundTurnCoordinator(), inference=inference,
        synthesizer=SegmentSynthesizer(), playback=playback, ledger=DeliveredSpeechLedger(),
    )

    async def record_command_input(text: str) -> None:
        await speech.record_user_input(Transcript(text=text, final=True))

    router = ConversationTaskCommandRouter(
        surface=surface, observer=observe, reserve_observer_capacity=lambda: None,
        validate_user_input=context.validate_user_text, record_user_input=record_command_input,
    )
    director = ConversationUpdateDirector(
        context=context, completions=controller,
        policy=ProactiveCompletionUpdatePolicy(
            projection=BrowserEventProjection(),
        ),
    )
    executor = ConversationUpdateExecutor(director=director, speech=speech)
    guard = ScriptedEchoGuard(*([False] * 8), recent_playback=recent_playback)
    worker = ConversationSessionWorker(
        participant_identity="browser_user", session_generation=7,
        vad=ScriptedVad(*(
            (VoiceActivity.SPEECH_STARTED, VoiceActivity.SPEECH_ENDED) * len(captures)
        )),
        stt=_ScriptedTranscriber(*captures),
        actions=executor, command_router=router, echo_guard=guard,
        speech_presence_verifier=ScriptedSpeechPresenceVerifier(
            *([SpeechPresence.CONFIRMED_SPEECH] * len(captures))
        ),
    )
    worker.start()
    try:
        yield _Stack(
            worker, executor, context, session, inference, playback, states, guard,
            itertools.count(1),
        )
    finally:
        playback.release.set()
        await worker.close()
        await surface.close()
        await director.close()
        await controller.close()


def _user_rows(context: ConversationContextStore) -> list[str]:
    # The durable view is what the voice tail and archive mirror.
    return [
        message.text for message in context.durable_view().messages if message.role == "user"
    ]


async def _start_task(stack: _Stack) -> object:
    await stack.say(_TASK_TEXT)
    await _until(lambda: bool(stack.context.snapshot().active_tasks), "task_active")
    (task,) = stack.context.snapshot().active_tasks
    return task


async def _start_speaking(stack: _Stack) -> None:
    stack.playback.armed = True
    await stack.say("Tell me something while that runs.")
    await asyncio.wait_for(stack.playback.started.wait(), timeout=2)
    assert stack.executor.foreground_active
    assert len(stack.inference.requests) == 1


async def _assert_stopped_without_a_turn(
    stack: _Stack, task: object, *, finishes_word: bool = False
) -> None:
    # Bounded: speech that was not silenced would hold its gated playback forever.
    await asyncio.wait_for(stack.worker.wait_for_responses(), timeout=2)
    assert stack.executor.foreground_active is False
    assert len(stack.playback.barge_in_turn_ids) == int(finishes_word)
    # No model turn, so no cancel selection; the task was never touched.
    assert len(stack.inference.requests) == 1
    assert stack.context.snapshot().active_tasks == (task,)
    assert stack.session.cancel_calls == 0
    assert not any(state.get("status") == "cancelling" for state in stack.states)
    assert "Stop." not in _user_rows(stack.context)


async def _assert_next_spoken_utterance_is_a_turn(stack: _Stack, task: object) -> None:
    stack.guard._recent_playback = False  # the output tail has expired
    await stack.speak()
    await stack.worker.wait_for_responses()
    assert len(stack.inference.requests) == 2
    assert _user_rows(stack.context)[-1] == "What were you saying?"
    # Nothing of the consumed capture carries over: "Stop." outside playback is a turn.
    await stack.speak()
    await stack.worker.wait_for_responses()
    assert len(stack.inference.requests) == 3
    assert _user_rows(stack.context)[-1] == "Stop."
    assert stack.context.snapshot().active_tasks == (task,)


_NEXT = (((), "What were you saying?"), ((), "Stop."))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("partials", "finishes_word"),
    [((), False), (("Stop",), False), (("Stop.",), False), (("Stop the",), True)],
    ids=["no-partial", "streaming-partial", "punctuated", "longer-phrase"],
)
async def test_spoken_stop_during_playback_leaves_a_running_task_running(
    partials: tuple[str, ...], finishes_word: bool,
) -> None:
    async with _stack((partials, "Stop."), *_NEXT) as stack:
        task = await _start_task(stack)
        await _start_speaking(stack)

        await stack.speak()
        await _assert_stopped_without_a_turn(stack, task, finishes_word=finishes_word)
        await _assert_next_spoken_utterance_is_a_turn(stack, task)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "partials", [(), ("Stop",)], ids=["no-partial", "streaming-partial"]
)
async def test_spoken_stop_silences_speech_that_started_after_a_tail_onset(
    partials: tuple[str, ...],
) -> None:
    async with _stack((partials, "Stop."), *_NEXT, recent_playback=True) as stack:
        task = await _start_task(stack)
        # Onset in the playback tail with nothing speaking ...
        await stack.worker.receive_audio("browser_user", 7, _FRAMES[0])
        # ... then speech starts before the endpoint.
        await _start_speaking(stack)
        await stack.worker.receive_audio("browser_user", 7, _FRAMES[1])

        await _assert_stopped_without_a_turn(stack, task)
        await _assert_next_spoken_utterance_is_a_turn(stack, task)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "partials", [(), ("Stop",)], ids=["no-partial", "streaming-partial"]
)
async def test_consumed_stop_word_does_not_resume_the_interrupted_reply(
    partials: tuple[str, ...],
) -> None:
    first, second = _TwoSegmentInference.first, _TwoSegmentInference.second
    async with _stack((partials, "Stop."), *_NEXT, hold_second=True) as stack:
        task = await _start_task(stack)
        await _start_speaking(stack)
        # The first segment was heard; the second is playing when "Stop." arrives.
        assert stack.playback.played == [first, second]

        await stack.speak()
        await _assert_stopped_without_a_turn(stack, task)

        # Nothing replayed the unheard suffix, and the stop word closed its resume window.
        assert stack.playback.played == [first, second]
        assert stack.executor._speech._resumable_speech is None
        (heard,) = [
            row for row in stack.context.durable_view().messages if row.role == "assistant"
        ]
        assert (heard.text, heard.interrupted) == (first, True)

        await _assert_next_spoken_utterance_is_a_turn(stack, task)
        # Only fresh replies followed; the cut-off suffix was never replayed on its own.
        assert stack.playback.played == [first, second, first, second, first, second]


@pytest.mark.asyncio
async def test_completion_after_a_consumed_stop_word_is_spoken_on_the_idle_floor() -> None:
    """The stop word closes the resume window, so it cannot hold later completions back."""

    async with _stack(((), "Stop."), hold_second=True) as stack:
        task = await _start_task(stack)
        await _start_speaking(stack)
        await stack.speak()
        await _assert_stopped_without_a_turn(stack, task)

        await stack.session.updates.put(
            terminal_event(task_id=task.task_id, summary="The synthetic work is done.")
        )
        await _until(
            lambda: any("synthetic work is done" in text for text in stack.playback.played),
            "completion spoken",
        )
        # No model turn ran for it: the idle floor spoke the completion itself.
        assert len(stack.inference.requests) == 1


@pytest.mark.asyncio
async def test_completion_after_an_abandoned_utterance_with_a_declined_resume_is_spoken() -> None:
    """The resume window closes with the utterance that opened it, resumed or not."""

    # A heard partial commits the barge-in; the final is an echo, so the utterance is
    # abandoned and the interrupted reply is offered for resume.
    async with _stack((("Wait",), "Echoed words."), hold_second=True) as stack:
        stack.guard._transcript_echoes = frozenset({"Echoed words."})
        resumes: list[bool] = []

        async def declined_resume() -> bool:
            # Evidence can refuse a replay; the suffix then stays unheard.
            resumes.append(False)
            return False

        stack.executor.resume_foreground = declined_resume  # type: ignore[method-assign]
        task = await _start_task(stack)
        await _start_speaking(stack)
        await stack.speak()
        await asyncio.wait_for(stack.worker.wait_for_responses(), timeout=2)
        assert resumes == [False]
        assert stack.executor.foreground_active is False

        await stack.session.updates.put(
            terminal_event(task_id=task.task_id, summary="The synthetic work is done.")
        )
        await _until(
            lambda: any("synthetic work is done" in text for text in stack.playback.played),
            "completion spoken",
        )
        assert stack.executor._speech._resumable_speech is None
        assert len(stack.inference.requests) == 1


@pytest.mark.asyncio
async def test_completion_queued_behind_a_reply_is_spoken_after_a_typed_command() -> None:
    """A command starts no turn, so it must hand the idle floor to pending mentions."""

    async with _stack() as stack:
        task = await _start_task(stack)
        await _start_speaking(stack)
        # The reply owns the floor, so the completion waits as a mention.
        await stack.session.updates.put(
            terminal_event(
                task_id=task.task_id, event_id="evt_completed_queued", sequence=100,
                summary="The synthetic work is done.",
            )
        )
        await _until(lambda: bool(stack.executor._director.pending_mentions()), "mention")

        # A typed command cuts the reply off and is handled without a model turn.
        await stack.say(f"cancel task: {task.task_id}")
        await _until(
            lambda: any("synthetic work is done" in text for text in stack.playback.played),
            "completion spoken",
        )
        assert len(stack.inference.requests) == 1


# --- Pending proposals: a consumed stop word is intervening input, never a confirmation ---


class _ProposalSurface(CommandSurface):
    def __init__(self) -> None:
        super().__init__()
        self.cancels: list[str] = []

    def natural_cancel_eligible(self, task_id: str) -> bool:
        del task_id
        return True

    async def submit_cancel_command(self, **kwargs: Any) -> WorkCommandAdmission:
        self.cancels.append(kwargs["task_id"])
        return WorkCommandAdmission.ADMITTED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "partials"),
    [("start", ()), ("start", ("Stop",)), ("cancel", ("Stop",))],
    ids=["start-no-partial", "start-streaming-partial", "cancel-streaming-partial"],
)
async def test_consumed_stop_word_retires_a_pending_proposal(
    question: str, partials: tuple[str, ...]
) -> None:
    surface = _ProposalSurface()
    proposals = ConversationTaskProposals(
        surface=surface, observer=lambda *_: None, speech_projection=lambda text: text
    )
    proposals.bind("browser_user", 1)
    proposal = (
        proposals.offer(HostTaskProposalRequest("Inspect release"))
        if question == "start"
        else proposals.offer_cancel(task_id="task_0001", objective="Inspect release")
    )
    proposals.complete_readback(proposal, proposal.readback, queued_chunks=1, confirmed_chunks=1)
    actions, cancelled, responses = action_executor_probe()
    router = ConversationTaskCommandRouter(
        surface=surface, observer=lambda *_: None, reserve_observer_capacity=lambda: None,
        task_proposals=proposals,
    )
    guard = ScriptedEchoGuard(False, False, False, False)
    worker = ConversationSessionWorker(
        participant_identity="browser_user", session_generation=1,
        vad=ScriptedVad(
            VoiceActivity.SPEECH_STARTED, VoiceActivity.SPEECH_ENDED,
            VoiceActivity.SILENCE,
            VoiceActivity.SPEECH_STARTED, VoiceActivity.SPEECH_ENDED,
        ),
        stt=_ScriptedTranscriber((partials, "Stop."), ((), "yes")),
        actions=actions, command_router=router, task_proposals=proposals, echo_guard=guard,
        speech_presence_verifier=ScriptedSpeechPresenceVerifier(SpeechPresence.CONFIRMED_SPEECH),
    )
    worker.start()
    try:
        # "Stop." over the playing reply: consumed, and the pending proposal is retired.
        for frame in _FRAMES:
            await worker.receive_audio("browser_user", 1, frame)
        assert cancelled.is_set() is True
        assert proposals.has_pending is False

        # A later clean "yes" has nothing to confirm: it is an ordinary turn.
        await worker.receive_audio("browser_user", 1, _FRAMES[0])
        for frame in _FRAMES:
            await worker.receive_audio("browser_user", 1, frame)
        await worker.wait_for_responses()
        assert surface.calls == []
        assert surface.cancels == []
        assert [transcript.text for _turn, transcript in responses] == ["yes"]
    finally:
        await worker.close()


class _RouterWithoutInterveningInput:
    async def route(self, text: str) -> bool:
        del text
        return False

    route_spoken = route


def test_a_command_router_without_the_intervening_input_hook_fails_at_construction() -> None:
    # Checked when the worker is built, not when a stop word is first consumed.
    actions, _cancelled, _responses = action_executor_probe()
    with pytest.raises(TypeError, match=r"command_router must provide intervening_spoken_input"):
        ConversationSessionWorker(
            participant_identity="participant", session_generation=1,
            vad=ScriptedVad(), stt=_ScriptedTranscriber(), actions=actions,
            command_router=_RouterWithoutInterveningInput(),  # type: ignore[arg-type]
        )
