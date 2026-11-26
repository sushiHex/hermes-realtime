import asyncio
import hashlib
import json
import re
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager, suppress
from types import MethodType
from typing import cast

import pytest

from hermes_realtime.conversation import (
    ConversationContextSnapshot,
    ConversationContextStore,
    ConversationInferenceRequest,
    ConversationPromptUpdate,
    ForegroundOutputBackpressure,
    ForegroundTurnCoordinator,
    PrivateRunDisclosureError,
    StreamingSpeechLoop,
    TaskTerminalOutcome,
    UpdateDecision,
    UpdateDecisionKind,
)
from hermes_realtime.memory import BuiltinMemorySnapshot
from hermes_realtime.speech import (
    AudioFrame,
    DeliveredSpeechLedger,
    DurationBoundedSynthesizer,
    SpeechChunk,
    Transcript,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("after_text", [False, True])
async def test_producer_failure_retains_typed_terminal_and_safe_marker(capsys, after_text):
    class FailingInference:
        async def stream(self, snapshot, *, turn_id):
            if after_text:
                yield "Synthetic visible text."
            raise ValueError("PRIVATE_TRANSCRIPT https://private.invalid/?token=SECRET")

        async def cancel(self, turn_id):
            pass

        async def close(self):
            pass

    events = []
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(), foreground=ForegroundTurnCoordinator(),
        inference=FailingInference(), synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(), ledger=DeliveredSpeechLedger(),
        observer=lambda kind, data: events.append((kind, dict(data))),
    )
    try:
        with pytest.raises(ValueError):
            await loop._run_turn(
                "synthetic_actual_turn", transcript=Transcript("Synthetic input", final=True),
                announcement=None, updates=(), update_operation=None, typed_input=(3, 7),
            )
        terminals = [data for kind, data in events if kind == "assistant_turn_interrupted"]
        assert len(terminals) == 1
        assert terminals[0]["inputSequence"] == 3 and terminals[0]["bindingGeneration"] == 7
        markers = [line.removeprefix("[foreground-failure] ")
                   for line in capsys.readouterr().out.splitlines()
                   if line.startswith("[foreground-failure] ")]
        # One root failure, one marker: the consumer must not re-report the producer's error.
        assert len(markers) == 1
        assert json.loads(markers[0]) == {
            "version": 1, "stage": "producer", "failure_kind": "value",
            "text_phase": "after_text" if after_text else "before_text",
        }
        assert "PRIVATE" not in markers[0] and "SECRET" not in markers[0]
    finally:
        await loop.close()


@pytest.mark.parametrize("error,kind", [
    (ValueError("PRIVATE_MESSAGE"), "value"), (TypeError("PRIVATE_MESSAGE"), "type"),
    (RuntimeError("PRIVATE_MESSAGE"), "runtime"), (TimeoutError("PRIVATE_MESSAGE"), "timeout"),
    (ExceptionGroup("PRIVATE_MESSAGE", [ValueError("PRIVATE_CHILD")]), "group"),
    (Exception("PRIVATE_MESSAGE"), "other"),
    (type("PRIVATE_EXCEPTION_CLASS", (RuntimeError,), {})("PRIVATE_MESSAGE"), "runtime"),
])
def test_producer_failure_marker_has_only_fixed_categories(capsys, error, kind):
    with pytest.raises(type(error)) as failure:
        StreamingSpeechLoop._raise_iteration_or_close_error(
            "private unused boundary message", None, error, producer_after_text=False,
        )
    assert failure.value is error
    output = capsys.readouterr().out
    assert "PRIVATE" not in output and "private" not in output
    assert json.loads(output.removeprefix("[foreground-failure] ")) == {
        "version": 1, "stage": "producer", "failure_kind": kind, "text_phase": "before_text",
    }


@pytest.mark.parametrize("error", [asyncio.CancelledError(),
                                  BaseExceptionGroup("cancel", [asyncio.CancelledError()])])
def test_cancellation_only_has_no_producer_failure_marker(capsys, error):
    with pytest.raises(BaseException) as failure:
        StreamingSpeechLoop._raise_iteration_or_close_error(
            "cancel", error, None, producer_after_text=False,
        )
    assert failure.value is error
    assert capsys.readouterr().out == ""


@pytest.mark.asyncio
async def test_typed_completion_preserves_source_correlation():
    events = []
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(), foreground=ForegroundTurnCoordinator(),
        inference=RequestRecordingInference(), synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(), ledger=DeliveredSpeechLedger(),
        observer=lambda kind, data: events.append((kind, dict(data))),
    )
    try:
        await loop._run_turn(
            "synthetic_actual_turn", transcript=Transcript("Synthetic input", final=True),
            announcement=None, updates=(), update_operation=None, typed_input=(3, 7),
        )
        assert [data for kind, data in events if kind == "assistant_turn_completed"] == [{
            "turnId": "synthetic_actual_turn", "turnGeneration": 1,
            "inputSequence": 3, "bindingGeneration": 7,
        }]
    finally:
        await loop.close()


@pytest.mark.asyncio
async def test_turn_uses_latest_memory_without_persisting_it() -> None:
    context = ConversationContextStore()
    context.set_memory(BuiltinMemorySnapshot(memory="Prefers short replies.", user="Ari"))
    inference = RequestRecordingInference()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )

    await loop.respond("turn_memory", Transcript(text="What did I prefer?", final=True))

    assert len(inference.requests) == 1
    assert inference.requests[0].memory == BuiltinMemorySnapshot(
        memory="Prefers short replies.", user="Ari"
    )
    assert inference.requests[0].context.memory == inference.requests[0].memory
    assert [row.text for row in context.durable_view().messages] == [
        "What did I prefer?", "I will mention the update now."
    ]


@pytest.mark.asyncio
async def test_adapter_boundary_binds_memory_digest_without_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.conversation import streaming

    captured: list[bytes] = []
    encode = streaming._committed_conversation_context_snapshot_bytes

    def capture(**fields: object) -> bytes:
        result = encode(**fields)  # type: ignore[arg-type]
        captured.append(result)
        return result

    monkeypatch.setattr(streaming, "_committed_conversation_context_snapshot_bytes", capture)
    context = ConversationContextStore()
    memory = BuiltinMemorySnapshot(
        memory="Synthetic \u5408\u6210 preference.", user="Alias", truncated=True
    )
    context.set_memory(memory)
    loop = StreamingSpeechLoop(
        context=context, foreground=ForegroundTurnCoordinator(),
        inference=RequestRecordingInference(), synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(), ledger=DeliveredSpeechLedger(),
    )
    await loop.respond("turn_memory_digest", Transcript(text="Hello.", final=True))
    assert len(captured) == 1
    memory_bytes = json.dumps(
        {"memory": memory.memory, "user": memory.user, "truncated": True},
        ensure_ascii=False, separators=(",", ":"), sort_keys=True,
    ).encode("utf-8")
    assert json.loads(captured[0])["memory"] == {
        "bytes": len(memory_bytes), "sha256": hashlib.sha256(memory_bytes).hexdigest(),
    }
    assert memory.memory.encode("utf-8") not in captured[0]
    assert memory.user.encode("utf-8") not in captured[0]


class BlockingIncrementalInference:
    first_segment = "The first complete answer is long enough to publish immediately."
    second_segment = "The second complete answer is long enough to publish separately."

    def __init__(self) -> None:
        self.first_segment_emitted = asyncio.Event()
        self.release_second_segment = asyncio.Event()
        self.completed = False
        self.snapshots: list[ConversationContextSnapshot] = []

    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        self.snapshots.append(snapshot)
        yield self.first_segment
        self.first_segment_emitted.set()
        await self.release_second_segment.wait()
        yield self.second_segment
        self.completed = True

    def stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        return self._stream(snapshot, turn_id=turn_id)

    async def cancel(self, turn_id: str) -> None:
        del turn_id


class CancellationRacingFailureInference:
    def __init__(self) -> None:
        self.release_failure = asyncio.Event()
        self.failure_ready = asyncio.Event()
        self.raise_failure = asyncio.Event()

    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        yield "The first complete answer is long enough to publish immediately."
        await self.release_failure.wait()
        self.failure_ready.set()
        with suppress(asyncio.CancelledError):
            await self.raise_failure.wait()
        raise RuntimeError("producer boom")

    def stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        return self._stream(snapshot, turn_id=turn_id)

    async def cancel(self, turn_id: str) -> None:
        del turn_id


class MutatedSnapshotContextStore(ConversationContextStore):
    def snapshot(self) -> ConversationContextSnapshot:
        snapshot = super().snapshot()
        object.__setattr__(snapshot.messages[0], "text", "deleg_private_001")
        return snapshot


class InferenceCallProbe:
    def __init__(self) -> None:
        self.stream_called = False

    def stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        self.stream_called = True
        return self._empty()

    async def _empty(self) -> AsyncIterator[str]:
        if False:
            yield ""

    async def cancel(self, turn_id: str) -> None:
        del turn_id


class RequestRecordingInference:
    def __init__(self) -> None:
        self.requests: list[ConversationInferenceRequest] = []

    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del turn_id
        if type(snapshot) is not ConversationInferenceRequest:
            raise TypeError("expected exact ConversationInferenceRequest")
        self.requests.append(snapshot)
        yield "I will mention the update now."

    def stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        return self._stream(snapshot, turn_id=turn_id)

    async def cancel(self, turn_id: str) -> None:
        del turn_id


class CreatingFailureInference(InferenceCallProbe):
    def __init__(self) -> None:
        super().__init__()
        self.cancelled_turns: list[str] = []

    def stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        self.stream_called = True
        raise RuntimeError("inference creation failed")

    async def cancel(self, turn_id: str) -> None:
        self.cancelled_turns.append(turn_id)


class SegmentSynthesizer:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.cancelled_turns: list[str] = []

    async def _synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        self.texts.append(text)
        chunk_number = len(self.texts)
        yield SpeechChunk(
            turn_id=turn_id,
            chunk_id=f"chunk_{chunk_number}",
            text=text,
            audio=AudioFrame(
                pcm=bytes((chunk_number, 0)),
                sample_rate_hz=16_000,
                channels=1,
            ),
        )

    def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        return self._synthesize(text, turn_id)

    async def cancel(self, turn_id: str) -> None:
        self.cancelled_turns.append(turn_id)


def test_streaming_loop_installs_duration_bound_only_when_explicitly_enabled() -> None:
    provider = SegmentSynthesizer()
    bounded = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=InferenceCallProbe(),
        synthesizer=provider,
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
        max_speech_chunk_duration_seconds=3.0,
    )
    legacy = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=InferenceCallProbe(),
        synthesizer=provider,
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )

    assert isinstance(bounded._synthesizer, DurationBoundedSynthesizer)
    assert legacy._synthesizer is provider


class DuplicateChunkSynthesizer(SegmentSynthesizer):
    def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        return self._duplicate_stream(text, turn_id)

    async def _duplicate_stream(
        self,
        text: str,
        turn_id: str,
    ) -> AsyncIterator[SpeechChunk]:
        del text
        for chunk_text in ("First subchunk.", "Duplicate subchunk."):
            yield SpeechChunk(
                turn_id=turn_id,
                chunk_id="chunk_duplicate",
                text=chunk_text,
                audio=AudioFrame(
                    pcm=b"\x01\x00",
                    sample_rate_hz=16_000,
                    channels=1,
                ),
            )


class TwoChunkSegmentSynthesizer(SegmentSynthesizer):
    async def _synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        self.texts.append(text)
        synthesis_number = len(self.texts)
        for chunk_number, chunk_text in enumerate(
            ("First subchunk.", "Second subchunk."),
            start=1,
        ):
            yield SpeechChunk(
                turn_id=turn_id,
                chunk_id=f"multi_{synthesis_number}_{chunk_number}",
                text=chunk_text,
                audio=AudioFrame(
                    pcm=bytes((chunk_number, 0)),
                    sample_rate_hz=16_000,
                    channels=1,
                ),
            )


class CreatingFailureSynthesizer(SegmentSynthesizer):
    def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        del text, turn_id
        raise RuntimeError("synthesis creation failed")


class IterationFailureSynthesizer(SegmentSynthesizer):
    def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        return self._failing_stream(text, turn_id)

    async def _failing_stream(
        self,
        text: str,
        turn_id: str,
    ) -> AsyncIterator[SpeechChunk]:
        del text, turn_id
        if False:
            yield cast(SpeechChunk, object())
        raise RuntimeError("synthesis iteration failed")


class WrongTurnSynthesizer(SegmentSynthesizer):
    def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        return self._wrong_turn_stream(text, turn_id)

    async def _wrong_turn_stream(
        self,
        text: str,
        turn_id: str,
    ) -> AsyncIterator[SpeechChunk]:
        self.texts.append(text)
        del turn_id
        yield SpeechChunk(
            turn_id="turn_other",
            chunk_id="chunk_wrong_turn",
            text=text,
            audio=AudioFrame(pcm=b"\x01\x00", sample_rate_hz=16_000, channels=1),
        )


class MalformedChunkSynthesizer(SegmentSynthesizer):
    def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        return self._malformed_stream(text, turn_id)

    async def _malformed_stream(
        self,
        text: str,
        turn_id: str,
    ) -> AsyncIterator[SpeechChunk]:
        del text, turn_id
        yield cast(SpeechChunk, object())


class MutatedChunkSynthesizer(SegmentSynthesizer):
    def __init__(self) -> None:
        super().__init__()
        self.trap_touched = False

    def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        return self._mutated_stream(text, turn_id)

    async def _mutated_stream(
        self,
        text: str,
        turn_id: str,
    ) -> AsyncIterator[SpeechChunk]:
        owner = self

        class TrapString(str):
            def __eq__(self, other: object) -> bool:
                del other
                owner.trap_touched = True
                raise AssertionError("hostile equality executed")

            def __ne__(self, other: object) -> bool:
                del other
                owner.trap_touched = True
                raise AssertionError("hostile inequality executed")

            __hash__ = str.__hash__

        chunk = SpeechChunk(
            turn_id=turn_id,
            chunk_id="chunk_mutated",
            text=text,
            audio=AudioFrame(pcm=b"\x01\x00", sample_rate_hz=16_000, channels=1),
        )
        object.__setattr__(chunk, "turn_id", TrapString(turn_id))
        yield chunk


class CloseTrackingTextIterator:
    def __init__(self) -> None:
        self._yielded = False
        self.close_count = 0

    def __aiter__(self) -> "CloseTrackingTextIterator":
        return self

    async def __anext__(self) -> str:
        if self._yielded:
            raise StopAsyncIteration
        self._yielded = True
        return "Answer."

    async def aclose(self) -> None:
        self.close_count += 1


class CloseTrackingInference:
    def __init__(self) -> None:
        self.iterator = CloseTrackingTextIterator()
        self.cancelled_turns: list[str] = []

    def stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        return self.iterator

    async def cancel(self, turn_id: str) -> None:
        self.cancelled_turns.append(turn_id)


class NonClosingTextIterator(CloseTrackingTextIterator):
    def __init__(self) -> None:
        super().__init__()
        self.close_started = asyncio.Event()
        self.release_close = asyncio.Event()

    async def aclose(self) -> None:
        self.close_count += 1
        self.close_started.set()
        while not self.release_close.is_set():
            try:
                await self.release_close.wait()
            except asyncio.CancelledError:
                continue


class NonClosingInference(CloseTrackingInference):
    iterator: NonClosingTextIterator

    def __init__(self) -> None:
        super().__init__()
        self.iterator = NonClosingTextIterator()


class BlockingSynthesisIterator:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.close_count = 0

    def __aiter__(self) -> "BlockingSynthesisIterator":
        return self

    async def __anext__(self) -> SpeechChunk:
        self.started.set()
        while not self.release.is_set():
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                continue
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.close_count += 1


class BlockingSynthesisSynthesizer(SegmentSynthesizer):
    def __init__(self) -> None:
        super().__init__()
        self.iterator = BlockingSynthesisIterator()

    def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        del text, turn_id
        return self.iterator


class CloseTrackingChunkIterator:
    def __init__(self, chunk: SpeechChunk) -> None:
        self._chunk: SpeechChunk | None = chunk
        self.close_count = 0

    def __aiter__(self) -> "CloseTrackingChunkIterator":
        return self

    async def __anext__(self) -> SpeechChunk:
        if self._chunk is None:
            raise StopAsyncIteration
        chunk = self._chunk
        self._chunk = None
        return chunk

    async def aclose(self) -> None:
        self.close_count += 1


class CloseTrackingSynthesizer(SegmentSynthesizer):
    def __init__(self) -> None:
        super().__init__()
        self.iterator: CloseTrackingChunkIterator | None = None

    def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        self.iterator = CloseTrackingChunkIterator(
            SpeechChunk(
                turn_id=turn_id,
                chunk_id="chunk_close_tracking",
                text=text,
                audio=AudioFrame(
                    pcm=b"\x01\x00",
                    sample_rate_hz=16_000,
                    channels=1,
                ),
            )
        )
        return self.iterator


class RecordingPlayback:
    def __init__(self) -> None:
        self.chunks: list[SpeechChunk] = []
        self.first_chunk_played = asyncio.Event()
        self.cancelled_turns: list[str] = []
        self.finish_word_turns: list[str] = []

    def finish_word_on_cancel(self, turn_id: str) -> None:
        self.finish_word_turns.append(turn_id)

    async def play(
        self,
        chunk: SpeechChunk,
        *,
        is_valid: Callable[[], bool],
    ) -> None:
        if not is_valid():
            raise asyncio.CancelledError
        self.chunks.append(chunk)
        self.first_chunk_played.set()

    async def cancel(self, turn_id: str) -> None:
        self.cancelled_turns.append(turn_id)


class PerTurnInference:
    def __init__(self) -> None:
        self.cancelled_turns: list[str] = []

    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot
        yield f"Answer for {turn_id}."

    def stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        return self._stream(snapshot, turn_id=turn_id)

    async def cancel(self, turn_id: str) -> None:
        self.cancelled_turns.append(turn_id)


@contextmanager
def _released_on_exit(release: asyncio.Event) -> Iterator[None]:
    """Release a never-returning fake even when the test body fails.

    A failed assertion would otherwise leave the fake's task pending forever, and
    asyncio teardown would hang until pytest-timeout, hiding the failure (#597).
    """
    try:
        yield
    finally:
        release.set()


async def _assert_settles_within_outer_bound(task: asyncio.Future[object]) -> None:
    """Assert a task held by a never-returning fake settles through the cleanup bound.

    Only the loop's finite cleanup bound can settle the task. 0.5 s is far above the
    tests' 0.02 s bound, so a scheduling stall cannot fail it, and below the 1 s
    default, so an ignored or missing bound still does. It waits without cancelling,
    so a missing bound fails here instead of hanging. A fixed sleep-then-done() check
    failed on any ~80 ms stall in the window, though the task settled just after (#597).
    """
    done, _ = await asyncio.wait({task}, timeout=0.5)
    assert task in done, "task did not settle within the outer bound"


class NonReturningCancelInference(PerTurnInference):
    def __init__(self) -> None:
        super().__init__()
        self.cancel_started = asyncio.Event()
        self.release_cancel = asyncio.Event()

    async def cancel(self, turn_id: str) -> None:
        self.cancelled_turns.append(turn_id)
        self.cancel_started.set()
        while not self.release_cancel.is_set():
            try:
                await self.release_cancel.wait()
            except asyncio.CancelledError:
                continue


class EagerTwoSegmentInference(PerTurnInference):
    first_segment = "The first complete answer has enough words to stay separately spoken."
    second_segment = "The second complete answer has enough words to stay separately spoken."

    def __init__(self) -> None:
        super().__init__()
        self.second_segment_emitted = asyncio.Event()

    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        yield self.first_segment
        self.second_segment_emitted.set()
        yield self.second_segment


class EagerOneSegmentInference(PerTurnInference):
    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        yield "Complete answer."


class ShortThenContextInference(PerTurnInference):
    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        yield "I'm here."
        yield "I can help with the next step."


class ThreeShortSegmentsInference(PerTurnInference):
    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        yield "Hi."
        yield "I'm here."
        yield "Ready?"


class ShortThenBlockingInference(PerTurnInference):
    def __init__(self) -> None:
        super().__init__()
        self.blocked = asyncio.Event()
        self.closed = asyncio.Event()

    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        try:
            yield "I'm here."
            self.blocked.set()
            await asyncio.Event().wait()
        finally:
            self.closed.set()


class MatchingTwoChunkInference(PerTurnInference):
    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        yield "First subchunk.Second subchunk."


class EagerThreeSegmentInference(PerTurnInference):
    segments = (
        "Segment one contains enough detail to remain its own spoken chunk.",
        "Segment two contains enough detail to remain its own spoken chunk.",
        "Segment three contains enough detail to remain its own spoken chunk.",
    )

    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        for segment in self.segments:
            yield segment


class PrefetchProbeSynthesizer(SegmentSynthesizer):
    def __init__(self) -> None:
        super().__init__()
        self.second_synthesized = asyncio.Event()
        self.third_synthesis_started = asyncio.Event()

    async def _synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        self.texts.append(text)
        chunk_number = len(self.texts)
        if chunk_number == 2:
            self.second_synthesized.set()
        elif chunk_number == 3:
            self.third_synthesis_started.set()
        yield SpeechChunk(
            turn_id=turn_id,
            chunk_id=f"prefetch_{chunk_number}",
            text=text,
            audio=AudioFrame(
                pcm=bytes((chunk_number, 0)),
                sample_rate_hz=16_000,
                channels=1,
            ),
        )


class CancellationResistantInference(PerTurnInference):
    def __init__(self) -> None:
        super().__init__()
        self.owner_cancelled = asyncio.Event()
        self.release_owner = asyncio.Event()

    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        yield "The first complete answer is long enough to play immediately."
        while not self.release_owner.is_set():
            try:
                await self.release_owner.wait()
            except asyncio.CancelledError:
                self.owner_cancelled.set()


class BlockingAfterFirstInference(PerTurnInference):
    def __init__(self) -> None:
        super().__init__()
        self.owner_cancelled = asyncio.Event()

    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        yield "The first complete answer is long enough to play immediately."
        try:
            await asyncio.Event().wait()
        finally:
            self.owner_cancelled.set()


class OversizedInference(PerTurnInference):
    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        yield "oversized"


class ThreeSegmentInference(PerTurnInference):
    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        for segment in ("One.", "Two.", "Three."):
            yield segment


class BurstInference(PerTurnInference):
    def __init__(self, playback_started: asyncio.Event) -> None:
        super().__init__()
        self._playback_started = playback_started

    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        yield "The first burst segment is long enough to play immediately."
        await self._playback_started.wait()
        for index in range(1, 8):
            yield f"Segment {index}."


class BlockingFirstPlayback(RecordingPlayback):
    def __init__(self) -> None:
        super().__init__()
        self.first_play_started = asyncio.Event()

    async def play(
        self,
        chunk: SpeechChunk,
        *,
        is_valid: Callable[[], bool],
    ) -> None:
        if not is_valid():
            raise asyncio.CancelledError
        self.chunks.append(chunk)
        if chunk.turn_id == "turn_001":
            self.first_play_started.set()
            await asyncio.Future()


class BlockingSecondSubchunkPlayback(RecordingPlayback):
    def __init__(self) -> None:
        super().__init__()
        self.second_subchunk_started = asyncio.Event()

    async def play(
        self,
        chunk: SpeechChunk,
        *,
        is_valid: Callable[[], bool],
    ) -> None:
        if not is_valid():
            raise asyncio.CancelledError
        self.chunks.append(chunk)
        if chunk.turn_id == "turn_001" and chunk.chunk_id == "multi_1_2":
            self.second_subchunk_started.set()
            await asyncio.Future()


class BlockingOriginalAndReplacementPlayback(RecordingPlayback):
    def __init__(self) -> None:
        super().__init__()
        self.original_started = asyncio.Event()
        self.replacement_started = asyncio.Event()

    async def play(
        self,
        chunk: SpeechChunk,
        *,
        is_valid: Callable[[], bool],
    ) -> None:
        if not is_valid():
            raise asyncio.CancelledError
        self.chunks.append(chunk)
        if chunk.turn_id == "turn_001":
            self.original_started.set()
            await asyncio.Future()
        if chunk.turn_id == "turn_new":
            self.replacement_started.set()
            await asyncio.Future()


class PresentationBlockingPlayback(RecordingPlayback):
    def __init__(self) -> None:
        super().__init__()
        self.play_started = asyncio.Event()
        self.release_play = asyncio.Event()

    async def play(
        self,
        chunk: SpeechChunk,
        *,
        is_valid: Callable[[], bool],
    ) -> None:
        if not is_valid():
            raise asyncio.CancelledError
        self.chunks.append(chunk)
        self.play_started.set()
        await self.release_play.wait()
        if not is_valid():
            raise asyncio.CancelledError


class DelayedTransportPlayback(RecordingPlayback):
    def __init__(self) -> None:
        super().__init__()
        self.first_play_entered = asyncio.Event()
        self.first_play_cancelled = asyncio.Event()
        self.release_first_play = asyncio.Event()
        self.transport_writes: list[str] = []

    async def play(
        self,
        chunk: SpeechChunk,
        *,
        is_valid: Callable[[], bool],
    ) -> None:
        if chunk.turn_id == "turn_001":
            self.first_play_entered.set()
            try:
                await self.release_first_play.wait()
            except asyncio.CancelledError:
                self.first_play_cancelled.set()
                await self.release_first_play.wait()
        if not is_valid():
            raise asyncio.CancelledError
        self.transport_writes.append(chunk.turn_id)


class NonReturningPlayback(RecordingPlayback):
    def __init__(self) -> None:
        super().__init__()
        self.play_started = asyncio.Event()
        self.release_play = asyncio.Event()

    async def play(
        self,
        chunk: SpeechChunk,
        *,
        is_valid: Callable[[], bool],
    ) -> None:
        del chunk, is_valid
        self.play_started.set()
        while not self.release_play.is_set():
            try:
                await self.release_play.wait()
            except asyncio.CancelledError:
                continue


class CancellationResistantPlayback(RecordingPlayback):
    def __init__(self) -> None:
        super().__init__()
        self.play_started = asyncio.Event()
        self.play_cancelled = asyncio.Event()
        self.release_play = asyncio.Event()
        self.cancel_started = asyncio.Event()
        self.release_cancel = asyncio.Event()

    async def play(
        self,
        chunk: SpeechChunk,
        *,
        is_valid: Callable[[], bool],
    ) -> None:
        if not is_valid():
            raise asyncio.CancelledError
        self.chunks.append(chunk)
        self.play_started.set()
        while not self.release_play.is_set():
            try:
                await self.release_play.wait()
            except asyncio.CancelledError:
                self.play_cancelled.set()

    async def cancel(self, turn_id: str) -> None:
        self.cancelled_turns.append(turn_id)
        self.cancel_started.set()
        await self.release_cancel.wait()


class FailingPlayback(RecordingPlayback):
    async def play(
        self,
        chunk: SpeechChunk,
        *,
        is_valid: Callable[[], bool],
    ) -> None:
        del chunk, is_valid
        raise RuntimeError("playback failed")


class FixedSegmentsInference(PerTurnInference):
    def __init__(self, *segments: str) -> None:
        super().__init__()
        self._segments = segments

    async def _stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        for segment in self._segments:
            yield segment


class SentenceSliceSynthesizer(SegmentSynthesizer):
    """Yield exact sentence slices of a segment without the whitespace between them."""

    async def _synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        self.texts.append(text)
        synthesis_number = len(self.texts)
        for chunk_number, match in enumerate(re.finditer(r"\S[^.?!]*[.?!]", text), start=1):
            yield SpeechChunk(
                turn_id=turn_id,
                chunk_id=f"slice_{synthesis_number}_{chunk_number}",
                text=match.group(0),
                audio=AudioFrame(
                    pcm=bytes((chunk_number, 0)),
                    sample_rate_hz=16_000,
                    channels=1,
                ),
            )


class ContextProbePlayback(RecordingPlayback):
    """Record live context at each play and block chosen (turn, chunk) pairs forever."""

    def __init__(
        self,
        context: ConversationContextStore,
        *,
        block: tuple[tuple[str, str], ...] = (),
    ) -> None:
        super().__init__()
        self._context = context
        self._block = block
        self.context_at_play: list[list[str]] = []
        self.blocked = asyncio.Event()

    async def play(
        self,
        chunk: SpeechChunk,
        *,
        is_valid: Callable[[], bool],
    ) -> None:
        if not is_valid():
            raise asyncio.CancelledError
        self.context_at_play.append(
            [message.text for message in self._context.snapshot().messages]
        )
        self.chunks.append(chunk)
        if (chunk.turn_id, chunk.chunk_id) in self._block:
            self.blocked.set()
            await asyncio.Future()


def _context_texts(context: ConversationContextStore) -> list[str]:
    return [message.text for message in context.snapshot().messages]


def _context_rows(context: ConversationContextStore) -> list[tuple[str, str, bool]]:
    return [
        (message.role, message.text, message.interrupted)
        for message in context.snapshot().messages
    ]


@pytest.mark.asyncio
async def test_interrupt_update_uses_foreground_delivery_without_inference() -> None:
    context = ConversationContextStore()
    inference = InferenceCallProbe()
    synthesizer = SegmentSynthesizer()
    playback = RecordingPlayback()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=synthesizer,
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    decision = UpdateDecision(
        sequence=1,
        completion=TaskTerminalOutcome(
            task_id="task_weather",
            status="completed",
            summary="Rain starts in ten minutes.",
        ),
        kind=UpdateDecisionKind.INTERRUPT.value,
        text="Take an umbrella; rain starts in ten minutes.",
    )

    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "update_1")
    await loop._announce_update(authority, operation, "update_1", decision)

    assert inference.stream_called is False
    assert synthesizer.texts == ["Take an umbrella; rain starts in ten minutes."]
    assert [chunk.text for chunk in playback.chunks] == [
        "Take an umbrella; rain starts in ten minutes."
    ]
    assert [(message.role, message.text) for message in context.snapshot().messages] == [
        ("assistant", "Take an umbrella; rain starts in ten minutes.")
    ]
    assert loop._finish_update_operation(authority, operation) is True


@pytest.mark.asyncio
async def test_mention_update_is_framed_for_next_real_user_turn_only() -> None:
    context = ConversationContextStore()
    context.record_task_accepted(
        task_id="task_prior",
        run_id="deleg_prior",
        objective="Finish prior background work.",
    )
    context.record_task_completed(task_id="task_prior", run_id="deleg_prior")
    inference = RequestRecordingInference()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )
    mention = UpdateDecision(
        sequence=7,
        completion=TaskTerminalOutcome(
            task_id="task_report",
            status="completed",
            summary="The report is ready.",
        ),
        kind=UpdateDecisionKind.MENTION_NEXT.value,
        text="The requested report is ready.",
    )

    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "turn_mention")
    await loop._respond_with_updates(
        authority,
        operation,
        "turn_mention",
        Transcript(text="What should we do next?", final=True),
        (mention,),
    )

    assert len(inference.requests) == 1
    assert inference.requests[0].terminal_task_count == 1
    assert inference.requests[0].updates == (
        ConversationPromptUpdate(
            sequence=7,
            task_id="task_report",
            status="completed",
            text="The requested report is ready.",
        ),
    )
    assert [(message.role, message.text) for message in inference.requests[0].context.messages] == [
        ("user", "What should we do next?")
    ]
    assert all(
        message.text != "The requested report is ready."
        for message in context.snapshot().messages
    )
    assert loop._finish_update_operation(authority, operation) is True


def test_update_delivery_proof_is_scoped_to_operation_incarnation() -> None:
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=InferenceCallProbe(),
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )
    authority = loop._bind_update_executor(object())
    first = loop._begin_update_operation(authority, "reused_turn")
    replacement = loop._begin_update_operation(authority, "reused_turn")

    loop._mark_update_operation_delivered(replacement)

    assert loop._finish_update_operation(authority, first) is False
    assert loop._finish_update_operation(authority, replacement) is True


def test_prompt_update_rejects_hostile_status_before_comparison() -> None:
    class HostileStatus(str):
        equality_calls = 0

        def __eq__(self, other: object) -> bool:
            del other
            type(self).equality_calls += 1
            raise AssertionError("hostile status comparison executed")

    with pytest.raises(TypeError, match="status"):
        ConversationPromptUpdate(
            sequence=1,
            task_id="task_safe",
            status=HostileStatus("completed"),
            text="The requested report is ready.",
        )

    assert HostileStatus.equality_calls == 0


@pytest.mark.asyncio
async def test_partial_transcript_is_rejected_before_inference_or_context() -> None:
    context = ConversationContextStore()
    inference = InferenceCallProbe()
    playback = RecordingPlayback()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )

    with pytest.raises(ValueError, match="only final transcripts"):
        await loop.respond("turn_001", Transcript(text="Partial", final=False))

    assert inference.stream_called is False
    assert context.snapshot().messages == ()
    assert playback.chunks == []


@pytest.mark.asyncio
async def test_inference_creation_failure_settles_owner_before_return() -> None:
    context = ConversationContextStore()
    foreground = ForegroundTurnCoordinator()
    inference = CreatingFailureInference()
    playback = RecordingPlayback()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=foreground,
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )

    with pytest.raises(RuntimeError, match="inference creation failed"):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert inference.cancelled_turns == ["turn_001"]
    assert foreground.active_task_count == 0
    assert playback.chunks == []
    assert [message.text for message in context.snapshot().messages] == ["Question?"]


@pytest.mark.asyncio
async def test_assistant_partial_is_visible_before_delivery_confirmed_final() -> None:
    context = ConversationContextStore()
    playback = PresentationBlockingPlayback()
    observed: list[tuple[str, dict[str, str | int | bool | None]]] = []
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=RequestRecordingInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        observer=lambda kind, data: observed.append((kind, data)),
    )

    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.play_started.wait(), timeout=1)

    assert observed == [
        (
            "first_foreground_token",
            {"turnId": "turn_001", "turnGeneration": 1},
        ),
        (
            "assistant_text_generated",
            {
                "role": "assistant",
                "text": "I will mention the update now.",
                "turnId": "turn_001",
                "turnGeneration": 1,
                "segmentId": "segment_1",
            },
        ),
        (
            "first_playable_audio",
            {"turnId": "turn_001", "turnGeneration": 1},
        ),
        (
            "transcript_partial",
            {
                "role": "assistant",
                "text": "I will mention the update now.",
                "turnId": "turn_001",
                "turnGeneration": 1,
                "chunkId": "chunk_1",
                "segmentId": "segment_1",
                "segmentTextOffsetUtf16": 0,
            },
        ),
    ]
    # Projection shows generated text immediately; model context waits for delivery.
    assert [message.text for message in context.snapshot().messages] == ["Question?"]

    playback.release_play.set()
    await asyncio.wait_for(response, timeout=1)

    assert observed[-2] == (
        "transcript_final",
        {
            "role": "assistant",
            "text": "I will mention the update now.",
            "turnId": "turn_001",
            "turnGeneration": 1,
            "chunkId": "chunk_1",
            "segmentId": "segment_1",
        },
    )
    assert [message.text for message in context.snapshot().messages] == [
        "Question?",
        "I will mention the update now.",
    ]


@pytest.mark.asyncio
async def test_cancelled_assistant_turn_projects_exact_terminal_identity(capsys) -> None:
    playback = PresentationBlockingPlayback()
    observed: list[tuple[str, dict[str, str | int | bool | None]]] = []
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=RequestRecordingInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        observer=lambda kind, data: observed.append((kind, data)),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.play_started.wait(), timeout=1)

    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert observed[-1] == (
        "assistant_turn_interrupted",
        {"turnId": "turn_001", "turnGeneration": 1},
    )
    assert "[foreground-failure]" not in capsys.readouterr().out


@pytest.mark.asyncio
async def test_conditional_cancel_preserves_stale_owner_and_revokes_exact_owner() -> None:
    playback = PresentationBlockingPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=RequestRecordingInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_002", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.play_started.wait(), timeout=1)

    assert loop.active_turn_id == "turn_002"
    assert await loop.cancel_if_active("turn_001") is False
    assert loop.active_turn_id == "turn_002"
    assert loop.foreground_active is True
    assert response.done() is False

    assert await loop.cancel_if_active("turn_002") is True
    with pytest.raises(asyncio.CancelledError):
        await response
    assert loop.active_turn_id is None
    assert loop.foreground_active is False


class CancellationObservingPlayback(BlockingFirstPlayback):
    def __init__(self) -> None:
        super().__init__()
        self.marks_at_cancellation: list[tuple[str, ...]] = []

    async def play(
        self,
        chunk: SpeechChunk,
        *,
        is_valid: Callable[[], bool],
    ) -> None:
        try:
            await super().play(chunk, is_valid=is_valid)
        except asyncio.CancelledError:
            self.marks_at_cancellation.append(tuple(self.finish_word_turns))
            raise


@pytest.mark.asyncio
async def test_barge_in_marks_a_word_boundary_stop_before_cancelling_playback() -> None:
    playback = CancellationObservingPlayback()
    context = ConversationContextStore()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)

    assert await loop.cancel_if_active("turn_001") is True
    with pytest.raises(asyncio.CancelledError):
        await response

    assert playback.marks_at_cancellation == [("turn_001",)]
    assert playback.cancelled_turns == ["turn_001"]
    assert loop.foreground_active is False
    # The interrupted chunk never confirmed delivery, so nothing of it was heard.
    assert [message.text for message in context.snapshot().messages] == ["Question?"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cancel_method",
    (
        "cancel",
        "cancel_for_host_shutdown",
        "cancel_for_binding_close",
        "cancel_for_retention_expiry",
        "close",
    ),
)
async def test_hard_stops_do_not_finish_the_word(cancel_method: str) -> None:
    playback = CancellationObservingPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)

    await getattr(loop, cancel_method)()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert playback.marks_at_cancellation == [()]
    assert playback.finish_word_turns == []


@pytest.mark.asyncio
async def test_stale_barge_in_does_not_mark_the_current_turn() -> None:
    playback = CancellationObservingPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)

    assert await loop.cancel_if_active("turn_000") is False
    assert playback.finish_word_turns == []

    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response


@pytest.mark.asyncio
async def test_generated_segment_capture_runs_at_publication_and_context_waits_for_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.evidence import (
        AppendDisposition,
        EvidenceAdmissionControllerV1,
        EvidenceTurnLease,
    )

    trace: list[object] = []
    context = ConversationContextStore()
    original_record = context.record_assistant_delivery

    def record_context(**kwargs: object) -> str:
        delivered = original_record(**kwargs)  # type: ignore[arg-type]
        trace.append(("context", _context_texts(context)[-1]))
        return delivered

    class TracingPlayback(RecordingPlayback):
        async def play(
            self,
            chunk: SpeechChunk,
            *,
            is_valid: Callable[[], bool],
        ) -> None:
            trace.append(("played", chunk.text, tuple(_context_texts(context))))
            await super().play(chunk, is_valid=is_valid)

    monkeypatch.setattr(context, "record_assistant_delivery", record_context)
    admission = object.__new__(EvidenceAdmissionControllerV1)
    lease = object.__new__(EvidenceTurnLease)
    object.__setattr__(lease, "evidence_turn_id", "00000000-0000-4000-8000-000000000161")
    object.__setattr__(lease, "binding_id", "00000000-0000-4000-8000-000000000162")
    object.__setattr__(lease, "binding_generation", 1)
    object.__setattr__(
        lease,
        "logical_session_id",
        "00000000-0000-4000-8000-000000000163",
    )

    def admit_generated(
        self: EvidenceAdmissionControllerV1,
        supplied_lease: object,
        text: str,
    ) -> AppendDisposition:
        del self
        assert supplied_lease is lease
        trace.append(("evidence", text))
        return AppendDisposition.ADMITTED

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_generated",
        admit_generated,
        raising=False,
    )
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=EagerOneSegmentInference(),
        synthesizer=SegmentSynthesizer(),
        playback=TracingPlayback(),
        ledger=DeliveredSpeechLedger(),
        evidence_admission=admission,
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "turn_evidence_generated")

    await loop._respond_with_updates(
        authority,
        operation,
        "turn_evidence_generated",
        Transcript(text="Question?", final=True),
        (),
        lease,
    )

    assert trace == [
        ("evidence", "Complete answer."),
        ("played", "Complete answer.", ("Question?",)),
        ("context", "Complete answer."),
    ]


@pytest.mark.asyncio
async def test_generated_capture_failure_cannot_change_context_or_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.evidence import (
        EvidenceAdmissionControllerV1,
        EvidenceTurnLease,
    )

    context = ConversationContextStore()
    playback = RecordingPlayback()
    admission = object.__new__(EvidenceAdmissionControllerV1)
    lease = object.__new__(EvidenceTurnLease)
    object.__setattr__(lease, "evidence_turn_id", "00000000-0000-4000-8000-000000000164")
    object.__setattr__(lease, "binding_id", "00000000-0000-4000-8000-000000000165")
    object.__setattr__(lease, "binding_generation", 1)
    object.__setattr__(
        lease,
        "logical_session_id",
        "00000000-0000-4000-8000-000000000166",
    )

    def fail_capture(
        self: EvidenceAdmissionControllerV1,
        supplied_lease: object,
        text: str,
    ) -> None:
        del self, supplied_lease, text
        raise RuntimeError("injected generated capture failure")

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_generated",
        fail_capture,
    )
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=EagerOneSegmentInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        evidence_admission=admission,
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "turn_capture_failure")

    await loop._respond_with_updates(
        authority,
        operation,
        "turn_capture_failure",
        Transcript(text="Question?", final=True),
        (),
        lease,
    )

    assert [message.text for message in context.snapshot().messages] == [
        "Question?",
        "Complete answer.",
    ]
    assert len(playback.chunks) == 1


@pytest.mark.asyncio
async def test_success_terminal_order_is_transport_context_snapshot_close_settle_observe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.conversation import streaming as streaming_module
    from hermes_realtime.evidence import (
        AppendDisposition,
        EvidenceAdmissionControllerV1,
        EvidenceTurnLease,
    )

    trace: list[str] = []

    class CheckpointChannel:
        async def emit(self, checkpoint: str) -> None:
            trace.append(checkpoint)

    monkeypatch.setattr(
        streaming_module,
        "_current_qualification_checkpoint_channel",
        lambda: CheckpointChannel(),
        raising=False,
    )
    context = ConversationContextStore()
    ledger = DeliveredSpeechLedger()
    admission = object.__new__(EvidenceAdmissionControllerV1)
    lease = object.__new__(EvidenceTurnLease)
    object.__setattr__(lease, "evidence_turn_id", "00000000-0000-4000-8000-000000000181")
    object.__setattr__(lease, "binding_id", "00000000-0000-4000-8000-000000000182")
    object.__setattr__(lease, "binding_generation", 1)
    object.__setattr__(lease, "logical_session_id", "00000000-0000-4000-8000-000000000183")

    original_confirm = ledger.mark_delivered_confirmed
    original_text = ledger.confirmed_text
    original_context = context.record_assistant_delivery
    original_snapshot = ledger.snapshot_turn_counts
    original_close = ledger.close_turn

    def mark_confirmed(receipt: object) -> object:
        trace.append("confirmation")
        return original_confirm(receipt)  # type: ignore[arg-type]

    def confirmed_text(confirmation: object, delivery_admission: object) -> str:
        trace.append("confirmed_text")
        return original_text(confirmation, delivery_admission)  # type: ignore[arg-type]

    def admit_transport(self: object, *args: object, **kwargs: object) -> AppendDisposition:
        del self, args, kwargs
        trace.append("capture")
        return AppendDisposition.ADMITTED

    def record_context(**kwargs: object) -> str:
        trace.append("context")
        return original_context(**kwargs)  # type: ignore[arg-type]

    def snapshot_counts(turn_id: str) -> object:
        trace.append("snapshot")
        return original_snapshot(turn_id)

    def close_turn(turn_id: str) -> None:
        trace.append("close")
        original_close(turn_id)

    def settle(self: object, *args: object, **kwargs: object) -> AppendDisposition:
        del self, args, kwargs
        trace.append("settle")
        return AppendDisposition.ADMITTED

    monkeypatch.setattr(ledger, "mark_delivered_confirmed", mark_confirmed)
    monkeypatch.setattr(ledger, "confirmed_text", confirmed_text)
    monkeypatch.setattr(context, "record_assistant_delivery", record_context)
    monkeypatch.setattr(ledger, "snapshot_turn_counts", snapshot_counts)
    monkeypatch.setattr(ledger, "close_turn", close_turn)
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_generated",
        lambda self, lease, text: AppendDisposition.ADMITTED,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_transport_confirmed_full",
        admit_transport,
    )
    monkeypatch.setattr(EvidenceAdmissionControllerV1, "settle_completed", settle)
    monkeypatch.setattr(
        StreamingSpeechLoop,
        "_observe_terminal_settlement",
        lambda *_args, **_kwargs: True,
    )

    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=EagerOneSegmentInference(),
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=ledger,
        evidence_admission=admission,
        observer=lambda kind, data: trace.append(kind),
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "turn_terminal_order")
    await loop._respond_with_updates(
        authority,
        operation,
        "turn_terminal_order",
        Transcript(text="Question?", final=True),
        (),
        lease,
    )

    critical = [
        item
        for item in trace
        if item
        in {
            "confirmation",
            "confirmed_text",
            "capture",
            "context",
            "snapshot",
            "close",
            "settle",
            "host_response_completed_before_shutdown",
            "assistant_turn_completed",
        }
    ]
    assert critical == [
        "confirmation",
        "confirmed_text",
        "capture",
        "context",
        "confirmed_text",
        "confirmed_text",
        "snapshot",
        "close",
        "settle",
        "host_response_completed_before_shutdown",
        "assistant_turn_completed",
    ]

    checkpoint_count = trace.count("host_response_completed_before_shutdown")
    await loop.respond("turn_without_evidence", Transcript(text="Question?", final=True))
    assert trace.count("host_response_completed_before_shutdown") == checkpoint_count

    def fail_settlement(self: object, *args: object, **kwargs: object) -> AppendDisposition:
        del self, args, kwargs
        raise RuntimeError("injected settlement failure")

    monkeypatch.setattr(EvidenceAdmissionControllerV1, "settle_completed", fail_settlement)
    failed_operation = loop._begin_update_operation(authority, "turn_failed_settlement")
    await loop._respond_with_updates(
        authority,
        failed_operation,
        "turn_failed_settlement",
        Transcript(text="Question?", final=True),
        (),
        lease,
    )
    assert trace.count("host_response_completed_before_shutdown") == checkpoint_count

    monkeypatch.setattr(EvidenceAdmissionControllerV1, "settle_completed", settle)

    def fail_observation(*_args: object, **_kwargs: object) -> bool:
        raise RuntimeError("injected settlement observation failure")

    monkeypatch.setattr(
        StreamingSpeechLoop,
        "_observe_terminal_settlement",
        fail_observation,
    )
    failed_observation = loop._begin_update_operation(authority, "turn_failed_observation")
    await loop._respond_with_updates(
        authority,
        failed_observation,
        "turn_failed_observation",
        Transcript(text="Question?", final=True),
        (),
        lease,
    )
    assert trace.count("host_response_completed_before_shutdown") == checkpoint_count


@pytest.mark.asyncio
async def test_close_failure_after_context_commit_records_failure_before_settlement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.evidence import (
        AppendDisposition,
        CauseDisposition,
        EvidenceAdmissionControllerV1,
        EvidenceTurnLease,
        TerminalCauseCapabilityV1,
        TerminalReason,
    )

    ledger = DeliveredSpeechLedger()
    admission = object.__new__(EvidenceAdmissionControllerV1)
    lease = object.__new__(EvidenceTurnLease)
    cause = object.__new__(TerminalCauseCapabilityV1)
    object.__setattr__(lease, "evidence_turn_id", "00000000-0000-4000-8000-000000000221")
    object.__setattr__(lease, "binding_id", "00000000-0000-4000-8000-000000000222")
    object.__setattr__(lease, "binding_generation", 1)
    object.__setattr__(lease, "logical_session_id", "00000000-0000-4000-8000-000000000223")
    object.__setattr__(lease, "terminal_cause", cause)
    causes: list[TerminalReason] = []
    settlements: list[bool] = []
    original_close = ledger.close_turn
    close_calls = 0

    def close_turn(turn_id: str) -> None:
        nonlocal close_calls
        close_calls += 1
        if close_calls == 1:
            raise RuntimeError("injected ledger close failure")
        original_close(turn_id)

    monkeypatch.setattr(ledger, "close_turn", close_turn)
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_generated",
        lambda self, lease, text: AppendDisposition.ADMITTED,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_transport_confirmed_full",
        lambda self, *args, **kwargs: AppendDisposition.ADMITTED,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "record_terminal_cause",
        lambda self, capability, reason: causes.append(reason) or CauseDisposition.RECORDED,
    )
    def settle_terminal(
        self: object,
        supplied_lease: object,
        **kwargs: object,
    ) -> AppendDisposition:
        del self, supplied_lease
        settlements.append(bool(kwargs["assistant_delivery_context_recorded"]))
        return AppendDisposition.ADMITTED

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "settle_terminal",
        settle_terminal,
    )

    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=EagerOneSegmentInference(),
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=ledger,
        evidence_admission=admission,
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "turn_close_failure")

    with pytest.raises(RuntimeError, match="injected ledger close failure"):
        await loop._respond_with_updates(
            authority,
            operation,
            "turn_close_failure",
            Transcript(text="Question?", final=True),
            (),
            lease,
        )

    assert causes == [TerminalReason.LEDGER_CLOSE_FAILED]
    assert settlements == [True]
    assert close_calls == 2


@pytest.mark.asyncio
async def test_generated_observer_failure_does_not_leave_orphaned_assistant_context() -> None:
    context = ConversationContextStore()

    def reject_generated(kind: str, data: dict[str, str | int | bool | None]) -> None:
        del data
        if kind == "assistant_text_generated":
            raise RuntimeError("projection rejected generated text")

    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=EagerOneSegmentInference(),
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
        observer=reject_generated,
    )

    with pytest.raises(RuntimeError, match="projection rejected generated text"):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert [message.text for message in context.snapshot().messages] == ["Question?"]


@pytest.mark.asyncio
async def test_coalesces_short_leading_segment_with_next_complete_clause() -> None:
    synthesizer = SegmentSynthesizer()
    playback = RecordingPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=ShortThenContextInference(),
        synthesizer=synthesizer,
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    expected = "I'm here. I can help with the next step."
    assert synthesizer.texts == [expected]
    assert [chunk.text for chunk in playback.chunks] == [expected]


@pytest.mark.asyncio
async def test_keeps_short_leading_fragments_buffered_until_context_or_completion() -> None:
    synthesizer = SegmentSynthesizer()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=ThreeShortSegmentsInference(),
        synthesizer=synthesizer,
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert synthesizer.texts == ["Hi. I'm here. Ready?"]


@pytest.mark.asyncio
async def test_final_short_segment_is_flushed_unchanged() -> None:
    synthesizer = SegmentSynthesizer()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=EagerOneSegmentInference(),
        synthesizer=synthesizer,
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert synthesizer.texts == ["Complete answer."]


@pytest.mark.asyncio
async def test_short_segment_is_not_combined_past_character_bound() -> None:
    synthesizer = SegmentSynthesizer()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=ShortThenContextInference(),
        synthesizer=synthesizer,
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
        max_segment_chars=len("I can help with the next step."),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert synthesizer.texts == ["I'm here.", "I can help with the next step."]


@pytest.mark.asyncio
async def test_cancel_drops_pending_short_leading_segment() -> None:
    inference = ShortThenBlockingInference()
    synthesizer = SegmentSynthesizer()
    playback = RecordingPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=synthesizer,
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(inference.blocked.wait(), timeout=1)
    assert synthesizer.texts == []
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(playback.first_chunk_played.wait(), timeout=0.05)

    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert inference.closed.is_set()
    assert synthesizer.texts == []
    assert playback.chunks == []


@pytest.mark.asyncio
async def test_automatic_proposal_discards_pending_short_conversation_prefix() -> None:
    from hermes_realtime.conversation.streaming import AcceptedStartInferenceRequest
    from hermes_realtime.conversation.task_proposals import (
        ConversationTaskProposals,
        HostTaskProposalRequest,
    )
    from tests.conversation.test_work_tools import _surface

    context = ConversationContextStore()
    surface, controller, _events = _surface(context=context)
    proposals = ConversationTaskProposals(
        surface=surface,
        observer=lambda *_: None,
        start_policy="automatic",
    )
    proposals.bind("participant", 1)

    class Inference:
        calls = 0

        async def stream(self, snapshot, *, turn_id):
            del turn_id
            self.calls += 1
            if self.calls == 1:
                yield "I'm here."
                yield HostTaskProposalRequest("Inspect the release")
                return
            assert type(snapshot) is AcceptedStartInferenceRequest
            yield "The task is confirmed active."

        async def cancel(self, turn_id):
            del turn_id

    inference = Inference()
    synthesizer = SegmentSynthesizer()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=synthesizer,
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
        task_proposals=proposals,
    )
    try:
        await loop.respond("turn_001", Transcript(text="Inspect release", final=True))
        assert controller.dispatches == [("Inspect the release", "utterance_local_1")]
        assert synthesizer.texts == ["The task is confirmed active."]
    finally:
        await surface.close()


@pytest.mark.asyncio
async def test_interruption_keeps_unheard_segments_out_of_context_but_in_projection() -> None:
    context = ConversationContextStore()
    playback = PresentationBlockingPlayback()
    inference = EagerTwoSegmentInference()
    observed: list[tuple[str, dict[str, str | int | bool | None]]] = []
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        observer=lambda kind, data: observed.append((kind, data)),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.play_started.wait(), timeout=1)
    await asyncio.wait_for(inference.second_segment_emitted.wait(), timeout=1)

    # Both segments are generated and projected, but nothing has been heard.
    assert _context_texts(context) == ["Question?"]

    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    # Nothing was delivered, so the interrupted reply writes no assistant row at all.
    assert _context_texts(context) == ["Question?"]
    generated = [event for event in observed if event[0] == "assistant_text_generated"]
    assert generated == [
        (
            "assistant_text_generated",
            {
                "role": "assistant",
                "text": EagerTwoSegmentInference.first_segment,
                "turnId": "turn_001",
                "turnGeneration": 1,
                "segmentId": "segment_1",
            },
        ),
        (
            "assistant_text_generated",
            {
                "role": "assistant",
                "text": EagerTwoSegmentInference.second_segment,
                "turnId": "turn_001",
                "turnGeneration": 1,
                "segmentId": "segment_2",
            },
        ),
    ]
    assert observed[-1][0] == "assistant_turn_interrupted"


@pytest.mark.asyncio
async def test_multi_chunk_segment_upserts_one_row_equal_to_the_exact_segment_slice() -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context)
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference("Hello there.  How are you?"),
        synthesizer=SentenceSliceSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert [chunk.text for chunk in playback.chunks] == ["Hello there.", "How are you?"]
    assert playback.context_at_play == [
        ["Question?"],
        ["Question?", "Hello there."],
    ]
    assert _context_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "Hello there.  How are you?", False),
    ]


@pytest.mark.asyncio
async def test_normal_completion_records_one_heard_row_per_turn_without_marker() -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context)
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference(
            "The first answer is long enough to publish independently.",
            "The second answer is long enough to remain a separate segment.",
            "Third answer.",
        ),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    # Each long segment publishes separately, while delivered speech remains one row.
    assert playback.context_at_play == [
        ["Question?"],
        [
            "Question?",
            "The first answer is long enough to publish independently.",
        ],
        [
            "Question?",
            "The first answer is long enough to publish independently. "
            "The second answer is long enough to remain a separate segment.",
        ],
    ]
    assert _context_rows(context) == [
        ("user", "Question?", False),
        (
            "assistant",
            "The first answer is long enough to publish independently. "
            "The second answer is long enough to remain a separate segment. "
            "Third answer.",
            False,
        ),
    ]


@pytest.mark.asyncio
async def test_the_restart_announcement_row_counts_against_the_window_budget() -> None:
    context = ConversationContextStore(max_item_chars=16, max_window_chars=32)
    context.record_user_transcript(Transcript(text="x" * 16, final=True))
    context.record_user_transcript(Transcript(text="y" * 10, final=True))
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )

    assert await loop.announce("restart_notice", "Back online now.") is True

    # 16 + 10 + 16 passes 32: the announcement is heard context like any reply.
    view = context.durable_view()
    assert [message.text for message in view.messages] == ["y" * 10, "Back online now."]
    assert (view.first, view.unsettled) == (1, 0)


@pytest.mark.asyncio
async def test_a_chunk_not_located_in_a_later_publication_leaves_the_row_unchanged() -> None:
    first_segment = "The located first segment has enough words to publish separately."
    context = ConversationContextStore()
    playback = ContextProbePlayback(context)
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference(first_segment, "Not located."),
        synthesizer=_FirstLocatedSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert [chunk.text for chunk in playback.chunks] == [first_segment, "Elsewhere."]
    assert _context_rows(context) == [
        ("user", "Question?", False),
        ("assistant", first_segment, False),
    ]


class _FirstLocatedSynthesizer(SegmentSynthesizer):
    """Speak the first publication as written and every later one as unrelated text."""

    async def _synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        self.texts.append(text)
        yield SpeechChunk(
            turn_id=turn_id,
            chunk_id=f"located_{len(self.texts)}",
            text=text if len(self.texts) == 1 else "Elsewhere.",
            audio=AudioFrame(pcm=b"\x01\x00", sample_rate_hz=16_000, channels=1),
        )


@pytest.mark.asyncio
async def test_a_long_turn_rolls_over_to_a_new_row_at_a_chunk_boundary_and_never_raises() -> None:
    context = ConversationContextStore(max_item_chars=32)
    observed: list[tuple[str, dict[str, str | int | bool | None]]] = []
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference(
            "One two three.", "Four five six.", "Seven eight nine. Ten eleven."
        ),
        synthesizer=SentenceSliceSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
        observer=lambda kind, data: observed.append((kind, data)),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    # "One two three. Four five six." is 29 characters; adding the next chunk would
    # pass 32, so the row closes and the next starts exactly at that chunk.
    assert _durable_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "One two three. Four five six.", False),
        ("assistant", "Seven eight nine. Ten eleven.", False),
    ]
    assert observed[-1][0] == "assistant_turn_completed"


@pytest.mark.asyncio
async def test_a_rollover_inside_one_publication_starts_at_its_chunk() -> None:
    context = ConversationContextStore(max_item_chars=28)
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference("One two three.", "Four five.  Six seven."),
        synthesizer=SentenceSliceSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    # The second publication's first chunk still fits the row; its second does not.
    # The gap before the rolled-over chunk belongs to neither row.
    assert _durable_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "One two three. Four five.", False),
        ("assistant", "Six seven.", False),
    ]


@pytest.mark.asyncio
async def test_an_interrupted_rolled_over_turn_flags_only_its_last_row() -> None:
    context = ConversationContextStore(max_item_chars=32)
    playback = ContextProbePlayback(context, block=(("turn_001", "slice_2_2"),))
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference(
            "One two three.", "Four five six.", "Seven eight nine. Ten eleven."
        ),
        synthesizer=SentenceSliceSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.blocked.wait(), timeout=1)
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert _durable_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "One two three. Four five six.", False),
        ("assistant", "Seven eight nine.", True),
    ]


@pytest.mark.asyncio
async def test_an_interrupted_multi_sentence_turn_is_one_flagged_row_and_its_replay_one_more(
) -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context, block=(("turn_001", "chunk_3"),))
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference(
            "The first answer is long enough to publish independently.",
            "The second answer is long enough to interrupt separately.",
            "Third answer.",
        ),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.blocked.wait(), timeout=1)
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert _durable_rows(context) == [
        ("user", "Question?", False),
        (
            "assistant",
            "The first answer is long enough to publish independently. "
            "The second answer is long enough to interrupt separately.",
            True,
        ),
    ]

    assert await loop.resume_interrupted() is True

    assert _durable_rows(context) == [
        ("user", "Question?", False),
        (
            "assistant",
            "The first answer is long enough to publish independently. "
            "The second answer is long enough to interrupt separately.",
            True,
        ),
        ("assistant", "Third answer.", False),
    ]


@pytest.mark.asyncio
async def test_model_text_that_reads_like_an_interruption_is_not_flagged() -> None:
    context = ConversationContextStore()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference("I said [speech interrupted]"),
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert _context_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "I said [speech interrupted]", False),
    ]


@pytest.mark.asyncio
async def test_interruption_mid_segment_records_heard_slice_plus_marker() -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context, block=(("turn_001", "slice_1_2"),))
    observed: list[tuple[str, dict[str, str | int | bool | None]]] = []
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference("First part. Second part. Third part."),
        synthesizer=SentenceSliceSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        observer=lambda kind, data: observed.append((kind, data)),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.blocked.wait(), timeout=1)
    assert _context_texts(context) == ["Question?", "First part."]

    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert _context_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "First part.", True),
    ]
    assert [
        data["text"] for kind, data in observed if kind == "assistant_text_generated"
    ] == ["First part. Second part. Third part."]
    assert [data["text"] for kind, data in observed if kind == "transcript_partial"] == [
        "First part.",
        "Second part.",
    ]
    assert observed[-1][0] == "assistant_turn_interrupted"


@pytest.mark.asyncio
async def test_interruption_between_segments_marks_the_last_heard_row() -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context, block=(("turn_001", "chunk_3"),))
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference(
            "The first answer is long enough to publish independently.",
            "The second answer is long enough to interrupt separately.",
            "Third answer.",
        ),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.blocked.wait(), timeout=1)

    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert _context_rows(context) == [
        ("user", "Question?", False),
        (
            "assistant",
            "The first answer is long enough to publish independently. "
            "The second answer is long enough to interrupt separately.",
            True,
        ),
    ]


@pytest.mark.asyncio
async def test_unheard_interrupted_turn_never_marks_an_earlier_turns_row() -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context, block=(("update_1", "chunk_2"),))
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    await loop.respond("turn_001", Transcript(text="Question?", final=True))
    decision = UpdateDecision(
        sequence=1,
        completion=TaskTerminalOutcome(
            task_id="task_weather",
            status="completed",
            summary="Rain starts soon.",
        ),
        kind=UpdateDecisionKind.INTERRUPT.value,
        text="Take an umbrella.",
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "update_1")
    announcement = asyncio.create_task(
        loop._announce_update(authority, operation, "update_1", decision)
    )
    await asyncio.wait_for(playback.blocked.wait(), timeout=1)

    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await announcement

    assert _context_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "Answer for turn_001.", False),
    ]


@pytest.mark.asyncio
async def test_abnormal_end_after_hearing_all_generated_speech_still_marks_cut_off() -> None:
    context = ConversationContextStore()
    inference = BlockingIncrementalInference()
    first_segment_final = asyncio.Event()

    def observe(kind: str, data: dict[str, str | int | bool | None]) -> None:
        del data
        if kind == "transcript_final":
            first_segment_final.set()

    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
        observer=observe,
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    # Every generated segment is fully delivered, but inference is still producing.
    await asyncio.wait_for(first_segment_final.wait(), timeout=1)
    assert inference.completed is False
    assert _context_texts(context) == ["Question?", inference.first_segment]

    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    # The turn did not complete normally, so the reply was cut off.
    assert _context_rows(context) == [
        ("user", "Question?", False),
        ("assistant", inference.first_segment, True),
    ]


@pytest.mark.asyncio
async def test_resume_records_only_newly_heard_text_as_its_own_row() -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context, block=(("turn_001", "slice_1_2"),))
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference("First part. Second part. Third part."),
        synthesizer=SentenceSliceSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.blocked.wait(), timeout=1)
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert await loop.resume_interrupted() is True

    assert [chunk.text for chunk in playback.chunks[-2:]] == ["Second part.", "Third part."]
    assert _context_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "First part.", True),
        ("assistant", " Second part. Third part.", False),
    ]


@pytest.mark.asyncio
async def test_chunks_not_located_in_their_segment_write_no_context_row() -> None:
    context = ConversationContextStore()
    playback = RecordingPlayback()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=EagerOneSegmentInference(),
        synthesizer=TwoChunkSegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert [chunk.text for chunk in playback.chunks] == ["First subchunk.", "Second subchunk."]
    assert _context_texts(context) == ["Question?"]


@pytest.mark.asyncio
async def test_interrupted_evidence_response_retains_canonical_replay_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from uuid import UUID

    from hermes_realtime.evidence import (
        AppendDisposition,
        EvidenceAdmissionControllerV1,
        EvidenceTurnLease,
    )

    context = ConversationContextStore()
    inference = EagerTwoSegmentInference()
    playback = BlockingFirstPlayback()
    captured: list[str] = []
    admission = object.__new__(EvidenceAdmissionControllerV1)

    def capture_generated(
        self: EvidenceAdmissionControllerV1,
        lease: EvidenceTurnLease,
        text: str,
    ) -> AppendDisposition:
        del self, lease
        captured.append(text)
        return AppendDisposition.ADMITTED

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_generated",
        capture_generated,
    )
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        evidence_admission=admission,
    )
    evidence_turn_id = str(UUID(int=1_271, version=4))
    evidence_lease = object.__new__(EvidenceTurnLease)
    object.__setattr__(evidence_lease, "evidence_turn_id", evidence_turn_id)
    object.__setattr__(evidence_lease, "binding_id", str(UUID(int=1_272, version=4)))
    object.__setattr__(evidence_lease, "binding_generation", 1)
    object.__setattr__(
        evidence_lease,
        "logical_session_id",
        str(UUID(int=1_273, version=4)),
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "turn_001")

    response = asyncio.create_task(
        loop._respond_with_updates(
            authority,
            operation,
            "turn_001",
            Transcript(text="Question?", final=True),
            (),
            evidence_lease,
        )
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)
    await asyncio.wait_for(inference.second_segment_emitted.wait(), timeout=1)
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response
    loop._finish_update_operation(authority, operation)

    replay = loop._eligible_replay_identity()
    assert replay is not None
    assert replay.replay_of_evidence_turn_id == evidence_turn_id
    assert replay.replay_generation == 1
    assert replay.replay_of_evidence_turn_id != "turn_001"
    assert captured == [
        EagerTwoSegmentInference.first_segment,
        EagerTwoSegmentInference.second_segment,
    ]

    assert await loop.resume_interrupted(evidence_lease) is True
    assert captured == [
        EagerTwoSegmentInference.first_segment,
        EagerTwoSegmentInference.second_segment,
    ]


@pytest.mark.asyncio
async def test_resume_interrupted_replays_unconfirmed_suffix_without_new_inference() -> None:
    context = ConversationContextStore()
    inference = EagerTwoSegmentInference()
    playback = BlockingFirstPlayback()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )

    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)
    await asyncio.wait_for(inference.second_segment_emitted.wait(), timeout=1)

    cleanup_entered = asyncio.Event()
    release_cleanup = asyncio.Event()
    original_settle_consumer = loop._settle_consumer

    async def gated_settle_consumer(
        _self: StreamingSpeechLoop,
        consumer: asyncio.Task[None],
    ) -> None:
        cleanup_entered.set()
        await release_cleanup.wait()
        await original_settle_consumer(consumer)

    loop._settle_consumer = MethodType(  # type: ignore[method-assign]
        gated_settle_consumer,
        loop,
    )
    cancellation = asyncio.create_task(loop.cancel())
    await asyncio.wait_for(cleanup_entered.wait(), timeout=1)

    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "mention_during_resume_window")
    decision = UpdateDecision(
        sequence=1,
        completion=TaskTerminalOutcome(
            task_id="task_during_resume_window",
            status="completed",
            summary="Background result ready.",
        ),
        kind=UpdateDecisionKind.MENTION_NEXT.value,
        text="Background result ready.",
    )
    assert (
        await loop._announce_idle_update(
            authority,
            operation,
            "mention_during_resume_window",
            decision,
        )
        is False
    )
    assert loop._finish_update_operation(authority, operation) is False

    release_cleanup.set()
    await cancellation
    loop._settle_consumer = original_settle_consumer  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        await response

    def reject_inference(*args: object, **kwargs: object) -> AsyncIterator[str]:
        del args, kwargs
        raise AssertionError("resume must not invoke inference")

    inference.stream = reject_inference  # type: ignore[method-assign]
    assert await loop.resume_interrupted() is True
    assert await loop.resume_interrupted() is False

    assert [chunk.text for chunk in playback.chunks] == [
        EagerTwoSegmentInference.first_segment,
        EagerTwoSegmentInference.first_segment,
        EagerTwoSegmentInference.second_segment,
    ]
    # Nothing was heard before the interruption; the replay is one turn, so one row.
    assert [message.text for message in context.snapshot().messages] == [
        "Question?",
        f"{EagerTwoSegmentInference.first_segment} {EagerTwoSegmentInference.second_segment}",
    ]


@pytest.mark.asyncio
async def test_resume_replays_publication_when_later_speech_subchunk_was_interrupted() -> None:
    context = ConversationContextStore()
    inference = MatchingTwoChunkInference()
    playback = BlockingSecondSubchunkPlayback()
    observed: list[tuple[str, dict[str, str | int | bool | None]]] = []
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=TwoChunkSegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        observer=lambda kind, data: observed.append((kind, data)),
    )

    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.second_subchunk_started.wait(), timeout=1)
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    def reject_inference(*args: object, **kwargs: object) -> AsyncIterator[str]:
        del args, kwargs
        raise AssertionError("resume must not invoke inference")

    inference.stream = reject_inference  # type: ignore[method-assign]
    assert await loop.resume_interrupted() is True

    assert [chunk.text for chunk in playback.chunks] == [
        "First subchunk.",
        "Second subchunk.",
        "Second subchunk.",
    ]
    # The original turn heard only its first subchunk; the replay adds only the rest.
    assert _context_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "First subchunk.", True),
        ("assistant", "Second subchunk.", False),
    ]
    assert [event for event in observed if event[0] == "assistant_text_generated"] == [
        (
            "assistant_text_generated",
            {
                "role": "assistant",
                "text": "First subchunk.Second subchunk.",
                "turnId": "turn_001",
                "turnGeneration": 1,
                "segmentId": "segment_1",
            },
        )
    ]
    partials = [data for kind, data in observed if kind == "transcript_partial"]
    assert [
        (data["turnId"], data["turnGeneration"], data["segmentId"])
        for data in partials
    ] == [("turn_001", 1, "segment_1")] * 3
    assert [data["segmentTextOffsetUtf16"] for data in partials] == [
        0,
        len("First subchunk."),
        len("First subchunk."),
    ]
    assert [data for kind, data in observed if kind == "first_playable_audio"] == [
        {"turnId": "turn_001", "turnGeneration": 1},
        {"turnId": "turn_001", "turnGeneration": 1},
    ]
    lifecycle_events = [
        data
        for kind, data in observed
        if kind in {"assistant_turn_completed", "assistant_turn_interrupted"}
    ]
    assert lifecycle_events
    assert {
        (data["turnId"], data["turnGeneration"]) for data in lifecycle_events
    } == {("turn_001", 1)}


@pytest.mark.asyncio
async def test_repeated_interruption_preserves_presentation_and_cumulative_audio_prefix() -> None:
    class RepeatedInterruptionPlayback(RecordingPlayback):
        def __init__(self) -> None:
            super().__init__()
            self.second_chunk_attempts = 0
            self.first_interruption = asyncio.Event()
            self.second_interruption = asyncio.Event()

        async def play(
            self,
            chunk: SpeechChunk,
            *,
            is_valid: Callable[[], bool],
        ) -> None:
            if not is_valid():
                raise asyncio.CancelledError
            self.chunks.append(chunk)
            if chunk.text != "Second subchunk.":
                return
            self.second_chunk_attempts += 1
            if self.second_chunk_attempts == 1:
                self.first_interruption.set()
                await asyncio.Future()
            if self.second_chunk_attempts == 2:
                self.second_interruption.set()
                await asyncio.Future()

    playback = RepeatedInterruptionPlayback()
    observed: list[tuple[str, dict[str, str | int | bool | None]]] = []
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=MatchingTwoChunkInference(),
        synthesizer=TwoChunkSegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        observer=lambda kind, data: observed.append((kind, data)),
    )

    original = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.first_interruption.wait(), timeout=1)
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await original

    first_resume = asyncio.create_task(loop.resume_interrupted())
    await asyncio.wait_for(playback.second_interruption.wait(), timeout=1)
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first_resume

    assert await loop.resume_interrupted() is True
    assert [chunk.text for chunk in playback.chunks] == [
        "First subchunk.",
        "Second subchunk.",
        "Second subchunk.",
        "Second subchunk.",
    ]
    lifecycle = [
        data
        for kind, data in observed
        if kind in {"transcript_partial", "assistant_turn_completed", "assistant_turn_interrupted"}
    ]
    assert lifecycle
    assert {(data["turnId"], data["turnGeneration"]) for data in lifecycle} == {
        ("turn_001", 1)
    }


@pytest.mark.asyncio
async def test_resume_does_not_cancel_newer_response_admitted_during_race() -> None:
    inference = EagerOneSegmentInference()
    playback = BlockingOriginalAndReplacementPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    original = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Original?", final=True))
    )
    await asyncio.wait_for(playback.original_started.wait(), timeout=1)
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await original

    resume_waiting = asyncio.Event()
    release_resume = asyncio.Event()
    original_run_turn = loop._run_turn

    async def gated_run_turn(self: StreamingSpeechLoop, turn_id: str, **kwargs: object) -> bool:
        del self
        if turn_id.startswith("resume_"):
            resume_waiting.set()
            await release_resume.wait()
        return await original_run_turn(turn_id, **kwargs)  # type: ignore[arg-type]

    loop._run_turn = MethodType(gated_run_turn, loop)  # type: ignore[method-assign]
    resume = asyncio.create_task(loop.resume_interrupted())
    await asyncio.wait_for(resume_waiting.wait(), timeout=1)

    replacement = asyncio.create_task(
        loop.respond("turn_new", Transcript(text="Replacement?", final=True))
    )
    await asyncio.wait_for(playback.replacement_started.wait(), timeout=1)
    release_resume.set()

    assert await resume is False
    assert replacement.done() is False
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await replacement


@pytest.mark.asyncio
async def test_assistant_projection_carries_stable_turn_and_chunk_identity() -> None:
    observed: list[tuple[str, dict[str, str | int | bool | None]]] = []
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=EagerTwoSegmentInference(),
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
        observer=lambda kind, data: observed.append((kind, data)),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    transcript_events = [
        event for event in observed if event[0] in {"transcript_partial", "transcript_final"}
    ]
    assert transcript_events == [
        (
            "transcript_partial",
            {
                "role": "assistant",
                "text": EagerTwoSegmentInference.first_segment,
                "turnId": "turn_001",
                "turnGeneration": 1,
                "chunkId": "chunk_1",
                "segmentId": "segment_1",
                "segmentTextOffsetUtf16": 0,
            },
        ),
        (
            "transcript_final",
            {
                "role": "assistant",
                "text": EagerTwoSegmentInference.first_segment,
                "turnId": "turn_001",
                "turnGeneration": 1,
                "chunkId": "chunk_1",
                "segmentId": "segment_1",
            },
        ),
        (
            "transcript_partial",
            {
                "role": "assistant",
                "text": EagerTwoSegmentInference.second_segment,
                "turnId": "turn_001",
                "turnGeneration": 1,
                "chunkId": "chunk_2",
                "segmentId": "segment_2",
                "segmentTextOffsetUtf16": 0,
            },
        ),
        (
            "transcript_final",
            {
                "role": "assistant",
                "text": EagerTwoSegmentInference.second_segment,
                "turnId": "turn_001",
                "turnGeneration": 1,
                "chunkId": "chunk_2",
                "segmentId": "segment_2",
            },
        ),
    ]
    assert observed[-1] == (
        "assistant_turn_completed",
        {"turnId": "turn_001", "turnGeneration": 1},
    )


@pytest.mark.asyncio
async def test_final_transcript_streams_first_audio_before_inference_completes() -> None:
    context = ConversationContextStore()
    foreground = ForegroundTurnCoordinator()
    inference = BlockingIncrementalInference()
    synthesizer = SegmentSynthesizer()
    playback = RecordingPlayback()
    ledger = DeliveredSpeechLedger()
    observed: list[tuple[str, dict[str, str | int | bool | None]]] = []

    def observe(kind: str, data: dict[str, str | int | bool | None]) -> None:
        observed.append((kind, data))

    loop = StreamingSpeechLoop(
        context=context,
        foreground=foreground,
        inference=inference,
        synthesizer=synthesizer,
        playback=playback,
        ledger=ledger,
        observer=observe,
    )

    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.first_chunk_played.wait(), timeout=1)

    assert inference.completed is False
    assert response.done() is False
    assert observed[:3] == [
        (
            "first_foreground_token",
            {"turnId": "turn_001", "turnGeneration": 1},
        ),
        (
            "assistant_text_generated",
            {
                "role": "assistant",
                "text": inference.first_segment,
                "turnId": "turn_001",
                "turnGeneration": 1,
                "segmentId": "segment_1",
            },
        ),
        (
            "first_playable_audio",
            {"turnId": "turn_001", "turnGeneration": 1},
        ),
    ]
    assert [chunk.text for chunk in playback.chunks] == [inference.first_segment]
    assert [message.text for message in context.snapshot().messages] == [
        "Question?",
        inference.first_segment,
    ]

    inference.release_second_segment.set()
    await asyncio.wait_for(response, timeout=1)

    assert inference.completed is True
    assert synthesizer.texts == [inference.first_segment, inference.second_segment]
    assert [event for event in observed if event[0] != "assistant_text_generated"] == [
        (
            "first_foreground_token",
            {"turnId": "turn_001", "turnGeneration": 1},
        ),
        (
            "first_playable_audio",
            {"turnId": "turn_001", "turnGeneration": 1},
        ),
        (
            "transcript_partial",
            {
                "role": "assistant",
                "text": inference.first_segment,
                "turnId": "turn_001",
                "turnGeneration": 1,
                "chunkId": "chunk_1",
                "segmentId": "segment_1",
                "segmentTextOffsetUtf16": 0,
            },
        ),
        (
            "transcript_final",
            {
                "role": "assistant",
                "text": inference.first_segment,
                "turnId": "turn_001",
                "turnGeneration": 1,
                "chunkId": "chunk_1",
                "segmentId": "segment_1",
            },
        ),
        (
            "transcript_partial",
            {
                "role": "assistant",
                "text": inference.second_segment,
                "turnId": "turn_001",
                "turnGeneration": 1,
                "chunkId": "chunk_2",
                "segmentId": "segment_2",
                "segmentTextOffsetUtf16": 0,
            },
        ),
        (
            "transcript_final",
            {
                "role": "assistant",
                "text": inference.second_segment,
                "turnId": "turn_001",
                "turnGeneration": 1,
                "chunkId": "chunk_2",
                "segmentId": "segment_2",
            },
        ),
        (
            "assistant_turn_completed",
            {"turnId": "turn_001", "turnGeneration": 1},
        ),
    ]
    assert [chunk.text for chunk in playback.chunks] == [
        inference.first_segment,
        inference.second_segment,
    ]
    assert [message.text for message in context.snapshot().messages] == [
        "Question?",
        f"{inference.first_segment} {inference.second_segment}",
    ]
    assert foreground.active_task_count == 0
    assert ledger.retained_chunk_count == 0


@pytest.mark.asyncio
async def test_replacement_cancels_providers_and_releases_undelivered_speech() -> None:
    context = ConversationContextStore()
    foreground = ForegroundTurnCoordinator()
    synthesizer = SegmentSynthesizer()
    playback = BlockingFirstPlayback()
    ledger = DeliveredSpeechLedger()
    inference = PerTurnInference()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=foreground,
        inference=inference,
        synthesizer=synthesizer,
        playback=playback,
        ledger=ledger,
    )

    first = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="First question?", final=True))
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)

    await asyncio.wait_for(
        loop.respond("turn_002", Transcript(text="Second question?", final=True)),
        timeout=1,
    )
    with pytest.raises(asyncio.CancelledError):
        await first

    assert inference.cancelled_turns == ["turn_001"]
    assert synthesizer.cancelled_turns == ["turn_001"]
    assert playback.cancelled_turns == ["turn_001"]
    assert ledger.retained_chunk_count == 0
    assert ledger.pending() == ()
    assert await loop.resume_interrupted() is False
    # The replaced turn's answer was never delivered, so it never entered context.
    assert [message.text for message in context.snapshot().messages] == [
        "First question?",
        "Second question?",
        "Answer for turn_002.",
    ]


@pytest.mark.asyncio
async def test_evidence_backed_replacement_records_cause_before_old_turn_settlement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.evidence import (
        AppendDisposition,
        CauseDisposition,
        EvidenceAdmissionControllerV1,
        EvidenceTurnLease,
        TerminalCauseCapabilityV1,
        TerminalReason,
    )

    playback = BlockingFirstPlayback()
    ledger = DeliveredSpeechLedger()
    admission = object.__new__(EvidenceAdmissionControllerV1)
    first_lease = object.__new__(EvidenceTurnLease)
    second_lease = object.__new__(EvidenceTurnLease)
    first_cause = object.__new__(TerminalCauseCapabilityV1)
    second_cause = object.__new__(TerminalCauseCapabilityV1)
    for lease, suffix, cause in (
        (first_lease, "201", first_cause),
        (second_lease, "211", second_cause),
    ):
        object.__setattr__(
            lease,
            "evidence_turn_id",
            f"00000000-0000-4000-8000-000000000{suffix}",
        )
        object.__setattr__(
            lease,
            "binding_id",
            f"00000000-0000-4000-8000-000000000{int(suffix) + 1}",
        )
        object.__setattr__(lease, "binding_generation", 1)
        object.__setattr__(
            lease,
            "logical_session_id",
            f"00000000-0000-4000-8000-000000000{int(suffix) + 2}",
        )
        object.__setattr__(lease, "terminal_cause", cause)

    causes: list[tuple[object, TerminalReason]] = []
    settlements: list[tuple[object, int, int]] = []

    def record_cause(
        self: object,
        capability: object,
        reason: TerminalReason,
    ) -> CauseDisposition:
        del self
        causes.append((capability, reason))
        return CauseDisposition.RECORDED

    def settle_terminal(
        self: object,
        lease: object,
        **kwargs: object,
    ) -> AppendDisposition:
        del self
        settlements.append(
            (
                lease,
                int(kwargs["queued_chunk_count"]),
                int(kwargs["started_chunk_count"]),
            )
        )
        return AppendDisposition.ADMITTED

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_generated",
        lambda self, lease, text: AppendDisposition.ADMITTED,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_transport_confirmed_full",
        lambda self, *args, **kwargs: AppendDisposition.ADMITTED,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "record_terminal_cause",
        record_cause,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "settle_terminal",
        settle_terminal,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "settle_completed",
        lambda self, *args, **kwargs: AppendDisposition.ADMITTED,
    )

    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=ledger,
        evidence_admission=admission,
    )
    authority = loop._bind_update_executor(object())
    first_operation = loop._begin_update_operation(authority, "turn_001")
    first = asyncio.create_task(
        loop._respond_with_updates(
            authority,
            first_operation,
            "turn_001",
            Transcript(text="First question?", final=True),
            (),
            first_lease,
        )
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)

    second_operation = loop._begin_update_operation(authority, "turn_002")
    await asyncio.wait_for(
        loop._respond_with_updates(
            authority,
            second_operation,
            "turn_002",
            Transcript(text="Second question?", final=True),
            (),
            second_lease,
        ),
        timeout=1,
    )
    with pytest.raises(asyncio.CancelledError):
        await first

    assert causes == [(first_cause, TerminalReason.RESPONSE_REPLACED)]
    assert settlements == [(first_lease, 1, 1)]


@pytest.mark.asyncio
async def test_evidence_backed_conditional_cancel_settles_as_barge_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.evidence import (
        AppendDisposition,
        CauseDisposition,
        EvidenceAdmissionControllerV1,
        EvidenceTurnLease,
        TerminalCauseCapabilityV1,
        TerminalReason,
    )

    admission = object.__new__(EvidenceAdmissionControllerV1)
    lease = object.__new__(EvidenceTurnLease)
    cause = object.__new__(TerminalCauseCapabilityV1)
    object.__setattr__(lease, "evidence_turn_id", "00000000-0000-4000-8000-000000000231")
    object.__setattr__(lease, "binding_id", "00000000-0000-4000-8000-000000000232")
    object.__setattr__(lease, "binding_generation", 1)
    object.__setattr__(lease, "logical_session_id", "00000000-0000-4000-8000-000000000233")
    object.__setattr__(lease, "terminal_cause", cause)
    reasons: list[TerminalReason] = []
    settlements: list[tuple[int, int]] = []

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_generated",
        lambda self, lease, text: AppendDisposition.ADMITTED,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "record_terminal_cause",
        lambda self, capability, reason: reasons.append(reason)
        or CauseDisposition.RECORDED,
    )

    def settle_terminal(
        self: object,
        supplied_lease: object,
        **kwargs: object,
    ) -> AppendDisposition:
        del self, supplied_lease
        settlements.append(
            (
                int(kwargs["queued_chunk_count"]),
                int(kwargs["started_chunk_count"]),
            )
        )
        return AppendDisposition.ADMITTED

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "settle_terminal",
        settle_terminal,
    )
    playback = BlockingFirstPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        evidence_admission=admission,
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "turn_001")
    response = asyncio.create_task(
        loop._respond_with_updates(
            authority,
            operation,
            "turn_001",
            Transcript(text="Question?", final=True),
            (),
            lease,
        )
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)

    assert await loop.cancel_if_active("turn_001") is True
    with pytest.raises(asyncio.CancelledError):
        await response

    assert reasons == [TerminalReason.BARGE_IN]
    assert settlements == [(1, 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cancel_method", "expected_reason"),
    (
        ("cancel", "STOP_SPEAKING"),
        ("cancel_for_binding_close", "BINDING_CLOSED"),
        ("cancel_for_retention_expiry", "RETENTION_EXPIRED"),
    ),
)
async def test_evidence_backed_owned_cancel_settles_with_exact_reason(
    monkeypatch: pytest.MonkeyPatch,
    cancel_method: str,
    expected_reason: str,
) -> None:
    from hermes_realtime.evidence import (
        AppendDisposition,
        CauseDisposition,
        EvidenceAdmissionControllerV1,
        EvidenceTurnLease,
        TerminalCauseCapabilityV1,
        TerminalReason,
    )

    admission = object.__new__(EvidenceAdmissionControllerV1)
    lease = object.__new__(EvidenceTurnLease)
    cause = object.__new__(TerminalCauseCapabilityV1)
    object.__setattr__(lease, "evidence_turn_id", "00000000-0000-4000-8000-000000000241")
    object.__setattr__(lease, "binding_id", "00000000-0000-4000-8000-000000000242")
    object.__setattr__(lease, "binding_generation", 1)
    object.__setattr__(lease, "logical_session_id", "00000000-0000-4000-8000-000000000243")
    object.__setattr__(lease, "terminal_cause", cause)
    reasons: list[TerminalReason] = []
    settlements: list[tuple[int, int]] = []

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_generated",
        lambda self, lease, text: AppendDisposition.ADMITTED,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "record_terminal_cause",
        lambda self, capability, reason: reasons.append(reason)
        or CauseDisposition.RECORDED,
    )

    def settle_terminal(
        self: object,
        supplied_lease: object,
        **kwargs: object,
    ) -> AppendDisposition:
        del self, supplied_lease
        settlements.append(
            (
                int(kwargs["queued_chunk_count"]),
                int(kwargs["started_chunk_count"]),
            )
        )
        return AppendDisposition.ADMITTED

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "settle_terminal",
        settle_terminal,
    )
    playback = BlockingFirstPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        evidence_admission=admission,
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "turn_001")
    response = asyncio.create_task(
        loop._respond_with_updates(
            authority,
            operation,
            "turn_001",
            Transcript(text="Question?", final=True),
            (),
            lease,
        )
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)

    await getattr(loop, cancel_method)()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert reasons == [TerminalReason[expected_reason]]
    assert settlements == [(1, 1)]


@pytest.mark.asyncio
async def test_evidence_backed_loop_close_settles_as_host_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.evidence import (
        AppendDisposition,
        CauseDisposition,
        EvidenceAdmissionControllerV1,
        EvidenceTurnLease,
        TerminalCauseCapabilityV1,
        TerminalReason,
    )

    admission = object.__new__(EvidenceAdmissionControllerV1)
    lease = object.__new__(EvidenceTurnLease)
    cause = object.__new__(TerminalCauseCapabilityV1)
    object.__setattr__(lease, "evidence_turn_id", "00000000-0000-4000-8000-000000000251")
    object.__setattr__(lease, "binding_id", "00000000-0000-4000-8000-000000000252")
    object.__setattr__(lease, "binding_generation", 1)
    object.__setattr__(lease, "logical_session_id", "00000000-0000-4000-8000-000000000253")
    object.__setattr__(lease, "terminal_cause", cause)
    reasons: list[TerminalReason] = []
    settlements: list[tuple[int, int]] = []

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_generated",
        lambda self, lease, text: AppendDisposition.ADMITTED,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "record_terminal_cause",
        lambda self, capability, reason: reasons.append(reason)
        or CauseDisposition.RECORDED,
    )

    def settle_terminal(
        self: object,
        supplied_lease: object,
        **kwargs: object,
    ) -> AppendDisposition:
        del self, supplied_lease
        settlements.append(
            (
                int(kwargs["queued_chunk_count"]),
                int(kwargs["started_chunk_count"]),
            )
        )
        return AppendDisposition.ADMITTED

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "settle_terminal",
        settle_terminal,
    )
    playback = BlockingFirstPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        evidence_admission=admission,
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "turn_001")
    response = asyncio.create_task(
        loop._respond_with_updates(
            authority,
            operation,
            "turn_001",
            Transcript(text="Question?", final=True),
            (),
            lease,
        )
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)

    await loop.close()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert reasons == [TerminalReason.HOST_SHUTDOWN]
    assert settlements == [(1, 1)]


@pytest.mark.asyncio
async def test_evidence_backed_response_task_cancel_settles_as_caller_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.evidence import (
        AppendDisposition,
        CauseDisposition,
        EvidenceAdmissionControllerV1,
        EvidenceTurnLease,
        TerminalCauseCapabilityV1,
        TerminalReason,
    )

    admission = object.__new__(EvidenceAdmissionControllerV1)
    lease = object.__new__(EvidenceTurnLease)
    cause = object.__new__(TerminalCauseCapabilityV1)
    object.__setattr__(lease, "evidence_turn_id", "00000000-0000-4000-8000-000000000261")
    object.__setattr__(lease, "binding_id", "00000000-0000-4000-8000-000000000262")
    object.__setattr__(lease, "binding_generation", 1)
    object.__setattr__(lease, "logical_session_id", "00000000-0000-4000-8000-000000000263")
    object.__setattr__(lease, "terminal_cause", cause)
    reasons: list[TerminalReason] = []
    settlements: list[tuple[int, int]] = []

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_generated",
        lambda self, lease, text: AppendDisposition.ADMITTED,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "record_terminal_cause",
        lambda self, capability, reason: reasons.append(reason)
        or CauseDisposition.RECORDED,
    )

    def settle_terminal(
        self: object,
        supplied_lease: object,
        **kwargs: object,
    ) -> AppendDisposition:
        del self, supplied_lease
        settlements.append(
            (
                int(kwargs["queued_chunk_count"]),
                int(kwargs["started_chunk_count"]),
            )
        )
        return AppendDisposition.ADMITTED

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "settle_terminal",
        settle_terminal,
    )
    playback = BlockingFirstPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        evidence_admission=admission,
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "turn_001")
    response = asyncio.create_task(
        loop._respond_with_updates(
            authority,
            operation,
            "turn_001",
            Transcript(text="Question?", final=True),
            (),
            lease,
        )
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)

    response.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert reasons == [TerminalReason.CALLER_CANCELLED]
    assert settlements == [(1, 1)]


@pytest.mark.asyncio
async def test_grouped_synthesis_failures_record_provider_before_terminal_settlement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.evidence import (
        AppendDisposition,
        CauseDisposition,
        EvidenceAdmissionControllerV1,
        EvidenceTurnLease,
        TerminalCauseCapabilityV1,
        TerminalReason,
    )

    class GroupedFailureStream:
        def __aiter__(self):
            return self

        async def __anext__(self) -> SpeechChunk:
            raise RuntimeError("synthesis iteration failed")

        async def aclose(self) -> None:
            raise ValueError("synthesis close failed")

    class GroupedFailureSynthesizer(SegmentSynthesizer):
        def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
            del text, turn_id
            return cast(AsyncIterator[SpeechChunk], GroupedFailureStream())

    admission = object.__new__(EvidenceAdmissionControllerV1)
    lease = object.__new__(EvidenceTurnLease)
    cause = object.__new__(TerminalCauseCapabilityV1)
    object.__setattr__(lease, "evidence_turn_id", "00000000-0000-4000-8000-000000000271")
    object.__setattr__(lease, "binding_id", "00000000-0000-4000-8000-000000000272")
    object.__setattr__(lease, "binding_generation", 1)
    object.__setattr__(lease, "logical_session_id", "00000000-0000-4000-8000-000000000273")
    object.__setattr__(lease, "terminal_cause", cause)
    trace: list[str] = []

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_generated",
        lambda self, lease, text: AppendDisposition.ADMITTED,
    )

    def record_cause(
        self: object,
        capability: object,
        reason: TerminalReason,
    ) -> CauseDisposition:
        del self, capability
        trace.append(f"cause:{reason.value}")
        return CauseDisposition.RECORDED

    def settle_terminal(
        self: object,
        supplied_lease: object,
        **kwargs: object,
    ) -> AppendDisposition:
        del self, supplied_lease, kwargs
        trace.append("settle")
        return AppendDisposition.ADMITTED

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "record_terminal_cause",
        record_cause,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "settle_terminal",
        settle_terminal,
    )
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=GroupedFailureSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
        evidence_admission=admission,
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "turn_grouped")

    with pytest.raises(BaseExceptionGroup) as captured:
        await loop._respond_with_updates(
            authority,
            operation,
            "turn_grouped",
            Transcript(text="Question?", final=True),
            (),
            lease,
        )

    flattened: list[BaseException] = []

    def flatten(error: BaseException) -> None:
        if isinstance(error, BaseExceptionGroup):
            for nested in error.exceptions:
                flatten(nested)
        else:
            flattened.append(error)

    flatten(captured.value)
    assert any(str(error) == "synthesis iteration failed" for error in flattened)
    assert any(str(error) == "synthesis close failed" for error in flattened)
    assert trace == [f"cause:{TerminalReason.PROVIDER_FAILED.value}", "settle"]


@pytest.mark.asyncio
async def test_inference_continues_into_bounded_queue_while_playback_is_blocked() -> None:
    context = ConversationContextStore()
    foreground = ForegroundTurnCoordinator(output_capacity=2)
    inference = EagerTwoSegmentInference()
    playback = BlockingFirstPlayback()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=foreground,
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    observed_second_segment = False
    try:
        await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)
        await asyncio.wait_for(inference.second_segment_emitted.wait(), timeout=0.05)
        observed_second_segment = True
    finally:
        await loop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await response

    assert observed_second_segment is True


@pytest.mark.asyncio
async def test_synthesis_prefetches_exactly_one_chunk_during_current_playback() -> None:
    synthesizer = PrefetchProbeSynthesizer()
    playback = PresentationBlockingPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(output_capacity=3),
        inference=EagerThreeSegmentInference(),
        synthesizer=synthesizer,
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    try:
        await asyncio.wait_for(playback.play_started.wait(), timeout=1)
        await asyncio.wait_for(synthesizer.second_synthesized.wait(), timeout=1)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(synthesizer.third_synthesis_started.wait(), timeout=0.05)
        assert [chunk.text for chunk in playback.chunks] == [
            EagerThreeSegmentInference.segments[0]
        ]
    finally:
        playback.release_play.set()
        await asyncio.wait_for(response, timeout=1)

    assert synthesizer.texts == list(EagerThreeSegmentInference.segments)
    assert [chunk.text for chunk in playback.chunks] == list(
        EagerThreeSegmentInference.segments
    )


@pytest.mark.asyncio
async def test_cancel_caller_cancellation_waits_for_cleanup_and_is_preserved() -> None:
    context = ConversationContextStore()
    foreground = ForegroundTurnCoordinator()
    inference = PerTurnInference()
    synthesizer = SegmentSynthesizer()
    playback = CancellationResistantPlayback()
    ledger = DeliveredSpeechLedger()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=foreground,
        inference=inference,
        synthesizer=synthesizer,
        playback=playback,
        ledger=ledger,
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.play_started.wait(), timeout=1)

    cancellation = asyncio.create_task(loop.cancel())
    await asyncio.wait_for(playback.play_cancelled.wait(), timeout=1)
    cancellation.cancel()
    playback.release_play.set()
    await asyncio.wait_for(playback.cancel_started.wait(), timeout=1)
    assert cancellation.done() is False

    playback.release_cancel.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(cancellation, timeout=1)
    with pytest.raises(asyncio.CancelledError):
        await response

    assert inference.cancelled_turns == ["turn_001"]
    assert synthesizer.cancelled_turns == ["turn_001"]
    assert playback.cancelled_turns == ["turn_001"]
    assert ledger.pending() == ()
    assert ledger.retained_chunk_count == 0
    assert foreground.active_task_count == 0


@pytest.mark.asyncio
async def test_qualification_trace_records_cleanup_for_each_independent_foreground_cancellation(
) -> None:
    """Each cancelled foreground turn has its own cleanup outcome in owner evidence."""

    from hermes_realtime.evidence import TerminalReason
    from tests.support.qualification import InProcessQualificationComposition

    class BlockingPlaybackWithSecondCleanupFailure(RecordingPlayback):
        def __init__(self) -> None:
            super().__init__()
            self.started: dict[str, asyncio.Event] = {}
            self.cancel_count = 0

        async def play(
            self,
            chunk: SpeechChunk,
            *,
            is_valid: Callable[[], bool],
        ) -> None:
            if not is_valid():
                raise asyncio.CancelledError
            self.chunks.append(chunk)
            self.started.setdefault(chunk.turn_id, asyncio.Event()).set()
            await asyncio.Future()

        async def cancel(self, turn_id: str) -> None:
            self.cancelled_turns.append(turn_id)
            self.cancel_count += 1
            if self.cancel_count == 2:
                raise RuntimeError("second foreground cleanup failed")

    qualification = InProcessQualificationComposition()
    playback = BlockingPlaybackWithSecondCleanupFailure()
    with qualification.wire():
        loop = StreamingSpeechLoop(
            context=ConversationContextStore(),
            foreground=ForegroundTurnCoordinator(),
            inference=PerTurnInference(),
            synthesizer=SegmentSynthesizer(),
            playback=playback,
            ledger=DeliveredSpeechLedger(),
        )

    first = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="First?", final=True))
    )
    await asyncio.wait_for(
        playback.started.setdefault("turn_001", asyncio.Event()).wait(), timeout=1
    )
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first

    second = asyncio.create_task(
        loop.respond("turn_002", Transcript(text="Second?", final=True))
    )
    await asyncio.wait_for(
        playback.started.setdefault("turn_002", asyncio.Event()).wait(), timeout=1
    )
    with pytest.raises(BaseExceptionGroup):
        await loop.close()
    with pytest.raises(BaseExceptionGroup):
        await second

    facts = [
        (record.kind.value, getattr(record, "reason", getattr(record, "succeeded", None)))
        for record in qualification.trace.records()
        if record.kind.value in {"cancellation", "foreground_cleanup"}
    ]

    first_cancellation = facts.index(("cancellation", TerminalReason.STOP_SPEAKING))
    second_cancellation = facts.index(("cancellation", TerminalReason.HOST_SHUTDOWN))
    assert first_cancellation < second_cancellation
    assert ("foreground_cleanup", True) in facts[first_cancellation + 1 : second_cancellation]
    assert ("foreground_cleanup", False) in facts[second_cancellation + 1 :]


@pytest.mark.asyncio
async def test_authority_revocation_unlocks_provider_cleanup_and_close_supersedes_waiter() -> None:
    class CleanupBarrierPlayback(BlockingFirstPlayback):
        def __init__(self) -> None:
            super().__init__()
            self.cancel_entered = asyncio.Event()
            self.release_cancel = asyncio.Event()
            self.loop: StreamingSpeechLoop | None = None

        async def cancel(self, turn_id: str) -> None:
            self.cancelled_turns.append(turn_id)
            assert self.loop is not None
            assert not self.loop._lifecycle_lock.locked()
            self.cancel_entered.set()
            await self.release_cancel.wait()

    foreground = ForegroundTurnCoordinator()
    playback = CleanupBarrierPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=foreground,
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    playback.loop = loop
    first = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="First?", final=True))
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)

    cancellation = asyncio.create_task(loop.cancel())
    await asyncio.wait_for(playback.cancel_entered.wait(), timeout=1)
    assert loop.active_turn_id is None
    assert foreground.active_turn_id is None
    replacement = asyncio.create_task(
        loop.respond("turn_002", Transcript(text="Second?", final=True))
    )
    await asyncio.sleep(0)
    assert replacement.done() is False

    closer = asyncio.create_task(loop.close())
    playback.release_cancel.set()
    await asyncio.wait_for(cancellation, timeout=1)
    await asyncio.wait_for(closer, timeout=1)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(replacement, timeout=1)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first, timeout=1)
    with pytest.raises(RuntimeError, match="streaming speech loop is closed"):
        await loop.respond("turn_003", Transcript(text="Late?", final=True))


@pytest.mark.asyncio
async def test_respond_cancellation_preserves_racing_producer_failure() -> None:
    context = ConversationContextStore()
    foreground = ForegroundTurnCoordinator()
    inference = CancellationRacingFailureInference()
    playback = BlockingFirstPlayback()
    ledger = DeliveredSpeechLedger()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=foreground,
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=ledger,
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)
    inference.release_failure.set()
    await asyncio.wait_for(inference.failure_ready.wait(), timeout=1)

    response.cancel()
    inference.raise_failure.set()
    with pytest.raises(BaseExceptionGroup) as captured:
        await response

    def flatten(error: BaseException) -> list[BaseException]:
        if isinstance(error, BaseExceptionGroup):
            return [item for nested in error.exceptions for item in flatten(nested)]
        return [error]

    failures = flatten(captured.value)
    assert any(isinstance(error, asyncio.CancelledError) for error in failures)
    assert any(
        isinstance(error, RuntimeError) and str(error) == "producer boom"
        for error in failures
    )
    assert ledger.pending() == ()
    assert ledger.retained_chunk_count == 0
    assert foreground.active_task_count == 0
    assert not any(
        task.get_name().startswith("foreground-speech-monitor:")
        for task in asyncio.all_tasks()
        if task is not asyncio.current_task()
    )


@pytest.mark.asyncio
async def test_oversized_inference_segment_fails_before_tts_or_playback() -> None:
    context = ConversationContextStore()
    inference = OversizedInference()
    synthesizer = SegmentSynthesizer()
    playback = RecordingPlayback()
    ledger = DeliveredSpeechLedger()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=synthesizer,
        playback=playback,
        ledger=ledger,
        max_segment_chars=4,
    )

    with pytest.raises(ValueError, match="segment.*capacity"):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert synthesizer.texts == []
    assert playback.chunks == []
    assert inference.cancelled_turns == ["turn_001"]
    assert ledger.pending() == ()
    assert ledger.retained_chunk_count == 0


def test_segment_character_bound_rejects_boolean() -> None:
    with pytest.raises(TypeError, match="max_segment_chars.*exact integer"):
        StreamingSpeechLoop(
            context=ConversationContextStore(),
            foreground=ForegroundTurnCoordinator(),
            inference=PerTurnInference(),
            synthesizer=SegmentSynthesizer(),
            playback=RecordingPlayback(),
            ledger=DeliveredSpeechLedger(),
            max_segment_chars=True,
        )


def test_segment_character_bound_rejects_zero() -> None:
    with pytest.raises(ValueError, match="max_segment_chars.*positive"):
        StreamingSpeechLoop(
            context=ConversationContextStore(),
            foreground=ForegroundTurnCoordinator(),
            inference=PerTurnInference(),
            synthesizer=SegmentSynthesizer(),
            playback=RecordingPlayback(),
            ledger=DeliveredSpeechLedger(),
            max_segment_chars=0,
        )


def test_segment_character_bound_rejects_unsupported_maximum() -> None:
    with pytest.raises(ValueError, match="max_segment_chars.*supported maximum"):
        StreamingSpeechLoop(
            context=ConversationContextStore(),
            foreground=ForegroundTurnCoordinator(),
            inference=PerTurnInference(),
            synthesizer=SegmentSynthesizer(),
            playback=RecordingPlayback(),
            ledger=DeliveredSpeechLedger(),
            max_segment_chars=65_537,
        )


@pytest.mark.asyncio
async def test_segment_count_capacity_invalidates_queued_segments_before_tts() -> None:
    context = ConversationContextStore()
    inference = ThreeSegmentInference()
    synthesizer = SegmentSynthesizer()
    playback = RecordingPlayback()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=synthesizer,
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        max_segments=2,
    )

    with pytest.raises(ValueError, match="segment count capacity"):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert synthesizer.texts == []
    assert playback.chunks == []
    assert inference.cancelled_turns == ["turn_001"]
    assert [message.text for message in context.snapshot().messages] == [
        "Question?",
    ]


def test_segment_count_bound_rejects_boolean() -> None:
    with pytest.raises(TypeError, match="max_segments.*exact integer"):
        StreamingSpeechLoop(
            context=ConversationContextStore(),
            foreground=ForegroundTurnCoordinator(),
            inference=PerTurnInference(),
            synthesizer=SegmentSynthesizer(),
            playback=RecordingPlayback(),
            ledger=DeliveredSpeechLedger(),
            max_segments=True,
        )


def test_segment_count_bound_rejects_zero() -> None:
    with pytest.raises(ValueError, match="max_segments.*positive"):
        StreamingSpeechLoop(
            context=ConversationContextStore(),
            foreground=ForegroundTurnCoordinator(),
            inference=PerTurnInference(),
            synthesizer=SegmentSynthesizer(),
            playback=RecordingPlayback(),
            ledger=DeliveredSpeechLedger(),
            max_segments=0,
        )


def test_segment_count_bound_rejects_unsupported_maximum() -> None:
    with pytest.raises(ValueError, match="max_segments.*supported maximum"):
        StreamingSpeechLoop(
            context=ConversationContextStore(),
            foreground=ForegroundTurnCoordinator(),
            inference=PerTurnInference(),
            synthesizer=SegmentSynthesizer(),
            playback=RecordingPlayback(),
            ledger=DeliveredSpeechLedger(),
            max_segments=4097,
        )


@pytest.mark.asyncio
async def test_output_backpressure_cancels_blocked_playback_without_external_stop() -> None:
    context = ConversationContextStore()
    synthesizer = SegmentSynthesizer()
    playback = BlockingFirstPlayback()
    inference = BurstInference(playback.first_play_started)
    ledger = DeliveredSpeechLedger()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(output_capacity=1),
        inference=inference,
        synthesizer=synthesizer,
        playback=playback,
        ledger=ledger,
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    try:
        await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)
        with pytest.raises(ForegroundOutputBackpressure):
            await asyncio.wait_for(asyncio.shield(response), timeout=0.1)
    finally:
        if not response.done():
            await loop.cancel()

    assert inference.cancelled_turns == ["turn_001"]
    assert synthesizer.cancelled_turns == ["turn_001"]
    assert playback.cancelled_turns == ["turn_001"]
    assert ledger.pending() == ()
    assert ledger.retained_chunk_count == 0


@pytest.mark.asyncio
async def test_tts_chunk_for_wrong_turn_is_rejected_before_ledger_or_playback() -> None:
    context = ConversationContextStore()
    synthesizer = WrongTurnSynthesizer()
    playback = RecordingPlayback()
    ledger = DeliveredSpeechLedger()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=synthesizer,
        playback=playback,
        ledger=ledger,
    )

    with pytest.raises(ValueError, match="speech chunk turn_id"):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert playback.chunks == []
    assert ledger.pending() == ()
    assert ledger.retained_chunk_count == 0
    assert [message.text for message in context.snapshot().messages] == [
        "Question?",
    ]
    assert synthesizer.cancelled_turns == ["turn_001"]


@pytest.mark.asyncio
async def test_duplicate_chunk_id_is_rejected_before_second_playback() -> None:
    context = ConversationContextStore()
    ledger = DeliveredSpeechLedger()
    playback = RecordingPlayback()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=DuplicateChunkSynthesizer(),
        playback=playback,
        ledger=ledger,
    )

    with pytest.raises(ValueError, match="duplicate chunk_id"):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert [chunk.text for chunk in playback.chunks] == ["First subchunk."]
    assert [message.text for message in context.snapshot().messages] == [
        "Question?",
    ]
    assert ledger.pending() == ()
    assert ledger.retained_chunk_count == 0


@pytest.mark.asyncio
async def test_synthesis_creation_failure_settles_without_playback() -> None:
    foreground = ForegroundTurnCoordinator()
    synthesizer = CreatingFailureSynthesizer()
    playback = RecordingPlayback()
    ledger = DeliveredSpeechLedger()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=foreground,
        inference=PerTurnInference(),
        synthesizer=synthesizer,
        playback=playback,
        ledger=ledger,
    )

    with pytest.raises(RuntimeError, match="synthesis creation failed"):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert synthesizer.cancelled_turns == ["turn_001"]
    assert playback.chunks == []
    assert ledger.pending() == ()
    assert foreground.active_task_count == 0


@pytest.mark.asyncio
async def test_synthesis_iteration_failure_settles_without_playback() -> None:
    foreground = ForegroundTurnCoordinator()
    synthesizer = IterationFailureSynthesizer()
    playback = RecordingPlayback()
    ledger = DeliveredSpeechLedger()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=foreground,
        inference=PerTurnInference(),
        synthesizer=synthesizer,
        playback=playback,
        ledger=ledger,
    )

    with pytest.raises(RuntimeError, match="synthesis iteration failed"):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert synthesizer.cancelled_turns == ["turn_001"]
    assert playback.chunks == []
    assert ledger.pending() == ()
    assert foreground.active_task_count == 0


@pytest.mark.asyncio
async def test_playback_failure_releases_started_but_unconfirmed_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.evidence import (
        AppendDisposition,
        CauseDisposition,
        EvidenceAdmissionControllerV1,
        EvidenceTurnLease,
        TerminalCauseCapabilityV1,
        TerminalReason,
    )
    from hermes_realtime.evidence.models import (
        SettledTerminalOutcomeV1,
        TerminalDisposition,
    )
    from hermes_realtime.production_observation import _new_observation_channel

    context = ConversationContextStore()
    foreground = ForegroundTurnCoordinator()
    playback = FailingPlayback()
    ledger = DeliveredSpeechLedger()
    causes: list[TerminalReason] = []
    settlements: list[tuple[int, int, bool]] = []
    admission = object.__new__(EvidenceAdmissionControllerV1)
    lease = object.__new__(EvidenceTurnLease)
    object.__setattr__(lease, "evidence_turn_id", "00000000-0000-4000-8000-000000000191")
    object.__setattr__(lease, "binding_id", "00000000-0000-4000-8000-000000000192")
    object.__setattr__(lease, "binding_generation", 1)
    object.__setattr__(lease, "logical_session_id", "00000000-0000-4000-8000-000000000193")
    object.__setattr__(lease, "terminal_cause", object.__new__(TerminalCauseCapabilityV1))
    observations, recorder = _new_observation_channel()

    def record_cause(self: object, capability: object, cause: TerminalReason) -> CauseDisposition:
        del self, capability
        causes.append(cause)
        return CauseDisposition.RECORDED

    def settle(self: object, lease: object, **kwargs: object) -> AppendDisposition:
        del self, lease
        settlements.append(
            (
                int(kwargs["queued_chunk_count"]),
                int(kwargs["started_chunk_count"]),
                bool(kwargs["assistant_delivery_context_recorded"]),
            )
        )
        return AppendDisposition.ADMITTED

    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "try_admit_generated",
        lambda self, lease, text: AppendDisposition.ADMITTED,
    )
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "record_terminal_cause",
        record_cause,
    )
    monkeypatch.setattr(EvidenceAdmissionControllerV1, "settle_terminal", settle)
    monkeypatch.setattr(
        EvidenceAdmissionControllerV1,
        "settled_terminal_outcome",
        lambda _self, supplied_lease: (
            SettledTerminalOutcomeV1(
                terminal_disposition=TerminalDisposition.FAILED,
                terminal_reason=TerminalReason.TRANSPORT_FAILED,
                context_committed=False,
            )
            if supplied_lease is lease
            else None
        ),
    )
    loop = StreamingSpeechLoop(
        context=context,
        foreground=foreground,
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=ledger,
        evidence_admission=admission,
        production_observation_recorder=recorder,
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "turn_001")

    with pytest.raises(RuntimeError, match="playback failed"):
        await loop._respond_with_updates(
            authority,
            operation,
            "turn_001",
            Transcript(text="Question?", final=True),
            (),
            lease,
        )

    assert ledger.pending() == ()
    assert ledger.retained_chunk_count == 0
    assert causes == [TerminalReason.TRANSPORT_FAILED]
    assert settlements == [(1, 1, False)]
    assert [record.kind.value for record in observations.records()] == ["terminal_settled"]
    [settled] = observations.records()
    assert settled.context_committed is False
    assert foreground.active_task_count == 0
    assert [message.text for message in context.snapshot().messages] == [
        "Question?",
    ]




@pytest.mark.asyncio
async def test_nonreturning_provider_cancel_is_bounded_and_releases_ledger() -> None:
    inference = NonReturningCancelInference()
    foreground = ForegroundTurnCoordinator()
    ledger = DeliveredSpeechLedger()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=foreground,
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=FailingPlayback(),
        ledger=ledger,
        cleanup_timeout_seconds=0.02,
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )

    with _released_on_exit(inference.release_cancel):
        await asyncio.wait_for(inference.cancel_started.wait(), timeout=1)
        await _assert_settles_within_outer_bound(response)
        with pytest.raises(
            BaseExceptionGroup, match="streaming response and cleanup"
        ) as failed:
            await response
        assert failed.group_contains(
            TimeoutError, match="inference provider cancellation exceeded finite timeout"
        )

        assert ledger.pending() == ()
        assert ledger.retained_chunk_count == 0
        assert foreground.active_task_count == 0
    await asyncio.sleep(0)
    await loop.cancel()


@pytest.mark.asyncio
async def test_malformed_tts_value_is_rejected_before_field_access() -> None:
    context = ConversationContextStore()
    synthesizer = MalformedChunkSynthesizer()
    playback = RecordingPlayback()
    ledger = DeliveredSpeechLedger()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=synthesizer,
        playback=playback,
        ledger=ledger,
    )

    with pytest.raises(TypeError, match="exact SpeechChunk"):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert playback.chunks == []
    assert ledger.pending() == ()
    assert ledger.retained_chunk_count == 0
    assert [message.text for message in context.snapshot().messages] == [
        "Question?",
    ]


@pytest.mark.asyncio
async def test_close_invalidates_active_speech_and_rejects_new_transcripts() -> None:
    context = ConversationContextStore()
    foreground = ForegroundTurnCoordinator()
    inference = PerTurnInference()
    synthesizer = SegmentSynthesizer()
    playback = BlockingFirstPlayback()
    ledger = DeliveredSpeechLedger()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=foreground,
        inference=inference,
        synthesizer=synthesizer,
        playback=playback,
        ledger=ledger,
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)

    await loop.close()
    with pytest.raises(asyncio.CancelledError):
        await response
    with pytest.raises(RuntimeError, match="streaming speech loop is closed"):
        await loop.respond("turn_002", Transcript(text="Too late?", final=True))

    async def rejected_owner(_: object) -> None:
        return None

    with pytest.raises(RuntimeError, match="foreground turn coordinator is closed"):
        await foreground.start("turn_003", rejected_owner)

    assert inference.cancelled_turns == ["turn_001"]
    assert synthesizer.cancelled_turns == ["turn_001"]
    assert playback.cancelled_turns == ["turn_001"]
    assert foreground.active_task_count == 0
    assert ledger.pending() == ()
    assert ledger.retained_chunk_count == 0
    assert [message.text for message in context.snapshot().messages] == [
        "Question?",
    ]


@pytest.mark.asyncio
async def test_cancel_during_foreground_drain_still_settles_playback() -> None:
    foreground = ForegroundTurnCoordinator(drain_timeout=1)
    inference = CancellationResistantInference()
    playback = BlockingFirstPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=foreground,
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)
    cancellation = asyncio.create_task(loop.cancel())
    await asyncio.wait_for(inference.owner_cancelled.wait(), timeout=1)

    cancellation.cancel()
    inference.release_owner.set()
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(cancellation, timeout=1)
        assert response.done() is True
        with pytest.raises(asyncio.CancelledError):
            await response
    finally:
        if not response.done():
            await loop.cancel()

    assert playback.cancelled_turns == ["turn_001"]
    assert foreground.active_task_count == 0


@pytest.mark.asyncio
async def test_mutated_chunk_is_rejected_before_hostile_comparison() -> None:
    synthesizer = MutatedChunkSynthesizer()
    playback = RecordingPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=synthesizer,
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )

    with pytest.raises(TypeError, match="turn_id.*exact built-in string"):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert synthesizer.trap_touched is False
    assert playback.chunks == []


@pytest.mark.asyncio
async def test_success_closes_provider_iterators_exactly_once() -> None:
    inference = CloseTrackingInference()
    synthesizer = CloseTrackingSynthesizer()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=synthesizer,
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert inference.iterator.close_count == 1
    assert synthesizer.iterator is not None
    assert synthesizer.iterator.close_count == 1


@pytest.mark.asyncio
async def test_consumer_failure_cancels_blocked_inference_owner() -> None:
    foreground = ForegroundTurnCoordinator()
    inference = BlockingAfterFirstInference()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=foreground,
        inference=inference,
        synthesizer=MalformedChunkSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )

    with pytest.raises(TypeError, match="exact SpeechChunk"):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert inference.owner_cancelled.is_set()
    assert foreground.active_task_count == 0


@pytest.mark.asyncio
async def test_replacement_prevents_delayed_stale_transport_start() -> None:
    playback = DelayedTransportPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    first = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="First?", final=True))
    )
    await asyncio.wait_for(playback.first_play_entered.wait(), timeout=1)
    replacement = asyncio.create_task(
        loop.respond("turn_002", Transcript(text="Second?", final=True))
    )
    await asyncio.wait_for(playback.first_play_cancelled.wait(), timeout=1)

    playback.release_first_play.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    await replacement

    assert playback.transport_writes == ["turn_002"]


@pytest.mark.asyncio
async def test_mutated_snapshot_is_revalidated_before_inference_side_effects() -> None:
    inference = InferenceCallProbe()
    synthesizer = SegmentSynthesizer()
    playback = RecordingPlayback()
    loop = StreamingSpeechLoop(
        context=MutatedSnapshotContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=synthesizer,
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )

    with pytest.raises(PrivateRunDisclosureError):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert inference.stream_called is False
    assert synthesizer.texts == []
    assert playback.chunks == []


@pytest.mark.asyncio
async def test_cancel_fails_closed_within_bound_when_playback_ignores_cancellation() -> None:
    playback = NonReturningPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
        cleanup_timeout_seconds=0.02,
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    with _released_on_exit(playback.release_play):
        await asyncio.wait_for(playback.play_started.wait(), timeout=1)

        cancellation = asyncio.create_task(loop.cancel())
        await _assert_settles_within_outer_bound(cancellation)
        with pytest.raises(TimeoutError, match="speech consumer cleanup"):
            await cancellation

    with pytest.raises(asyncio.CancelledError):
        await response
    await loop.cancel()


@pytest.mark.asyncio
async def test_explicit_cancel_preserves_all_provider_cleanup_failures() -> None:
    class FailingCancelInference(PerTurnInference):
        async def cancel(self, turn_id: str) -> None:
            del turn_id
            raise RuntimeError("inference cancel failed")

    class FailingCancelSynthesizer(SegmentSynthesizer):
        async def cancel(self, turn_id: str) -> None:
            del turn_id
            raise RuntimeError("synthesis cancel failed")

    class FailingCancelPlayback(BlockingFirstPlayback):
        async def cancel(self, turn_id: str) -> None:
            del turn_id
            raise RuntimeError("playback cancel failed")

    playback = FailingCancelPlayback()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=FailingCancelInference(),
        synthesizer=FailingCancelSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.first_play_started.wait(), timeout=1)

    with pytest.raises(BaseExceptionGroup) as captured:
        await loop.cancel()
    rendered = repr(captured.value)
    assert "inference cancel failed" in rendered
    assert "playback cancel failed" in rendered
    assert "synthesis cancel failed" in rendered

    with pytest.raises(BaseExceptionGroup):
        await response


@pytest.mark.asyncio
async def test_replacement_during_blocked_synthesis_anext_fails_closed() -> None:
    synthesizer = BlockingSynthesisSynthesizer()
    playback = RecordingPlayback()
    ledger = DeliveredSpeechLedger()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=PerTurnInference(),
        synthesizer=synthesizer,
        playback=playback,
        ledger=ledger,
        cleanup_timeout_seconds=0.02,
    )
    first = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    with _released_on_exit(synthesizer.iterator.release):
        await asyncio.wait_for(synthesizer.iterator.started.wait(), timeout=1)

        replacement = asyncio.create_task(
            loop.respond("turn_002", Transcript(text="Replacement?", final=True))
        )
        await _assert_settles_within_outer_bound(replacement)
        with pytest.raises(TimeoutError, match="speech consumer cleanup"):
            await replacement

        assert playback.chunks == []
        assert ledger.pending() == ()
    with pytest.raises(asyncio.CancelledError):
        await first
    await loop.cancel()
    assert synthesizer.iterator.close_count == 1


@pytest.mark.asyncio
async def test_nonreturning_iterator_close_fails_closed_within_bound() -> None:
    inference = NonClosingInference()
    loop = StreamingSpeechLoop(
        context=ConversationContextStore(),
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
        cleanup_timeout_seconds=0.02,
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )

    with _released_on_exit(inference.iterator.release_close):
        await asyncio.wait_for(inference.iterator.close_started.wait(), timeout=1)
        await _assert_settles_within_outer_bound(response)
        with pytest.raises(TimeoutError, match="iterator cleanup"):
            await response

        orphaned_publication_waits = [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task()
            and "ForegroundTurnCoordinator.next_publication" in repr(task.get_coro())
        ]
        assert orphaned_publication_waits == []

        with pytest.raises(RuntimeError, match="provider cleanup is still pending"):
            await loop.respond("turn_002", Transcript(text="Again?", final=True))
        with pytest.raises(RuntimeError, match="provider cleanup is still pending"):
            await loop.close()

    await asyncio.sleep(0)
    await loop.close()


def _durable_rows(context: ConversationContextStore) -> list[tuple[str, str, bool]]:
    return [
        (message.role, message.text, message.interrupted)
        for message in context.durable_view().messages
    ]


@pytest.mark.asyncio
async def test_a_completed_turn_closes_its_heard_row_so_a_restart_would_not_flag_it() -> None:
    context = ConversationContextStore()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference("First answer.", "Second answer."),
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )

    await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert _durable_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "First answer. Second answer.", False),
    ]


@pytest.mark.asyncio
async def test_a_still_open_heard_row_is_interrupted_in_the_durable_view_only() -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context, block=(("turn_001", "slice_1_2"),))
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference("First part. Second part."),
        synthesizer=SentenceSliceSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.blocked.wait(), timeout=1)

    assert _context_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "First part.", False),
    ]
    assert _durable_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "First part.", True),
    ]

    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response
    assert _durable_rows(context) == _context_rows(context)


@pytest.mark.asyncio
async def test_recording_user_input_when_idle_adds_exactly_one_user_row() -> None:
    context = ConversationContextStore()
    inference = InferenceCallProbe()
    playback = RecordingPlayback()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )

    await loop.record_user_input(Transcript(text="task: check the build", final=True))

    assert _context_rows(context) == [("user", "task: check the build", False)]
    assert inference.stream_called is False
    assert playback.chunks == []
    with pytest.raises(ValueError, match="final"):
        await loop.record_user_input(Transcript(text="partial", final=False))
    await loop.close()
    with pytest.raises(RuntimeError, match="closed"):
        await loop.record_user_input(Transcript(text="task: late", final=True))
    assert _context_rows(context) == [("user", "task: check the build", False)]


@pytest.mark.asyncio
async def test_recording_user_input_settles_live_speech_before_its_row() -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context, block=(("turn_001", "slice_1_2"),))
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference("First part. Second part."),
        synthesizer=SentenceSliceSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.blocked.wait(), timeout=1)
    with pytest.raises(ValueError, match="final"):
        await loop.record_user_input(Transcript(text="partial", final=False))
    assert loop.foreground_active is True

    await loop.record_user_input(Transcript(text="task: check the build", final=True))

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(response, timeout=2)
    assert loop.foreground_active is False
    assert _context_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "First part.", True),
        ("user", "task: check the build", False),
    ]


@pytest.mark.asyncio
async def test_recording_user_input_waits_for_a_revoked_turns_cleanup() -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context, block=(("turn_001", "slice_1_2"),))
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference("First part. Second part."),
        synthesizer=SentenceSliceSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.blocked.wait(), timeout=1)
    # Another owner revoked the turn; its interruption marker has not landed yet.
    cancelling = asyncio.create_task(loop.cancel())
    await asyncio.sleep(0)
    assert loop.foreground_active is False

    await loop.record_user_input(Transcript(text="task: check the build", final=True))

    await asyncio.wait_for(cancelling, timeout=2)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(response, timeout=2)
    assert _context_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "First part.", True),
        ("user", "task: check the build", False),
    ]


@pytest.mark.asyncio
async def test_announce_speaks_fixed_text_as_heard_context_without_inference() -> None:
    context = ConversationContextStore()
    inference = InferenceCallProbe()
    playback = RecordingPlayback()
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )

    assert await loop.announce("restart_announcement", "I restarted.") is True

    assert inference.stream_called is False
    assert [chunk.text for chunk in playback.chunks] == ["I restarted."]
    assert _context_rows(context) == [("assistant", "I restarted.", False)]
    assert _durable_rows(context) == [("assistant", "I restarted.", False)]
    for turn_id in ("", "   ", cast(str, None)):
        with pytest.raises((TypeError, ValueError), match="turn_id"):
            await loop.announce(turn_id, "Again.")
    await loop.close()


@pytest.mark.asyncio
async def test_announce_never_takes_the_floor_from_live_speech() -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context, block=(("turn_001", "chunk_1"),))
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference("Live answer."),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.blocked.wait(), timeout=1)

    assert await loop.announce("restart_announcement", "I restarted.") is False

    assert loop.foreground_active is True
    assert [chunk.text for chunk in playback.chunks] == ["Live answer."]
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response


@pytest.mark.asyncio
async def test_announce_never_discards_resumable_interrupted_speech() -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context, block=(("turn_001", "slice_1_1"),))
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference("First part. Second part."),
        synthesizer=SentenceSliceSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    response = asyncio.create_task(
        loop.respond("turn_001", Transcript(text="Question?", final=True))
    )
    await asyncio.wait_for(playback.blocked.wait(), timeout=1)
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(response, timeout=2)
    resumable = loop._resumable_speech
    assert resumable is not None
    assert loop.foreground_active is False

    assert await loop.announce("restart_announcement", "I restarted.") is False

    assert loop._resumable_speech is resumable
    assert [chunk.text for chunk in playback.chunks] == ["First part."]
    await loop.close()


@pytest.mark.asyncio
async def test_announce_never_replaces_a_live_idle_mention() -> None:
    context = ConversationContextStore()
    playback = ContextProbePlayback(context, block=(("update_1", "chunk_1"),))
    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=InferenceCallProbe(),
        synthesizer=SegmentSynthesizer(),
        playback=playback,
        ledger=DeliveredSpeechLedger(),
    )
    decision = UpdateDecision(
        sequence=1,
        completion=TaskTerminalOutcome(
            task_id="task_report",
            status="completed",
            summary="The report is ready.",
        ),
        kind=UpdateDecisionKind.MENTION_NEXT.value,
        text="The report is ready.",
    )
    authority = loop._bind_update_executor(object())
    operation = loop._begin_update_operation(authority, "update_1")
    mention = asyncio.create_task(
        loop._announce_idle_update(authority, operation, "update_1", decision)
    )
    await asyncio.wait_for(playback.blocked.wait(), timeout=1)

    assert await loop.announce("restart_announcement", "I restarted.") is False

    assert loop.active_turn_id == "update_1"
    assert [chunk.text for chunk in playback.chunks] == ["The report is ready."]
    await loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(mention, timeout=2)


@pytest.mark.asyncio
async def test_a_failure_after_completion_never_flags_the_closed_row() -> None:
    context = ConversationContextStore()

    def observer(kind: str, _data: dict[str, str | int | bool | None]) -> None:
        if kind == "assistant_turn_completed":
            raise asyncio.CancelledError

    loop = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=FixedSegmentsInference("Whole answer."),
        synthesizer=SegmentSynthesizer(),
        playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
        observer=observer,
    )

    with pytest.raises(asyncio.CancelledError):
        await loop.respond("turn_001", Transcript(text="Question?", final=True))

    assert _durable_rows(context) == [
        ("user", "Question?", False),
        ("assistant", "Whole answer.", False),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["error", "cancelled"])
async def test_interruption_authority_rejects_consumer_failure_before_cleanup_revision(
    failure: str,
) -> None:
    class Playback(RecordingPlayback):
        def __init__(self):
            super().__init__()
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def play(self, chunk, *, is_valid):
            self.entered.set()
            await self.release.wait()
            raise RuntimeError("synthetic playback failure")

    playback = Playback()
    speech = StreamingSpeechLoop(
        context=ConversationContextStore(), foreground=ForegroundTurnCoordinator(),
        inference=EagerOneSegmentInference(), synthesizer=SegmentSynthesizer(),
        playback=playback, ledger=DeliveredSpeechLedger(),
    )
    speaking = asyncio.create_task(
        speech.respond("old_speech", Transcript("Synthetic", final=True))
    )
    try:
        await asyncio.wait_for(playback.entered.wait(), 1)
        authority = speech._capture_interruption_authority("old_speech")
        assert authority is not None
        async with speech._lifecycle_lock:
            if failure == "cancelled":
                authority.consumer.cancel()
            else:
                playback.release.set()
            for _ in range(100):
                if authority.consumer.done():
                    break
                await asyncio.sleep(0.001)
            assert authority.consumer.done()
            assert speech._authority_revision == authority.revision
            assert not speech._interruption_settled_naturally(authority)
    finally:
        playback.release.set()
        await asyncio.gather(speaking, return_exceptions=True)
        await speech.close()
