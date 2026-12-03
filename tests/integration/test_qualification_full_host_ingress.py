"""Real full-host consent qualification through HTTP, LiveKit, and SQLite evidence."""

from __future__ import annotations

import asyncio
import json
import math
import os
import socket
import sqlite3
import struct
import sys
import time
import urllib.parse
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import closing, suppress
from pathlib import Path
from typing import Any, Literal, cast

import pytest
from livekit import rtc

from hermes_realtime.conversation import ConversationContextSnapshot
from hermes_realtime.evidence.admission import (
    MAX_CANONICAL_RECORD_BYTES,
    MAX_QUEUE_CANONICAL_BYTES,
    MAX_QUEUE_PHYSICAL_ITEMS,
    MAX_QUEUE_RECORDS,
)
from hermes_realtime.evidence.models import (
    CaptureState,
    ControlError,
    DrainDisposition,
    TerminalReason,
)
from hermes_realtime.host_launcher import build_local_host_launcher
from hermes_realtime.production_observation import (
    CloseResultV1,
    CloseStageObservationV1,
    CloseStageV1,
)
from hermes_realtime.speech import (
    AudioFrame,
    SpeechChunk,
    SpeechPresence,
    Transcript,
    VoiceActivity,
)
from tests.support.ingress_observation import (
    ingress_event_cursor,
    ingress_event_observation,
)
from tests.support.qualification import InProcessQualificationComposition

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(sys.platform != "win32", reason="evidence capture is Windows-only"),
    pytest.mark.skipif(
        os.getenv("HERMES_REALTIME_LIVEKIT_LOCAL") != "1",
        reason="set HERMES_REALTIME_LIVEKIT_LOCAL=1 to run against local LiveKit",
    ),
]


def _available_port() -> int:
    with socket.socket() as candidate:
        candidate.bind(("127.0.0.1", 0))
        return int(candidate.getsockname()[1])


async def _request(
    *, port: int, origin: str, path: str, bearer: str, body: bytes
) -> tuple[int, dict[str, object]]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    headers = [
        f"POST {path} HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        f"Origin: {origin}",
        f"Authorization: Bearer {bearer}",
        f"Content-Length: {len(body)}",
    ]
    if body:
        headers.append("Content-Type: application/json")
    writer.write(("\r\n".join(headers) + "\r\n\r\n").encode() + body)
    await writer.drain()
    response = await asyncio.wait_for(reader.read(), timeout=10)
    writer.close()
    await writer.wait_closed()
    head, payload = response.split(b"\r\n\r\n", 1)
    decoded = json.loads(payload)
    assert type(decoded) is dict
    return int(head.split(b" ", 2)[1]), decoded


async def _events(
    *, port: int, origin: str, token: str, after: int
) -> tuple[int, list[dict[str, object]]]:
    status, payload = await _request(
        port=port,
        origin=origin,
        path="/api/v1/events",
        bearer=token,
        body=json.dumps({"after": after}, separators=(",", ":")).encode(),
    )
    events = payload["events"]
    assert type(events) is list
    assert all(type(event) is dict for event in events)
    return status, events


async def _wait_event(
    *,
    port: int,
    origin: str,
    token: str,
    kind: str,
    after: int = 0,
    timeout: float = 30,
) -> dict[str, object]:
    async with asyncio.timeout(timeout):
        while True:
            status, events = await _events(port=port, origin=origin, token=token, after=after)
            assert status == 200
            for event in events:
                sequence = event["sequence"]
                assert type(sequence) is int
                after = max(after, sequence)
                if event["kind"] == kind:
                    return event
            await asyncio.sleep(0.05)
    raise AssertionError(f"missing event {kind}")


def _pcm() -> bytes:
    return struct.pack("<480h", *([8_000] * 480))


def _speech_pcm() -> bytes:
    """Synthesized speech that survives the codec: 100 ms of a 1 kHz tone at full stimulus level.

    Delivery is confirmed by the first decoded frame above the material threshold. A single
    10 ms DC step, which Opus attenuates, can decode below it and stall confirmation past every
    wait (#183). Every 10 ms frame of this tone peaks far above the threshold.
    """
    return struct.pack(
        "<4800h",
        *(round(8_000 * math.sin(2 * math.pi * 1_000 * index / 48_000)) for index in range(4_800)),
    )


class _Inference:
    def stream(self, snapshot: ConversationContextSnapshot, *, turn_id: str) -> AsyncIterator[str]:
        return self._stream(snapshot, turn_id)

    async def _stream(
        self, snapshot: ConversationContextSnapshot, turn_id: str
    ) -> AsyncIterator[str]:
        del snapshot, turn_id
        yield "Qualification response."

    async def cancel(self, turn_id: str) -> None:
        del turn_id

    async def close(self) -> None:
        return None


class _Synthesizer:
    def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        return self._synthesize(text, turn_id)

    async def _synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        yield SpeechChunk(
            turn_id=turn_id,
            chunk_id=f"chunk-{turn_id}",
            text=text,
            audio=AudioFrame(pcm=_speech_pcm(), sample_rate_hz=48_000, channels=1),
        )

    async def cancel(self, turn_id: str) -> None:
        del turn_id

    async def close(self) -> None:
        return None


class _Transcriber:
    def __init__(self) -> None:
        self._armed = False
        self.finish_calls = 0
        self.finals_returned = 0

    async def push(self, frame: AudioFrame) -> tuple[Transcript, ...]:
        del frame
        if not self._armed:
            return ()
        return (Transcript("microphone evidence", final=False),)

    async def finish_utterance(self) -> Transcript | None:
        self.finish_calls += 1
        if not self._armed:
            return None
        self._armed = False
        self.finals_returned += 1
        return Transcript("microphone evidence turn", final=True)

    async def cancel(self) -> None:
        return None

    async def close(self) -> None:
        return None


_INGRESS_OBSERVATION_PREFIX = "[full-host-ingress] "
_ACCEPTANCE_BOUND_SECONDS = 30.0
_INGRESS_EVENT_FETCH_TIMEOUT_SECONDS = 1.0


def _print_ingress_observation(observation: dict[str, object]) -> None:
    """Emit one bounded, content-free ingress marker line."""

    print(
        _INGRESS_OBSERVATION_PREFIX + json.dumps({**observation, "version": 2}, sort_keys=True),
        flush=True,
    )


def _evidence_observation(database: Path) -> dict[str, object]:
    """Summarise what the writer has durably accepted, without any of its content.

    Call it only after the host has closed.  The evidence store has one owner that
    never waits for a lock, so a reader while the host runs can fault its writer.
    The event kinds present bound the milestone reached, and the accepted sources say
    whether a missing final is the typed one, the microphone one, or both.

    Only kinds, counts and the ``typed``/``microphone`` category are reported. Transcript
    text, identities and paths stay in the database.
    """
    with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as connection:
        milestones = {
            str(kind): int(count)
            for kind, count in connection.execute(
                "SELECT event_kind, COUNT(*) FROM evidence_events GROUP BY event_kind"
            ).fetchall()
        }
        finals = connection.execute(
            "SELECT canonical_payload FROM evidence_events "
            "WHERE event_kind = 'user_final_accepted'"
        ).fetchall()
    return {
        "version": 1,
        "milestones": dict(sorted(milestones.items())),
        "accepted_sources": sorted(json.loads(row[0])["source"] for row in finals),
    }


async def _best_effort_ingress_event_observation(
    *, port: int, origin: str, token: str, after: int
) -> dict[str, object]:
    """Read one bounded public event window without changing the primary qualification result."""

    try:
        status, events = await asyncio.wait_for(
            _events(port=port, origin=origin, token=token, after=after),
            timeout=_INGRESS_EVENT_FETCH_TIMEOUT_SECONDS,
        )
    except Exception:
        return {"available": False}
    if status != 200:
        return {"available": False}
    return ingress_event_observation(events, after=after)


class _Vad:
    required_pre_roll_frames = 0

    def __init__(self, transcriber: _Transcriber) -> None:
        self._transcriber = transcriber
        self._calls = 0

    def process(self, frame: AudioFrame) -> VoiceActivity:
        del frame
        if not self._transcriber._armed:
            self._calls = 0
            return VoiceActivity.SILENCE
        self._calls += 1
        return VoiceActivity.SPEECH_STARTED if self._calls == 1 else VoiceActivity.SPEECH_ENDED


class _Presence:
    def classify(self, frames: tuple[AudioFrame, ...]) -> SpeechPresence:
        assert frames
        return SpeechPresence.CONFIRMED_SPEECH

    async def close(self) -> None:
        return None


async def _connect_and_activate(
    *, port: int, launch_url: str, room: rtc.Room
) -> tuple[str, str, rtc.AudioSource]:
    parsed = urllib.parse.urlsplit(launch_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    bootstrap = urllib.parse.parse_qs(parsed.fragment)["bootstrap"][0]
    status, credential = await _request(
        port=port, origin=origin, path="/api/v1/bootstrap", bearer=bootstrap, body=b""
    )
    assert status == 200
    token = credential["token"]
    assert type(token) is str
    await room.connect(str(credential["url"]), token)
    source = rtc.AudioSource(48_000, 1)
    track = rtc.LocalAudioTrack.create_audio_track("microphone-1", source)
    await room.local_participant.publish_track(
        track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )
    status, payload = await _request(
        port=port, origin=origin, path="/api/v1/media", bearer=token, body=b'{"mediaIncarnation":1}'
    )
    assert status == 202 and payload == {"mediaIncarnation": 1, "version": 1}
    return origin, token, source


@pytest.mark.parametrize("capture", [False, True], ids=["disabled", "capture-enabled-unconsented"])
async def test_full_host_typed_ingress_is_identical_without_consent(
    tmp_path: Path, capture: bool
) -> None:
    """Both no-capture and unconsented capture route typed ingress but persist no raw evidence."""
    suffix, port = uuid.uuid4().hex[:10], _available_port()
    database_root = tmp_path / suffix
    database_root.mkdir()
    database = database_root / "capture-v1.sqlite3"
    composition = InProcessQualificationComposition()
    transcriber = _Transcriber()
    registration = composition.compose_full_host(
        lambda: build_local_host_launcher(
            hermes_api_bearer=None,
            browser_port=port,
            room_name=f"qualification-{suffix}",
            worker_identity=f"worker_{suffix}",
            evidence_capture=capture,
            evidence_database=database if capture else None,
        ),
        inference_factory=_Inference,
        speech_presence_factory=_Presence,
        synthesizer_factory=_Synthesizer,
        transcriber_factory=lambda: transcriber,
        vad_factory=lambda: _Vad(transcriber),
        identity_factory=lambda: f"verifier_{suffix}",
    )
    running: object | None = None
    room = rtc.Room()
    try:
        running = await composition.start_host(registration)
        origin, token, _source = await _connect_and_activate(
            port=port, launch_url=running.url, room=room
        )
        status, payload = await _request(
            port=port,
            origin=origin,
            path="/api/v1/input",
            bearer=token,
            body=b'{"sequence":1,"text":"typed unconsented turn"}',
        )
        assert status == 202 and payload == {"sequence": 1, "version": 1}
        final = await _wait_event(port=port, origin=origin, token=token, kind="transcript_final")
        assert final["data"] == {"role": "user", "text": "typed unconsented turn"}
        if capture:
            # Capture is intentionally inert until the public consent arm commits.
            assert not database.exists()
    finally:
        await room.disconnect()
        if running is not None:
            await composition.close_host(running)  # type: ignore[arg-type]
    assert composition.trace.status().trace_complete


async def test_full_host_consented_typed_and_livekit_pcm_ingress_are_durable(
    tmp_path: Path,
) -> None:
    suffix, port = uuid.uuid4().hex[:10], _available_port()
    database_root = tmp_path / suffix
    database_root.mkdir()
    database = database_root / "capture-v1.sqlite3"
    composition = InProcessQualificationComposition()
    transcriber = _Transcriber()
    registration = composition.compose_full_host(
        lambda: build_local_host_launcher(
            hermes_api_bearer=None,
            browser_port=port,
            room_name=f"qualification-{suffix}",
            worker_identity=f"worker_{suffix}",
            evidence_capture=True,
            evidence_database=database,
        ),
        inference_factory=_Inference,
        speech_presence_factory=_Presence,
        synthesizer_factory=_Synthesizer,
        transcriber_factory=lambda: transcriber,
        vad_factory=lambda: _Vad(transcriber),
        identity_factory=lambda: f"verifier_{suffix}",
    )
    room = rtc.Room()
    running: object | None = None
    try:
        running = await composition.start_host(registration)
        origin, token, source = await _connect_and_activate(
            port=port, launch_url=running.url, room=room
        )
        capture = await _wait_event(port=port, origin=origin, token=token, kind="capture_status")
        capture_data = capture["data"]
        assert type(capture_data) is dict and capture_data["captureState"] == "idle"
        await _consent_capture(port=port, origin=origin, token=token)
        status, _ = await _request(
            port=port,
            origin=origin,
            path="/api/v1/input",
            bearer=token,
            body=b'{"sequence":1,"text":"typed evidence turn"}',
        )
        assert status == 202
        typed_completed = await _wait_event(
            port=port, origin=origin, token=token, kind="assistant_turn_completed"
        )
        typed_completed_sequence = typed_completed["sequence"]
        assert type(typed_completed_sequence) is int
        voice_ready = await _wait_event(
            port=port, origin=origin, token=token, kind="voice_input_ready"
        )
        voice_ready_sequence = voice_ready["sequence"]
        assert type(voice_ready_sequence) is int
        event_cursor = ingress_event_cursor(typed_completed_sequence, voice_ready_sequence)
        transcriber._armed = True
        frame = rtc.AudioFrame(
            data=_pcm(), sample_rate=48_000, num_channels=1, samples_per_channel=480
        )
        for _ in range(100):
            await source.capture_frame(frame)
        async with asyncio.timeout(10):
            while transcriber._armed:
                await asyncio.sleep(0.05)
        # The host owns the evidence store until close.  Any reader here takes a
        # shared lock that the sole writer's commit cannot wait for (busy_timeout
        # 0), which latches a sqlite_fault, so observe the microphone turn on the
        # public event stream instead.
        microphone_turn_completed = False
        try:
            await _wait_event(
                port=port,
                origin=origin,
                token=token,
                kind="assistant_turn_completed",
                after=event_cursor,
                timeout=_ACCEPTANCE_BOUND_SECONDS,
            )
            microphone_turn_completed = True
        except TimeoutError:
            pass
        finally:
            # Record what is known at the guard now, so a later cleanup failure
            # cannot lose it.
            _print_ingress_observation(
                {
                    "phase": "wait",
                    "bound_seconds": _ACCEPTANCE_BOUND_SECONDS,
                    "microphone_turn_completed": microphone_turn_completed,
                    "public_event_window": await _best_effort_ingress_event_observation(
                        port=port,
                        origin=origin,
                        token=token,
                        after=event_cursor,
                    ),
                    "transcriber": {
                        "finals_returned": transcriber.finals_returned,
                        "finish_calls": transcriber.finish_calls,
                    },
                }
            )
    finally:
        await room.disconnect()
        if running is not None:
            await composition.close_host(running)  # type: ignore[arg-type]
    assert composition.trace.status().trace_complete
    # Close drained every admitted record and released the store; only now may the
    # test read it to prove both finals durable.
    observation = _evidence_observation(database)
    _print_ingress_observation({**observation, "phase": "post_close"})
    assert microphone_turn_completed
    assert set(cast(list[str], observation["accepted_sources"])) == {"typed", "microphone"}


class _FaultAtWriterCompletionTransport:
    """Fault only at the real writer's owned terminal completion boundary."""

    def __init__(self, delegate: object) -> None:
        self._delegate = delegate
        self.drain_calls = 0

    def __getattr__(self, name: str) -> object:
        return getattr(self._delegate, name)

    def drain_and_close(self, _command: object) -> DrainDisposition:
        self.drain_calls += 1
        return DrainDisposition.WRITER_FAULT


class _BlockFirstWriterRecordTransport:
    """Hold every real ordinary writer completion until the qualification releases it."""

    def __init__(self, delegate: object) -> None:
        from threading import Event

        self._delegate = delegate
        self.entered = Event()
        self.release = Event()
        self._blocked = False

    def __getattr__(self, name: str) -> object:
        return getattr(self._delegate, name)

    def append_record(self, item: object) -> object:
        self._blocked = True
        self.entered.set()
        assert self.release.wait(timeout=60.0), "writer block was not released"
        return cast(Any, self._delegate).append_record(item)


async def _run_non_mutation_arm(
    *,
    tmp_path: Path,
    capture: bool,
    consent: bool,
    writer_fault: bool,
    writer_block: bool = False,
    livekit_url: str = "ws://127.0.0.1:7880",
    typed_stimulus: str = "paired typed stimulus",
    synthesizer_factory: Callable[[], Any] = _Synthesizer,
    close_driver: Callable[[Any, Any], Awaitable[None]] | None = None,
    observe: Callable[[tuple[object, ...], tuple[object, ...], bool, ConsentPathV1], None]
    | None = None,
    failure_observer: Callable[[str, BaseException], None] | None = None,
) -> tuple[object, ...]:
    """Run one real host/browser/LiveKit flow with fixed typed and PCM stimuli."""

    suffix, port = uuid.uuid4().hex[:10], _available_port()
    database = tmp_path / suffix / "capture-v1.sqlite3"
    database.parent.mkdir()
    composition = InProcessQualificationComposition()
    transcriber = _Transcriber()
    fault_transports: list[_FaultAtWriterCompletionTransport] = []
    block_transports: list[_BlockFirstWriterRecordTransport] = []

    def writer_factory(runtime: object) -> object:
        delegate = cast(Any, runtime).create_sqlite_transport()
        if writer_fault:
            fault_transport = _FaultAtWriterCompletionTransport(delegate)
            fault_transports.append(fault_transport)
            return fault_transport
        if writer_block:
            block_transport = _BlockFirstWriterRecordTransport(delegate)
            block_transports.append(block_transport)
            return block_transport
        return delegate

    registration = composition.compose_full_host(
        lambda: build_local_host_launcher(
            hermes_api_bearer=None,
            livekit_url=livekit_url,
            browser_port=port,
            room_name=f"qualification-{suffix}",
            worker_identity=f"worker_{suffix}",
            evidence_capture=capture,
            evidence_database=database if capture else None,
        ),
        inference_factory=_Inference,
        speech_presence_factory=_Presence,
        synthesizer_factory=synthesizer_factory,
        transcriber_factory=lambda: transcriber,
        vad_factory=lambda: _Vad(transcriber),
        identity_factory=lambda: f"verifier_{suffix}",
        writer_transport_factory=writer_factory if writer_fault or writer_block else None,
    )
    room = rtc.Room()
    running: object | None = None
    consent_path: ConsentPathV1 = "not_requested"
    phase = "start_host"
    try:
        running = await composition.start_host(registration)
        phase = "connect_activate"
        origin, token, source = await _connect_and_activate(
            port=port, launch_url=running.url, room=room
        )
        if consent:
            phase = "consent_capture"
            _, consent_path = await _consent_capture(port=port, origin=origin, token=token)
        phase = "typed_input"
        status, result = await _request(
            port=port,
            origin=origin,
            path="/api/v1/input",
            bearer=token,
            body=json.dumps(
                {"sequence": 1, "text": typed_stimulus}, separators=(",", ":")
            ).encode(),
        )
        assert status == 202 and result == {"sequence": 1, "version": 1}
        if writer_block:
            assert len(block_transports) == 1
            assert await asyncio.wait_for(
                asyncio.to_thread(block_transports[0].entered.wait), timeout=5.0
            )
        phase = "typed_completion"
        typed_completed = await _wait_event(
            port=port, origin=origin, token=token, kind="assistant_turn_completed"
        )
        typed_sequence = typed_completed["sequence"]
        assert type(typed_sequence) is int
        phase = "voice_ready"
        voice_ready = await _wait_event(
            port=port,
            origin=origin,
            token=token,
            kind="voice_input_ready",
            after=typed_sequence,
        )
        transcriber._armed = True
        phase = "pcm_publication"
        frame = rtc.AudioFrame(
            data=_pcm(), sample_rate=48_000, num_channels=1, samples_per_channel=480
        )
        for _ in range(100):
            await source.capture_frame(frame)
        voice_ready_sequence = voice_ready["sequence"]
        assert type(voice_ready_sequence) is int
        phase = "voice_completion"
        await _wait_event(
            port=port,
            origin=origin,
            token=token,
            kind="assistant_turn_completed",
            after=voice_ready_sequence,
        )
    except BaseException as error:
        if failure_observer is not None:
            with suppress(BaseException):
                failure_observer(phase, error)
        raise
    finally:
        for transport in block_transports:
            transport.release.set()
        await room.disconnect()
        if running is not None:
            if close_driver is not None:
                await close_driver(composition, running)
            elif writer_fault:
                with pytest.raises(
                    RuntimeError,
                    match="evidence drain did not reach terminal stopped state",
                ):
                    await composition.close_host(running)  # type: ignore[arg-type]
            else:
                await composition.close_host(running)  # type: ignore[arg-type]
    assert composition.trace.status().trace_complete
    if writer_fault:
        assert len(fault_transports) == 1
        assert fault_transports[0].drain_calls == 1
    if writer_block:
        assert len(block_transports) == 1
        assert block_transports[0].entered.is_set()
        assert block_transports[0].release.is_set()
    if observe is not None:
        assert running is not None
        observations = composition.production_observations(running)  # type: ignore[arg-type]
        assert observations.status().trace_complete
        observe(
            composition.trace.records(),
            observations.records(),
            composition.trace.status().trace_complete and observations.status().trace_complete,
            consent_path,
        )
    return composition.trace.records()


async def test_full_host_capture_arms_do_not_mutate_paired_typed_or_pcm_conversation(
    tmp_path: Path,
) -> None:
    """Capture state and a real writer completion fault cannot change the conversation host."""

    disabled = await _run_non_mutation_arm(
        tmp_path=tmp_path, capture=False, consent=False, writer_fault=False
    )
    unconsented = await _run_non_mutation_arm(
        tmp_path=tmp_path, capture=True, consent=False, writer_fault=False
    )
    consented = await _run_non_mutation_arm(
        tmp_path=tmp_path, capture=True, consent=True, writer_fault=False
    )
    writer_blocked = await _run_non_mutation_arm(
        tmp_path=tmp_path, capture=True, consent=True, writer_fault=False, writer_block=True
    )
    writer_faulted = await _run_non_mutation_arm(
        tmp_path=tmp_path, capture=True, consent=True, writer_fault=True
    )

    # These raw owner records are the production-authored comparison boundary:
    # adapter snapshots, generation, confirmed transport, cancellation/cleanup,
    # and the host return. Browser capture status and SQLite contents stay out.
    assert unconsented == disabled
    assert consented == disabled
    assert writer_blocked == disabled
    # The terminal host outcome cannot be normalized away: the production fault
    # contract currently propagates the failed DRAIN_AND_STOP as host failure.
    assert writer_faulted[:-1] == disabled[:-1]
    assert cast(Any, writer_faulted[-1]).outcome.value == "failed"
    assert cast(Any, disabled[-1]).outcome.value == "returned"


class _ResponseCheckpointInference:
    """Pass host preflight, then hold the submitted response before any output."""

    def __init__(self) -> None:
        self.response_entered = asyncio.Event()
        self.release = asyncio.Event()

    def stream(self, snapshot: ConversationContextSnapshot, *, turn_id: str) -> AsyncIterator[str]:
        return self._stream(snapshot, turn_id)

    async def _stream(
        self, snapshot: ConversationContextSnapshot, turn_id: str
    ) -> AsyncIterator[str]:
        del snapshot
        if turn_id == "turn_preflight":
            yield "Ready."
            return
        self.response_entered.set()
        await self.release.wait()
        yield "This response must never be generated."

    async def cancel(self, turn_id: str) -> None:
        del turn_id

    async def close(self) -> None:
        return None


_EVIDENCE_ONLY_CLOSE_STAGES = frozenset(
    {
        # Present only when consent settled after its control timeout.
        CloseStageV1.CONSENT_SETTLEMENT,
        CloseStageV1.WRITER_DRAIN,
        CloseStageV1.WRITER_STOP,
        CloseStageV1.TRANSPORT_CLOSE,
        CloseStageV1.EVIDENCE_RUNTIME,
        CloseStageV1.RETENTION_CANCELLATION,
    }
)


def _normalized_production_records(
    records: tuple[object, ...],
    *,
    remove_evidence_only: bool,
) -> tuple[object, ...]:
    close_records = tuple(record for record in records if type(record) is CloseStageObservationV1)
    if not remove_evidence_only:
        return close_records
    return tuple(
        record
        for record in close_records
        if not (
            type(record) is CloseStageObservationV1 and record.stage in _EVIDENCE_ONLY_CLOSE_STAGES
        )
    )


def _qualification_fact(record: object) -> tuple[str, object]:
    value = cast(Any, record)
    return (
        value.kind.value,
        getattr(record, "reason", getattr(record, "succeeded", getattr(record, "outcome", None))),
    )


async def _run_active_response_host_shutdown_arm(
    *,
    tmp_path: Path,
    capture: bool,
    consent: bool,
    livekit_url: str = "ws://127.0.0.1:7880",
    observe: Callable[[tuple[object, ...], tuple[object, ...], bool, ConsentPathV1], None]
    | None = None,
) -> tuple[tuple[object, ...], tuple[object, ...], Path, ConsentPathV1]:
    suffix, port = uuid.uuid4().hex[:10], _available_port()
    database = tmp_path / suffix / "capture-v1.sqlite3"
    database.parent.mkdir()
    composition = InProcessQualificationComposition()
    transcriber = _Transcriber()
    checkpoints: list[_ResponseCheckpointInference] = []

    def inference_factory() -> _ResponseCheckpointInference:
        checkpoint = _ResponseCheckpointInference()
        checkpoints.append(checkpoint)
        return checkpoint

    registration = composition.compose_full_host(
        lambda: build_local_host_launcher(
            hermes_api_bearer=None,
            livekit_url=livekit_url,
            browser_port=port,
            room_name=f"qualification-{suffix}",
            worker_identity=f"worker_{suffix}",
            evidence_capture=capture,
            evidence_database=database if capture else None,
        ),
        inference_factory=inference_factory,
        speech_presence_factory=_Presence,
        synthesizer_factory=_Synthesizer,
        transcriber_factory=lambda: transcriber,
        vad_factory=lambda: _Vad(transcriber),
        identity_factory=lambda: f"verifier_{suffix}",
    )
    room = rtc.Room()
    running: object | None = None
    closed = False
    consent_path: ConsentPathV1 = "not_requested"
    try:
        running = await composition.start_host(registration)
        origin, token, _source = await _connect_and_activate(
            port=port, launch_url=running.url, room=room
        )
        if consent:
            _, consent_path = await _consent_capture(port=port, origin=origin, token=token)
        status, result = await _request(
            port=port,
            origin=origin,
            path="/api/v1/input",
            bearer=token,
            body=b'{"sequence":1,"text":"paired host shutdown stimulus"}',
        )
        assert status == 202 and result == {"sequence": 1, "version": 1}
        assert len(checkpoints) == 1
        await asyncio.wait_for(checkpoints[0].response_entered.wait(), timeout=10.0)

        await composition.close_host(running)  # type: ignore[arg-type]
        closed = True
        observations = composition.production_observations(running)  # type: ignore[arg-type]
        assert observations.status().trace_complete
        assert composition.trace.status().trace_complete
        if observe is not None:
            observe(
                composition.trace.records(),
                observations.records(),
                composition.trace.status().trace_complete and observations.status().trace_complete,
                consent_path,
            )
        return composition.trace.records(), observations.records(), database, consent_path
    finally:
        for checkpoint in checkpoints:
            checkpoint.release.set()
        await room.disconnect()
        if running is not None and not closed:
            await composition.close_host(running)  # type: ignore[arg-type]


async def test_full_host_active_response_host_shutdown_is_capture_equivalent(
    tmp_path: Path,
) -> None:
    """Public host close cancels an active response identically across capture arms."""

    disabled = await _run_active_response_host_shutdown_arm(
        tmp_path=tmp_path, capture=False, consent=False
    )
    unconsented = await _run_active_response_host_shutdown_arm(
        tmp_path=tmp_path, capture=True, consent=False
    )
    consented = await _run_active_response_host_shutdown_arm(
        tmp_path=tmp_path, capture=True, consent=True
    )

    disabled_raw, disabled_metadata, disabled_database, disabled_path = disabled
    unconsented_raw, unconsented_metadata, unconsented_database, unconsented_path = unconsented
    consented_raw, consented_metadata, consented_database, consented_path = consented
    assert disabled_path == unconsented_path == "not_requested"
    assert not disabled_database.exists()
    assert not unconsented_database.exists()
    assert disabled_raw == unconsented_raw == consented_raw
    raw_facts = [_qualification_fact(record) for record in disabled_raw]
    assert raw_facts.count(("cancellation", TerminalReason.HOST_SHUTDOWN)) == 1
    assert raw_facts.count(("foreground_cleanup", True)) == 1
    assert raw_facts.count(("host_return", "returned")) == 1
    assert not any(
        cast(Any, record).kind.value in {"generated_text", "transport_confirmed_chunk"}
        for record in disabled_raw
    )

    disabled_close = _normalized_production_records(disabled_metadata, remove_evidence_only=False)
    assert (
        _normalized_production_records(unconsented_metadata, remove_evidence_only=True)
        == disabled_close
    )
    assert (
        _normalized_production_records(consented_metadata, remove_evidence_only=True)
        == disabled_close
    )
    for metadata in (disabled_metadata, unconsented_metadata, consented_metadata):
        close_records = _normalized_production_records(metadata, remove_evidence_only=False)
        assert close_records
        assert all(
            cast(CloseStageObservationV1, record).result is CloseResultV1.SUCCEEDED
            for record in close_records
        )
        assert (
            close_records.count(
                CloseStageObservationV1(CloseStageV1.LAUNCHER, CloseResultV1.SUCCEEDED)
            )
            == 1
        )
        close_stages = [
            record.stage for record in metadata if type(record) is CloseStageObservationV1
        ]
        browser_ingress_close = close_stages.index(CloseStageV1.BROWSER_CLIENT)
        assert browser_ingress_close < close_stages.index(CloseStageV1.FOREGROUND_CLOSE)
        if CloseStageV1.HOST_WORK in close_stages:
            assert browser_ingress_close < close_stages.index(CloseStageV1.HOST_WORK)
            assert close_stages.index(CloseStageV1.HOST_WORK) < close_stages.index(
                CloseStageV1.SPEECH_LOOP
            )
        else:
            assert browser_ingress_close < close_stages.index(CloseStageV1.SPEECH_LOOP)
    from scripts.deterministic_equivalence import _expected_close

    consented_close = [
        {"stage": record.stage.value, "result": record.result.value}
        for record in consented_metadata
        if type(record) is CloseStageObservationV1
    ]
    # The one expected-close mechanism, keyed by the consent path the driver observed.
    assert consented_close == _expected_close("shutdown_consented", consent=consented_path)
    assert (
        _normalized_production_records(consented_metadata, remove_evidence_only=True)
        == disabled_metadata
    )
    assert consented_database.exists()


class _CapacityInference:
    """Emit separate valid generated segments until ordinary credits saturate."""

    @staticmethod
    def segment(index: int) -> str:
        return f"capacity generated segment {index}."

    def stream(self, snapshot: ConversationContextSnapshot, *, turn_id: str) -> AsyncIterator[str]:
        return self._stream(snapshot, turn_id)

    async def _stream(
        self, snapshot: ConversationContextSnapshot, turn_id: str
    ) -> AsyncIterator[str]:
        del snapshot
        if turn_id == "turn_preflight":
            yield "Ready."
            return
        for index in range(80):
            yield self.segment(index)

    async def cancel(self, turn_id: str) -> None:
        del turn_id

    async def close(self) -> None:
        return None


class _CapacitySynthesizer:
    def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        return self._synthesize(text, turn_id)

    async def _synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        if turn_id == "turn_tts_preflight":
            yield SpeechChunk(
                turn_id=turn_id,
                chunk_id="capacity-preflight",
                text=text,
                audio=AudioFrame(pcm=_speech_pcm(), sample_rate_hz=48_000, channels=1),
            )
            return
        del text, turn_id
        if False:
            yield cast(SpeechChunk, None)

    async def cancel(self, turn_id: str) -> None:
        del turn_id

    async def close(self) -> None:
        return None


class _BlockRevokeAndDrainTransport:
    """Block only real writer control commits, never controller or queue behavior."""

    def __init__(self, delegate: object) -> None:
        from threading import Event

        self._delegate = delegate
        self.revoke_entered = Event()
        self.revoke_release = Event()
        self.drain_entered = Event()
        self.drain_release = Event()
        self.revoke_calls = 0
        self.drain_calls = 0

    def __getattr__(self, name: str) -> object:
        return getattr(self._delegate, name)

    def commit_revoke_request(self, command: object) -> object:
        self.revoke_calls += 1
        self.revoke_entered.set()
        assert self.revoke_release.wait(timeout=10.0), "revoke commit block was not released"
        return cast(Any, self._delegate).commit_revoke_request(command)

    def drain_and_close(self, command: object) -> object:
        self.drain_calls += 1
        self.drain_entered.set()
        assert self.drain_release.wait(timeout=10.0), "drain block was not released"
        return cast(Any, self._delegate).drain_and_close(command)


# Bounds a hung SQLite daemon, not latency.  Past its two-second control bound
# the host answers consent 503 control_timeout and its retained activation
# settles later.  Hosted Windows runners have stalled one first store create for
# seconds (#73), so the drivers wait for that settlement, as the real-daemon
# tests do since #196.  The bound itself stays covered deterministically.
_CONSENT_SETTLEMENT_HANG_BOUND_SECONDS = 30.0
# What the driver observed; the packaged validators derive the expected close from it.
# Never null: archived workers frame rows as canonical JSON, which forbids null.
ConsentPathV1 = Literal["not_requested", "activated", "settled_after_timeout"]
_CONSENT_ACTIVATED = {"captureState": "active", "result": "consent_activated", "sequence": 1}
_CONSENT_CONTROL_TIMEOUT = {"captureState": "idle", "error": "control_timeout", "sequence": 1}
_CONSENT_ERRORS = frozenset({error.value for error in ControlError} | {"request_rejected"})
_CAPTURE_STATES = frozenset(state.value for state in CaptureState)


def _is_consent_answer(
    status: int, result: dict[str, object], expected_status: int, expected: dict[str, object]
) -> bool:
    """Match one exact consent answer; a boolean sequence must not pass as one."""

    return (
        status == expected_status
        and type(result.get("sequence")) is int
        and result == expected
    )


def _bounded_enum(value: object, allowed: frozenset[str]) -> str:
    """Name a public enum value for a diagnostic without echoing any other content."""

    if value is None:
        return "absent"
    return value if type(value) is str and value in allowed else "unrecognized"


async def _consent_capture(
    *, port: int, origin: str, token: str
) -> tuple[bytes, ConsentPathV1]:
    """Activate capture at sequence one, settling a lawful control timeout.

    Returns the exact request bytes dispatched, so a caller can commit to them,
    and the consent path this driver observed: ``activated`` for a 200, or
    ``settled_after_timeout`` for a 503 control_timeout that later settled.
    Each failure raises from its own line: the archived qualification workers
    report only the failure kind and source line, never the message.
    """

    capture = await _wait_event(port=port, origin=origin, token=token, kind="capture_status")
    data = capture["data"]
    cursor = capture["sequence"]
    assert type(data) is dict and type(cursor) is int
    body = json.dumps(
        {
            "sequence": 1,
            "accepted": True,
            "consentVersion": "realtime-evidence-consent-v1",
            "disclosureDigest": data["disclosureDigest"],
            "retentionHours": 24,
            "sources": {"microphone": True, "typed": True},
        },
        separators=(",", ":"),
    ).encode()
    path = "/api/v1/evidence-consent"
    status, result = await _request(port=port, origin=origin, path=path, bearer=token, body=body)
    if _is_consent_answer(status, result, 200, _CONSENT_ACTIVATED):
        return body, "activated"
    if not _is_consent_answer(status, result, 503, _CONSENT_CONTROL_TIMEOUT):
        error = _bounded_enum(result.get("error"), _CONSENT_ERRORS)
        raise AssertionError(f"consent answered HTTP {status} with error {error}")
    bound = _CONSENT_SETTLEMENT_HANG_BOUND_SECONDS
    async with asyncio.timeout(bound):
        while True:
            settled = await _wait_event(
                port=port,
                origin=origin,
                token=token,
                kind="capture_status",
                after=cursor,
                timeout=bound,
            )
            settled_data, cursor = settled["data"], settled["sequence"]
            assert type(settled_data) is dict and type(cursor) is int
            state = settled_data["captureState"]
            if state == "active":
                break
            if state != "idle":
                state = _bounded_enum(state, _CAPTURE_STATES)
                raise AssertionError(f"consent settlement published capture state {state}")
        # The published status precedes the session recording the settled result,
        # so replay the identical request until it returns that recorded result.
        while True:
            status, result = await _request(
                port=port, origin=origin, path=path, bearer=token, body=body
            )
            if _is_consent_answer(status, result, 200, _CONSENT_ACTIVATED):
                return body, "settled_after_timeout"
            if not _is_consent_answer(status, result, 503, _CONSENT_CONTROL_TIMEOUT):
                error = _bounded_enum(result.get("error"), _CONSENT_ERRORS)
                raise AssertionError(f"consent retry answered HTTP {status} with error {error}")
            await asyncio.sleep(0.05)


def _capacity_vector(
    observations: tuple[object, ...],
) -> list[tuple[str, str, int, int, int, bool]]:
    return [
        (
            value.kind,
            value.rejection_source,
            value.queue_record_count,
            value.queue_canonical_bytes,
            value.queue_physical_count,
            value.all_capacity_released,
        )
        for value in cast(list[Any], list(observations))
    ]


async def test_full_host_capacity_saturation_reports_record_binding_and_release(
    tmp_path: Path,
) -> None:
    """A real batched turn reaches 64 records before physical or aggregate-byte capacity."""

    suffix, port = uuid.uuid4().hex[:10], _available_port()
    database = tmp_path / suffix / "capture-v1.sqlite3"
    database.parent.mkdir()
    composition, transports = InProcessQualificationComposition(), []
    transcriber = _Transcriber()

    def writer_factory(runtime: object) -> object:
        transport = _BlockFirstWriterRecordTransport(cast(Any, runtime).create_sqlite_transport())
        transports.append(transport)
        return transport

    registration = composition.compose_full_host(
        lambda: build_local_host_launcher(
            hermes_api_bearer=None,
            browser_port=port,
            room_name=f"qualification-{suffix}",
            worker_identity=f"worker_{suffix}",
            evidence_capture=True,
            evidence_database=database,
        ),
        inference_factory=_CapacityInference,
        speech_presence_factory=_Presence,
        synthesizer_factory=_CapacitySynthesizer,
        transcriber_factory=lambda: transcriber,
        vad_factory=lambda: _Vad(transcriber),
        identity_factory=lambda: f"verifier_{suffix}",
        writer_transport_factory=writer_factory,
    )
    room, running = rtc.Room(), None
    try:
        running = await composition.start_host(registration)
        origin, token, _source = await _connect_and_activate(
            port=port, launch_url=running.url, room=room
        )
        await _consent_capture(port=port, origin=origin, token=token)
        status, _ = await _request(
            port=port,
            origin=origin,
            path="/api/v1/input",
            bearer=token,
            body=b'{"sequence":1,"text":"capacity typed turn"}',
        )
        assert status == 202
        assert len(transports) == 1
        assert await asyncio.wait_for(asyncio.to_thread(transports[0].entered.wait), timeout=5)
        await asyncio.sleep(2)
        vector = _capacity_vector(composition.capacity_observations(running))
        admitted = [item for item in vector if item[0] == "ordinary_admitted"]
        rejected = [item for item in vector if item[0] == "ordinary_rejected"]
        assert rejected, vector
        assert admitted
        assert admitted[0][2:5:2] == (7, 2)
        assert [(item[2], item[4]) for item in admitted[1:]] == [
            (7 + index, 2 + index) for index in range(1, 58)
        ]
        assert MAX_QUEUE_RECORDS * MAX_CANONICAL_RECORD_BYTES == MAX_QUEUE_CANONICAL_BYTES
        # The uncoalesced fixture occupied 193,497 canonical bytes. Joining segments
        # 0 and 1 preserves the record count, admitting segment 57 plus one join space.
        # Derive that delta from fixture text, never from the observed byte counter.
        extra_segment_index = MAX_QUEUE_RECORDS - 7
        expected_canonical_bytes = 193_497 + len(
            (" " + _CapacityInference.segment(extra_segment_index)).encode("utf-8")
        )
        capacity_evidence = {
            "ordinaryRecordCount": admitted[-1][2],
            "ordinaryCanonicalBytes": admitted[-1][3],
            "ordinaryPhysicalItems": admitted[-1][4],
            "aggregateByteSaturation": "unreachable under the frozen valid-record schema",
            "physicalItemSaturation": (
                "unreachable before record capacity under the frozen production batched trace"
            ),
        }
        assert capacity_evidence == {
            "ordinaryRecordCount": MAX_QUEUE_RECORDS,
            "ordinaryCanonicalBytes": expected_canonical_bytes,
            "ordinaryPhysicalItems": 59,
            "aggregateByteSaturation": "unreachable under the frozen valid-record schema",
            "physicalItemSaturation": (
                "unreachable before record capacity under the frozen production batched trace"
            ),
        }
        assert admitted[-1][3] == expected_canonical_bytes
        assert admitted[-1][3] < 2 * 1024 * 1024
        assert admitted[-1][4] < MAX_QUEUE_PHYSICAL_ITEMS
        assert all(
            item == (
                "ordinary_rejected", "record_capacity", 64, expected_canonical_bytes, 59, False,
            )
            for item in rejected
        )
        transports[0].release.set()
        await _wait_event(port=port, origin=origin, token=token, kind="assistant_turn_completed")
        async with asyncio.timeout(20):
            while (
                sum(
                    item[0] == "ordinary_completed"
                    for item in _capacity_vector(composition.capacity_observations(running))
                )
                < 59
            ):
                await asyncio.sleep(0.05)
        await composition.close_host(running)
        final_vector = _capacity_vector(composition.capacity_observations(running))
        assert final_vector[-1] == ("drain_terminal", "none", 0, 0, 0, True)
    finally:
        for transport in transports:
            transport.release.set()
        await room.disconnect()
        if running is not None and not running._closed:
            await composition.close_host(running)
    assert composition.trace.status().trace_complete


async def test_full_host_http_revoke_duplicate_coalesces_without_admission_retry(
    tmp_path: Path,
) -> None:
    """An in-flight duplicate HTTP revoke shares its owner operation and commits once."""

    suffix, port = uuid.uuid4().hex[:10], _available_port()
    database = tmp_path / suffix / "capture-v1.sqlite3"
    database.parent.mkdir()
    composition, transports = InProcessQualificationComposition(), []
    transcriber = _Transcriber()

    def writer_factory(runtime: object) -> object:
        transport = _BlockRevokeAndDrainTransport(cast(Any, runtime).create_sqlite_transport())
        transports.append(transport)
        return transport

    registration = composition.compose_full_host(
        lambda: build_local_host_launcher(
            hermes_api_bearer=None,
            browser_port=port,
            room_name=f"qualification-{suffix}",
            worker_identity=f"worker_{suffix}",
            evidence_capture=True,
            evidence_database=database,
        ),
        inference_factory=_Inference,
        speech_presence_factory=_Presence,
        synthesizer_factory=_CapacitySynthesizer,
        transcriber_factory=lambda: transcriber,
        vad_factory=lambda: _Vad(transcriber),
        identity_factory=lambda: f"verifier_{suffix}",
        writer_transport_factory=writer_factory,
    )
    room, running = rtc.Room(), None
    try:
        running = await composition.start_host(registration)
        origin, token, _source = await _connect_and_activate(
            port=port, launch_url=running.url, room=room
        )
        await _consent_capture(port=port, origin=origin, token=token)
        first = asyncio.create_task(
            _request(
                port=port,
                origin=origin,
                path="/api/v1/evidence-revoke",
                bearer=token,
                body=b'{"sequence":2}',
            )
        )
        assert await asyncio.wait_for(
            asyncio.to_thread(transports[0].revoke_entered.wait), timeout=5
        )
        second = asyncio.create_task(
            _request(
                port=port,
                origin=origin,
                path="/api/v1/evidence-revoke",
                bearer=token,
                body=b'{"sequence":2}',
            )
        )
        await asyncio.sleep(0.1)
        assert transports[0].revoke_calls == 1
        transports[0].revoke_release.set()
        first_result, second_result = await asyncio.gather(first, second)
        assert first_result == second_result
        assert first_result[0] in {200, 202}
        async with asyncio.timeout(20):
            while not any(
                item[0] == "revoke_terminal" and item[-1]
                for item in _capacity_vector(composition.capacity_observations(running))
            ):
                await asyncio.sleep(0.05)
        vector = _capacity_vector(composition.capacity_observations(running))
        assert vector == [
            ("revoke_accepted", "none", 3, 98_304, 0, False),
            ("revoke_terminal", "none", 0, 0, 0, True),
        ]
        assert sum(item[0] == "revoke_coalesced" for item in vector) == 0
    finally:
        for transport in transports:
            transport.revoke_release.set()
            transport.drain_release.set()
        await room.disconnect()
        if running is not None:
            await composition.close_host(running)


async def test_full_host_owner_close_coalesces_drain_and_releases(tmp_path: Path) -> None:
    """Only the same registered owner can join its in-flight real host close."""

    suffix, port = uuid.uuid4().hex[:10], _available_port()
    database = tmp_path / suffix / "capture-v1.sqlite3"
    database.parent.mkdir()
    composition, transports = InProcessQualificationComposition(), []
    transcriber = _Transcriber()

    def writer_factory(runtime: object) -> object:
        transport = _BlockRevokeAndDrainTransport(cast(Any, runtime).create_sqlite_transport())
        transports.append(transport)
        return transport

    registration = composition.compose_full_host(
        lambda: build_local_host_launcher(
            hermes_api_bearer=None,
            browser_port=port,
            room_name=f"qualification-{suffix}",
            worker_identity=f"worker_{suffix}",
            evidence_capture=True,
            evidence_database=database,
        ),
        inference_factory=_Inference,
        speech_presence_factory=_Presence,
        synthesizer_factory=_CapacitySynthesizer,
        transcriber_factory=lambda: transcriber,
        vad_factory=lambda: _Vad(transcriber),
        identity_factory=lambda: f"verifier_{suffix}",
        writer_transport_factory=writer_factory,
    )
    room, running = rtc.Room(), None
    try:
        running = await composition.start_host(registration)
        origin, token, _source = await _connect_and_activate(
            port=port, launch_url=running.url, room=room
        )
        await _consent_capture(port=port, origin=origin, token=token)
        first = asyncio.create_task(composition.close_host(running))
        assert await asyncio.wait_for(
            asyncio.to_thread(transports[0].drain_entered.wait), timeout=10
        )
        second = asyncio.create_task(composition.retry_owned_close(running))
        await asyncio.sleep(0.1)
        assert transports[0].drain_calls == 1
        transports[0].drain_release.set()
        close_results = await asyncio.gather(first, second, return_exceptions=True)
        vector = _capacity_vector(composition.capacity_observations(running))
        assert close_results == [None, None], (close_results, vector)
        assert vector == [
            ("drain_accepted", "none", 3, 98_304, 0, False),
            ("drain_terminal", "none", 0, 0, 0, True),
        ]
        assert sum(item[0] == "drain_coalesced" for item in vector) == 0
        await composition.retry_owned_close(running)
        assert transports[0].drain_calls == 1
        assert _capacity_vector(composition.capacity_observations(running)) == vector
        with pytest.raises(TypeError, match="test-owner running host"):
            await composition.retry_owned_close(cast(Any, object()))
    finally:
        for transport in transports:
            transport.revoke_release.set()
            transport.drain_release.set()
        await room.disconnect()
        if running is not None and not running._closed:
            await composition.close_host(running)


# Longer than the host's two-second consent control bound: the real first store
# create then outlives it, consent answers 503 control_timeout and settles later,
# as on a hosted runner that stalls the first SQLite create (#73).
_STALLED_FIRST_CREATE_SECONDS = 2.5


def _stall_first_store_create(monkeypatch: pytest.MonkeyPatch) -> None:
    from hermes_realtime.evidence.sqlite_spool import SQLiteEvidenceWriterDaemonV1

    create_epoch = SQLiteEvidenceWriterDaemonV1.create_epoch

    def stalled_create_epoch(self: Any, command: Any) -> Any:
        time.sleep(_STALLED_FIRST_CREATE_SECONDS)
        return create_epoch(self, command)

    monkeypatch.setattr(SQLiteEvidenceWriterDaemonV1, "create_epoch", stalled_create_epoch)


async def test_full_host_revoke_race_validates_a_consent_settled_after_control_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The packaged revoke race's own validator accepts the lawful settled-consent close."""

    from scripts.revoke_race import _validate_observations
    from scripts.revoke_race_worker import observe_revoke_race

    _stall_first_store_create(monkeypatch)
    row = await observe_revoke_race(tmp_path, "ws://127.0.0.1:7880")

    _validate_observations(row)
    assert row["consent_path"] == "settled_after_timeout"
    assert {"stage": "consent_settlement", "result": "succeeded"} in row["close"]


@pytest.mark.parametrize("terminal_state", ["idle", "purge_failed"])
async def test_revoke_race_waits_for_terminal_projection_before_host_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal_state: str
) -> None:
    from hermes_realtime.client.projection import BrowserEventProjection
    from hermes_realtime.evidence.models import RevokeDisposition
    from hermes_realtime.evidence.runtime import HostEvidenceRuntimeV1
    from scripts.revoke_race import _validate_observations
    from scripts.revoke_race_worker import observe_revoke_race

    _stall_first_store_create(monkeypatch)
    observer_entered = asyncio.Event()
    release_observer = asyncio.Event()
    public_wait_entered = asyncio.Event()
    close_entered = asyncio.Event()
    original_terminal = HostEvidenceRuntimeV1.wait_revoke_terminal
    original_poll = BrowserEventProjection.events_after
    original_publish = BrowserEventProjection.publish_capture_status
    original_close = InProcessQualificationComposition.close_host

    async def hold_terminal(self: Any, *, timeout_seconds: float) -> Any:
        disposition = await original_terminal(self, timeout_seconds=timeout_seconds)
        task = asyncio.current_task()
        if (
            task is not None
            and task.get_name() == "evidence-revoke-terminal"
            and disposition is not RevokeDisposition.CONTROL_TIMED_OUT
        ):
            observer_entered.set()
            await release_observer.wait()
        return disposition

    def observe_poll(self: Any, sequence: int) -> Any:
        if observer_entered.is_set():
            public_wait_entered.set()
        return original_poll(self, sequence)

    def publish_terminal(self: Any, reservation: Any, data: Any) -> Any:
        if observer_entered.is_set() and data["captureState"] == "idle":
            data = dict(data, captureState=terminal_state)
        return original_publish(self, reservation, data)

    async def observe_close(self: Any, running: Any) -> None:
        close_entered.set()
        await original_close(self, running)

    monkeypatch.setattr(HostEvidenceRuntimeV1, "wait_revoke_terminal", hold_terminal)
    monkeypatch.setattr(BrowserEventProjection, "events_after", observe_poll)
    monkeypatch.setattr(BrowserEventProjection, "publish_capture_status", publish_terminal)
    monkeypatch.setattr(InProcessQualificationComposition, "close_host", observe_close)
    observing = asyncio.create_task(observe_revoke_race(tmp_path, "ws://127.0.0.1:7880"))
    waits: list[asyncio.Task[bool]] = []
    try:
        await asyncio.wait_for(observer_entered.wait(), timeout=10)
        waits = [
            asyncio.create_task(event.wait()) for event in (public_wait_entered, close_entered)
        ]
        await asyncio.wait_for(asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED), timeout=5)
        if close_entered.is_set():
            await observing  # Surface an earlier scenario failure before checking close ordering.
        assert public_wait_entered.is_set() and not close_entered.is_set()
        release_observer.set()
        if terminal_state == "idle":
            row = await observing
            _validate_observations(row)
            assert row["consent_path"] == "settled_after_timeout"
        else:
            with pytest.raises(ValueError, match="revocation terminal projection differs"):
                await observing
    finally:
        release_observer.set()
        for waiter in waits:
            waiter.cancel()
        await asyncio.gather(*waits, return_exceptions=True)
        await asyncio.gather(observing, return_exceptions=True)


@pytest.mark.parametrize("name", ["consented", "blocked", "faulted", "shutdown_consented"])
async def test_full_host_consented_arm_close_matches_a_consent_settled_after_control_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Each consented equivalence arm's real close matches the one expected-close mechanism."""

    from scripts.deterministic_equivalence import _expected_close

    observed: list[tuple[list[dict[str, str]], object]] = []

    def observe(
        _raw: tuple[object, ...],
        metadata: tuple[object, ...],
        complete: bool,
        consent_path: object,
    ) -> None:
        assert complete
        close = [
            {"stage": item.stage.value, "result": item.result.value}
            for item in cast(list[Any], list(metadata))
            if type(item) is CloseStageObservationV1
        ]
        observed.append((close, consent_path))

    _stall_first_store_create(monkeypatch)
    if name == "shutdown_consented":
        await _run_active_response_host_shutdown_arm(
            tmp_path=tmp_path, capture=True, consent=True, observe=observe
        )
    else:
        await _run_non_mutation_arm(
            tmp_path=tmp_path,
            capture=True,
            consent=True,
            writer_fault=name == "faulted",
            writer_block=name == "blocked",
            observe=observe,
        )

    assert len(observed) == 1
    close, consent_path = observed[0]
    assert consent_path == "settled_after_timeout"
    assert close == _expected_close(name, consent="settled_after_timeout")


@pytest.mark.parametrize(
    "scenario",
    [
        "deterministic_equivalence",
        "revoke_race",
        "capacity_rollover",
        "over_budget_turn",
        "owned_close_faults",
    ],
)
async def test_full_host_scenario_worker_rows_cross_the_archived_pipe_and_validate(
    tmp_path: Path, scenario: str
) -> None:
    """Each packaged worker entry point emits frameable rows its own validator accepts.

    The archived worker frames every row as bounded canonical JSON, which forbids
    null, before the parent validates it.  Equivalence, over-budget and owned-close
    cover consenting and non-consenting arms; revoke and rollover always consent.
    """

    from scripts import qualify_evidence_slice_zero as core
    from scripts.equivalence_process import _MAX_FRAME

    url = "ws://127.0.0.1:7880"

    def framed(row: dict[str, Any]) -> dict[str, Any]:
        assert len(core.canonical_json_bytes(row)) <= _MAX_FRAME
        return row

    if scenario == "deterministic_equivalence":
        from scripts.deterministic_equivalence import _validate_trace_set
        from scripts.equivalence_worker import _run_arms

        rows: list[dict[str, Any]] = []
        await _run_arms(tmp_path, url, lambda _name, row: rows.append(framed(row)))
        _validate_trace_set(rows)
    elif scenario == "revoke_race":
        from scripts.revoke_race import _validate_observations as validate_revoke
        from scripts.revoke_race_worker import observe_revoke_race

        validate_revoke(framed(await observe_revoke_race(tmp_path, url)))
    elif scenario == "capacity_rollover":
        from scripts.capacity_rollover import _validate_observations as validate_rollover
        from scripts.capacity_rollover_worker import observe_capacity_rollover

        validate_rollover(framed(await observe_capacity_rollover(tmp_path, url)))
    elif scenario == "over_budget_turn":
        from scripts.over_budget_turn import _validate_observations as validate_overflow
        from scripts.over_budget_turn_worker import observe_over_budget_turn

        validate_overflow(framed(await observe_over_budget_turn(tmp_path, url)))
    else:
        from scripts.owned_close_faults import _validate_observations as validate_owned
        from scripts.owned_close_faults_worker import observe_owned_close_faults

        validate_owned(framed(await observe_owned_close_faults(tmp_path, url)))
