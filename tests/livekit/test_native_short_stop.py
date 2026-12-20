"""Native CPU regression for a single synthetic spoken interruption.

Set HERMES_REALTIME_TEST_MOONSHINE_MEDIUM_DIR to an existing local English
medium-streaming model directory and install the local project extra to opt in.
"""

import asyncio
import hashlib
import json
import os
import wave
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_realtime.conversation import (
    ConversationContextStore,
    ConversationSessionWorker,
    ConversationTaskController,
    ConversationUpdateDirector,
    ConversationUpdateExecutor,
    ForegroundTurnCoordinator,
    StreamingSpeechLoop,
)
from hermes_realtime.launcher import ConversationOnlyTaskSession, ConversationOnlyUpdatePolicy
from hermes_realtime.livekit import (
    LiveKitConnection,
    LiveKitRoomPeer,
    LiveKitSpeechPlayback,
    ReconnectSafeLiveKitAudioPublisher,
)
from hermes_realtime.providers.echo import PlaybackEchoGuard
from hermes_realtime.providers.moonshine import MoonshineStreamingTranscriber
from hermes_realtime.providers.speech_presence import SileroSpeechPresenceVerifier
from hermes_realtime.providers.vad import WebRtcVoiceActivityDetector
from hermes_realtime.speech import AudioFrame, DeliveredSpeechLedger, SpeechChunk, Transcript
from tests.integration.test_qualification_full_host_synthetic_audio import (
    _STOP_FIXTURE_SHA256,
)
from tests.livekit.test_barge_in_word_stop import _BlockingConfirmation, _Clock, _Inference, _Source

RATE = 48000
BLOCK = 960
TURN = "turn_001"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "audio"
MODEL_ENV = "HERMES_REALTIME_TEST_MOONSHINE_MEDIUM_DIR"


def _fixture_pcm(name: str) -> bytes:
    import numpy as np

    path = FIXTURES / f"sapi_{name}.wav"
    if name == "stop":
        assert hashlib.sha256(path.read_bytes()).hexdigest() == _STOP_FIXTURE_SHA256
    with wave.open(str(path), "rb") as wav:
        assert (wav.getsampwidth(), wav.getnchannels(), wav.getframerate()) == (2, 1, 22050)
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    positions = np.arange(round(len(samples) * RATE / 22050)) * 22050 / RATE
    return np.interp(positions, np.arange(len(samples)), samples).astype("<i2").tobytes()


class _Synthesizer:
    async def synthesize(self, text: str, turn_id: str) -> AsyncIterator[SpeechChunk]:
        audio = AudioFrame(
            pcm=_fixture_pcm("long_ocean_story") * 3, sample_rate_hz=RATE, channels=1
        )
        yield SpeechChunk(turn_id=turn_id, chunk_id="chunk_001", text=text, audio=audio)

    async def cancel(self, turn_id: str) -> None:
        del turn_id


@pytest.mark.asyncio
async def test_native_stop_silences_playback_without_requiring_a_partial(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_dir = os.getenv(MODEL_ENV)
    if not model_dir:
        pytest.skip(f"set {MODEL_ENV} to an existing CPU Moonshine medium model")
    import moonshine_voice as moonshine

    model = Path(model_dir)

    assert all(
        (model / name).is_file()
        for name in (
            "adapter.ort",
            "cross_kv.ort",
            "decoder_kv.ort",
            "encoder.ort",
            "frontend.ort",
            "streaming_config.json",
            "tokenizer.bin",
        )
    )

    # This replaces only the download-capable resolver. All native decoding remains real.
    def offline_resolver(*, wanted_language, wanted_model_arch):
        assert wanted_language == "en" and wanted_model_arch == moonshine.ModelArch.MEDIUM_STREAMING
        return str(model), wanted_model_arch

    monkeypatch.setattr(moonshine, "get_model_for_language", offline_resolver)
    stt = MoonshineStreamingTranscriber(model_tier="medium")
    echo = PlaybackEchoGuard()
    source = _Source(_Clock())
    peer = LiveKitRoomPeer(
        LiveKitConnection("ws://127.0.0.1:7880", "test-key", "synthetic-unit-test-secret-32-bytes"),
        identity="worker",
    )
    peer._room = SimpleNamespace(local_participant=SimpleNamespace())
    peer._connected = True
    peer._audio_source = source
    peer._publication_sid = "TR_speech"
    peer._active_speech_track_name = "hermes-speech-test"
    publisher = ReconnectSafeLiveKitAudioPublisher()
    await publisher.bind(peer)
    confirmation = _BlockingConfirmation()
    context = ConversationContextStore()
    speech = StreamingSpeechLoop(
        context=context,
        foreground=ForegroundTurnCoordinator(),
        inference=_Inference(),
        synthesizer=_Synthesizer(),
        playback=LiveKitSpeechPlayback(
            publisher=publisher,
            confirmation=confirmation,
            echo_reference=echo,
        ),
        ledger=DeliveredSpeechLedger(),
    )
    completions = ConversationTaskController(
        context=context,
        session=ConversationOnlyTaskSession(),
        session_id="session_001",
        id_factory=lambda: "event_001",
    )
    director = ConversationUpdateDirector(
        context=context,
        completions=completions,
        policy=ConversationOnlyUpdatePolicy(),
    )
    actions = ConversationUpdateExecutor(director=director, speech=speech)
    interrupt_targets: list[bool] = []
    exact_finals: list[bool] = []
    silenced: list[str] = []
    qualifying_partials: list[bool] = []

    def observe(kind: str, data: Mapping[str, object]) -> None:
        if kind == "interrupt_requested":
            interrupt_targets.append(data.get("turnId") == TURN)
        elif kind == "transcript_final":
            transcript = str(data.get("text", ""))
            exact_finals.append("".join(c for c in transcript.lower() if c.isalnum()) == "stop")
        elif kind == "transcript_partial":
            transcript = str(data.get("text", ""))
            qualifying_partials.append(sum(c.isalnum() for c in transcript) >= 3)
        elif kind == "playback_silenced":
            silenced.append(kind)

    vad = WebRtcVoiceActivityDetector()
    worker = ConversationSessionWorker(
        participant_identity="browser_user",
        session_generation=1,
        vad=vad,
        pre_roll_frames=vad.required_pre_roll_frames,
        stt=stt,
        stt_streams_partials=True,
        actions=actions,
        echo_guard=echo,
        speech_presence_verifier=SileroSpeechPresenceVerifier(),
        observer=observe,
    )
    worker.start()
    response = asyncio.create_task(
        speech.respond(TURN, Transcript(text="Test question?", final=True))
    )
    try:
        await asyncio.wait_for(confirmation.confirming.wait(), timeout=2)
        payload = _fixture_pcm("stop")
        payload += bytes((-len(payload) % BLOCK) + BLOCK * 60)
        clock = asyncio.get_running_loop()
        start = clock.time()
        for offset in range(0, len(payload), BLOCK):
            await worker.receive_audio(
                "browser_user",
                1,
                AudioFrame(
                    pcm=payload[offset : offset + BLOCK],
                    sample_rate_hz=RATE,
                    channels=1,
                ),
            )
            await asyncio.sleep(max(0, start + (offset // BLOCK + 1) * 0.01 - clock.time()))
        assert not any(qualifying_partials)
        assert exact_finals == [True]
        assert interrupt_targets == [True]
        assert silenced == ["playback_silenced"]
        assert [kind for kind, _ in source.events].count("clear") == 1
        stops = [
            json.loads(line.removeprefix("[speech-stop] "))
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("[speech-stop] ")
        ]
        assert [(stop["mode"], stop["tail_ms"], stop["faded"]) for stop in stops] == [
            ("hard", 0, True)
        ]
        assert response.cancelled()
        assert not speech.foreground_active
        assert len(context.snapshot().messages) == 1
    finally:
        await worker.close()
        await speech.close()
        await director.close()
        await completions.close()
        await asyncio.gather(response, return_exceptions=True)
        await publisher.unbind(peer)
        await stt.close()
