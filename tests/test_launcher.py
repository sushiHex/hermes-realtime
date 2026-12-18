from __future__ import annotations

import asyncio
import inspect
import json
import ssl
import sys
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

import hermes_realtime.host_launcher as host_launcher_module
import hermes_realtime.launcher as launcher_module
from hermes_realtime.client import BrowserEventProjection
from hermes_realtime.conversation import (
    DEFAULT_MAX_RESPONSE_SEGMENTS,
    ConversationContextStore,
    ConversationUpdateExecutor,
    ForegroundTurnLease,
    StreamingSpeechLoop,
    TaskTerminalOutcome,
    UpdatePolicyInput,
)
from hermes_realtime.conversation.knowledge import KnowledgePrefetchCoordinator
from hermes_realtime.host_launcher import (
    _LIVEKIT_CONFIRMATION_MARGIN_SECONDS,
    _LIVEKIT_CONFIRMATION_TIMEOUT_SECONDS,
    _LIVEKIT_PUBLICATION_TIMEOUT_SECONDS,
    ProactiveCompletionUpdatePolicy,
    _build_streaming_inference,
    _build_streaming_transcriber,
    _build_synthesizer,
    _encode_speech_timing_event,
    _load_api_bearer,
    _load_hermes_context,
    _renderer_authority_ends,
    _renderer_yield_event_data,
    build_local_host_launcher,
)
from hermes_realtime.launcher import (
    ConversationOnlyTaskSession,
    LocalBrowserLauncher,
    _project_conversation_observation,
    build_local_conversation_launcher,
)
from hermes_realtime.livekit import MAX_SPEECH_CHUNK_DURATION_SECONDS
from hermes_realtime.protocol import ControlCancelEvent, WorkDispatchRequestedEvent
from hermes_realtime.providers.codex_app_server import HermesRepresentativeContext
from hermes_realtime.providers.current_facts import (
    DdgsCurrentFactLookup,
)
from hermes_realtime.speech import AudioFrame, SpeechChunk, Transcript, WordTiming
from tests.conversation.test_announce_respects_voice_activity import _held_lines


@pytest.fixture(autouse=True)
def _stub_optional_speech_presence_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    verifier = object()
    monkeypatch.setattr(
        host_launcher_module,
        "SileroSpeechPresenceVerifier",
        lambda: verifier,
    )
    monkeypatch.setattr(
        launcher_module,
        "SileroSpeechPresenceVerifier",
        lambda: verifier,
    )


class RuntimeProbe:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def start(self) -> str:
        self.events.append("runtime:start")
        return "http://127.0.0.1:8765/#bootstrap=secret"

    async def close(self) -> None:
        self.events.append("runtime:close")


def test_production_confirmation_budget_covers_maximum_speech_chunk() -> None:
    assert _LIVEKIT_CONFIRMATION_MARGIN_SECONDS >= 5.0
    assert _LIVEKIT_CONFIRMATION_TIMEOUT_SECONDS == (
        MAX_SPEECH_CHUNK_DURATION_SECONDS + _LIVEKIT_CONFIRMATION_MARGIN_SECONDS
    )
    assert _LIVEKIT_PUBLICATION_TIMEOUT_SECONDS == (
        MAX_SPEECH_CHUNK_DURATION_SECONDS + _LIVEKIT_CONFIRMATION_MARGIN_SECONDS
    )


def test_renderer_yield_event_carries_exact_prepared_stream_authority() -> None:
    authority = ("turn_1", 3, "chunk_2", "stream_4")

    assert _renderer_yield_event_data(
        "interrupt_requested",
        {"turnId": "turn_1"},
        authority,
    ) == {
        "turnId": "turn_1",
        "turnGeneration": 3,
        "chunkId": "chunk_2",
        "streamId": "stream_4",
    }
    assert _renderer_yield_event_data(
        "barge_in_non_speech_suppressed",
        {},
        authority,
    ) == {
        "turnId": "turn_1",
        "turnGeneration": 3,
        "chunkId": "chunk_2",
        "streamId": "stream_4",
    }
    assert _renderer_yield_event_data("voice_activity_started", {}, authority) == {}
    assert _renderer_yield_event_data("interrupt_requested", {}, None) == {}
    assert _renderer_yield_event_data("interrupt_requested", {}, authority) == {}
    assert (
        _renderer_yield_event_data(
            "interrupt_requested",
            {"turnId": "other_turn"},
            authority,
        )
        == {}
    )
    assert (
        _renderer_yield_event_data(
            "barge_in_non_speech_suppressed",
            {"reason": "non_speech"},
            None,
        )
        == {}
    )


def test_renderer_authority_survives_interruption_until_exact_receipt() -> None:
    owner = ("presentation_turn", 3)

    assert not _renderer_authority_ends(
        "assistant_turn_interrupted",
        {"turnId": "presentation_turn", "turnGeneration": 3},
        owner,
    )
    assert _renderer_authority_ends(
        "assistant_turn_completed",
        {"turnId": "presentation_turn", "turnGeneration": 3},
        owner,
    )
    assert _renderer_authority_ends("interrupt_requested", {}, owner)


def test_natural_profile_tolerates_cadence_pause_that_legacy_endpoints() -> None:
    build_vad = host_launcher_module._build_voice_activity_detector

    legacy_decisions = deque((True,) * 20 + (False,) * 40)
    legacy = build_vad(
        conversation_profile="legacy",
        classify=lambda _pcm, _rate: legacy_decisions.popleft(),
    )
    assert [legacy.process(_vad_frame()) for _ in range(60)][-1].value == "speech_ended"

    natural_decisions = deque((True,) * 20 + (False,) * 60 + (True,))
    natural = build_vad(
        conversation_profile="natural_v1",
        classify=lambda _pcm, _rate: natural_decisions.popleft(),
    )
    natural_activity = [natural.process(_vad_frame()) for _ in range(81)]
    assert all(activity.value != "speech_ended" for activity in natural_activity)
    assert natural_activity[-1].value == "speech_continued"


def test_browser_speech_runtime_uses_configured_model_identities() -> None:
    moonshine = host_launcher_module._build_browser_speech_runtime(
        stt_provider="moonshine",
        whisper_model="small.en",
        moonshine_model_tier="small",
        tts_provider="kokoro",
        edge_voice="en-GB-SoniaNeural",
    )
    assert moonshine.public_data() == {
        "sttModel": "moonshine-v2-small",
        "sttProvider": "moonshine",
        "ttsModel": "kokoro-v1.0.onnx",
        "ttsProvider": "kokoro",
    }


def test_host_medium_launch_projection_preserves_tiny_defaults() -> None:
    medium = host_launcher_module._build_browser_speech_runtime(
        stt_provider="moonshine",
        whisper_model="base.en",
        moonshine_model_tier="medium",
        tts_provider="edge",
        edge_voice="en-US-AriaNeural",
    )
    defaults = host_launcher_module._build_argument_parser().parse_args([])

    assert medium.public_data()["sttProvider"] == "moonshine"
    assert medium.public_data()["sttModel"] == "moonshine-v2-medium"
    assert defaults.moonshine_model_tier == "tiny"
    assert defaults.tts_provider == host_launcher_module._default_tts_provider()

    remote = host_launcher_module._build_browser_speech_runtime(
        stt_provider="faster-whisper",
        whisper_model="small.en",
        moonshine_model_tier="small",
        tts_provider="edge",
        edge_voice="en-GB-SoniaNeural",
    )
    assert remote.public_data() == {
        "sttModel": "small.en",
        "sttProvider": "faster-whisper",
        "ttsModel": "en-GB-SoniaNeural",
        "ttsProvider": "edge",
    }


def _vad_frame() -> AudioFrame:
    return AudioFrame(pcm=b"\x00\x00" * 480, sample_rate_hz=48_000, channels=1)


def _write_test_certificate(
    root: Path,
    *,
    stem: str,
    hostname: str,
    include_subject_alternative_name: bool,
) -> tuple[Path, Path]:
    """Create an ephemeral, self-signed certificate for one test process."""

    private_key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name((x509.NameAttribute(NameOID.COMMON_NAME, hostname),))
    now = datetime.now(UTC)
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
    )
    if include_subject_alternative_name:
        builder = builder.add_extension(
            x509.SubjectAlternativeName((x509.DNSName(hostname),)),
            critical=False,
        )
    certificate = builder.sign(private_key, hashes.SHA256())
    certificate_path = root / f"{stem}-cert.pem"
    private_key_path = root / f"{stem}-key.pem"
    certificate_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    private_key_path.write_bytes(
        private_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return certificate_path, private_key_path


@pytest.fixture
def tls_certificates(tmp_path: Path) -> dict[str, Path]:
    certificate, private_key = _write_test_certificate(
        tmp_path,
        stem="assistant",
        hostname="assistant.example.test",
        include_subject_alternative_name=True,
    )
    cn_only_certificate, cn_only_private_key = _write_test_certificate(
        tmp_path,
        stem="cn-only",
        hostname="assistant.example.test",
        include_subject_alternative_name=False,
    )
    return {
        "certificate": certificate,
        "private_key": private_key,
        "cn_only_certificate": cn_only_certificate,
        "cn_only_private_key": cn_only_private_key,
    }


def test_remote_host_accepts_exact_secure_livekit_origin() -> None:
    assert (
        host_launcher_module._validate_livekit_origin(
            "wss://voice.example.test:7880",
            remote_mode=True,
        )
        == "wss://voice.example.test:7880"
    )


@pytest.mark.parametrize(
    "origin",
    [
        "wss://voice.example.test:abc",
        "wss://voice.example.test:99999",
        "wss://voice.example.test\\forbidden",
        "wss://127.0.0.1:7880",
        "wss://localhost:7880",
        "wss://127.1:7880",
        "wss://2130706433:7880",
    ],
)
def test_remote_host_rejects_unusable_livekit_origins(origin: str) -> None:
    with pytest.raises(ValueError, match="remote LiveKit URL"):
        host_launcher_module._validate_livekit_origin(origin, remote_mode=True)


def test_local_launcher_drops_echo_diagnostics_when_projection_is_full() -> None:
    projection = BrowserEventProjection(capacity=1)
    projection.publish("notification_queued", {})

    _project_conversation_observation(projection, "echo_suppressed", {})
    _project_conversation_observation(projection, "echo_barge_in_confirmed", {})

    assert [event.kind for event in projection.events_after(0)] == ["notification_queued"]


@pytest.mark.parametrize(
    "kind,data",
    (
        ("barge_in_non_speech_suppressed", {}),
        ("barge_in_verifier_unavailable", {"reason": "classification_error"}),
    ),
)
def test_local_launcher_projects_speech_verifier_advisories(
    kind: str,
    data: dict[str, str | int | bool | None],
) -> None:
    projection = BrowserEventProjection()

    _project_conversation_observation(projection, kind, data)

    assert [event.kind for event in projection.events_after(0)] == [kind]


def test_local_launcher_keeps_authoritative_observations_fail_closed() -> None:
    projection = BrowserEventProjection(capacity=1)
    projection.publish("notification_queued", {})

    with pytest.raises(RuntimeError, match="capacity"):
        _project_conversation_observation(
            projection,
            "transcript_final",
            {"text": "hello"},
        )


class VerifierProbe:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def connect(self, room_name: str, *, timeout_seconds: float = 10) -> None:
        del timeout_seconds
        self.events.append(f"verifier:connect:{room_name}")

    async def disconnect(self, *, timeout_seconds: float = 10) -> None:
        del timeout_seconds
        self.events.append("verifier:disconnect")


class ProviderProbe:
    def __init__(self, events: list[str], name: str) -> None:
        self.events = events
        self.name = name

    async def close(self) -> None:
        self.events.append(f"provider:close:{self.name}")


@pytest.mark.asyncio
async def test_local_launcher_preflights_before_exposing_one_use_browser_url() -> None:
    events: list[str] = []

    async def preflight() -> None:
        events.append("preflight")

    launcher = LocalBrowserLauncher(
        runtime=RuntimeProbe(events),
        verifier=VerifierProbe(events),
        room_name="hermes-local",
        preflight=preflight,
        providers=(ProviderProbe(events, "tts"), ProviderProbe(events, "inference")),
    )

    url = await launcher.start()
    with pytest.raises(RuntimeError, match="one-shot"):
        await launcher.start()
    await launcher.close()

    assert url.startswith("http://127.0.0.1:8765/#bootstrap=")
    assert events == [
        "preflight",
        "verifier:connect:hermes-local",
        "runtime:start",
        "runtime:close",
        "verifier:disconnect",
        "provider:close:tts",
        "provider:close:inference",
    ]


@pytest.mark.asyncio
async def test_local_launcher_cleans_prepared_resources_when_runtime_start_fails() -> None:
    events: list[str] = []

    class FailingRuntime(RuntimeProbe):
        async def start(self) -> str:
            events.append("runtime:start")
            raise RuntimeError("listener unavailable")

    async def preflight() -> None:
        events.append("preflight")

    launcher = LocalBrowserLauncher(
        runtime=FailingRuntime(events),
        verifier=VerifierProbe(events),
        room_name="hermes-local",
        preflight=preflight,
        providers=(ProviderProbe(events, "provider"),),
    )

    with pytest.raises(RuntimeError, match="listener unavailable"):
        await launcher.start()

    assert events == [
        "preflight",
        "verifier:connect:hermes-local",
        "runtime:start",
        "runtime:close",
        "verifier:disconnect",
        "provider:close:provider",
    ]


@pytest.mark.asyncio
async def test_local_launcher_close_survives_caller_cancellation_and_settles_once() -> None:
    events: list[str] = []
    close_started = asyncio.Event()
    release_close = asyncio.Event()

    class BlockingRuntime(RuntimeProbe):
        async def close(self) -> None:
            events.append("runtime:close:start")
            close_started.set()
            await release_close.wait()
            events.append("runtime:close:end")

    async def preflight() -> None:
        events.append("preflight")

    launcher = LocalBrowserLauncher(
        runtime=BlockingRuntime(events),
        verifier=VerifierProbe(events),
        room_name="hermes-local",
        preflight=preflight,
        providers=(ProviderProbe(events, "provider"),),
    )
    await launcher.start()
    caller = asyncio.create_task(launcher.close())
    await close_started.wait()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    release_close.set()
    await launcher.close()

    assert events == [
        "preflight",
        "verifier:connect:hermes-local",
        "runtime:start",
        "runtime:close:start",
        "runtime:close:end",
        "verifier:disconnect",
        "provider:close:provider",
    ]


@pytest.mark.asyncio
async def test_local_launcher_closes_provider_authority_when_ingress_close_fails() -> None:
    events: list[str] = []

    class FailOnceRuntime(RuntimeProbe):
        def __init__(self, runtime_events: list[str]) -> None:
            super().__init__(runtime_events)
            self.close_calls = 0

        async def close(self) -> None:
            self.close_calls += 1
            events.append(f"runtime:close:{self.close_calls}")
            if self.close_calls == 1:
                raise RuntimeError("transient browser worker close failure")

    async def preflight() -> None:
        events.append("preflight")

    launcher = LocalBrowserLauncher(
        runtime=FailOnceRuntime(events),
        verifier=VerifierProbe(events),
        room_name="hermes-local",
        preflight=preflight,
        providers=(ProviderProbe(events, "authority"),),
    )
    await launcher.start()

    with pytest.raises(RuntimeError, match="transient browser worker"):
        await launcher.close()
    assert events == [
        "preflight",
        "verifier:connect:hermes-local",
        "runtime:start",
        "runtime:close:1",
        "verifier:disconnect",
        "provider:close:authority",
    ]

    await launcher.close()
    assert events == [
        "preflight",
        "verifier:connect:hermes-local",
        "runtime:start",
        "runtime:close:1",
        "verifier:disconnect",
        "provider:close:authority",
        "runtime:close:2",
    ]


@pytest.mark.asyncio
async def test_local_launcher_aggregates_ingress_and_every_provider_failure_in_order() -> None:
    events: list[str] = []

    class FailingRuntime(RuntimeProbe):
        async def close(self) -> None:
            events.append("runtime:close")
            raise RuntimeError("browser ingress close failed")

    class FailingProvider(ProviderProbe):
        async def close(self) -> None:
            events.append(f"provider:close:{self.name}")
            raise RuntimeError(f"{self.name} close failed")

    async def preflight() -> None:
        events.append("preflight")

    launcher = LocalBrowserLauncher(
        runtime=FailingRuntime(events),
        verifier=VerifierProbe(events),
        room_name="hermes-local",
        preflight=preflight,
        providers=(
            FailingProvider(events, "work"),
            FailingProvider(events, "evidence-drain"),
        ),
    )
    await launcher.start()

    with pytest.raises(BaseExceptionGroup) as failure:
        await launcher.close()

    assert [str(error) for error in failure.value.exceptions] == [
        "browser ingress close failed",
        "work close failed",
        "evidence-drain close failed",
    ]
    assert events == [
        "preflight",
        "verifier:connect:hermes-local",
        "runtime:start",
        "runtime:close",
        "verifier:disconnect",
        "provider:close:work",
        "provider:close:evidence-drain",
    ]


@pytest.mark.asyncio
async def test_local_launcher_aggregates_evidence_close_failure_and_retries_it() -> None:
    events: list[str] = []

    class FailOnceProvider(ProviderProbe):
        def __init__(self, provider_events: list[str], name: str) -> None:
            super().__init__(provider_events, name)
            self.close_calls = 0

        async def close(self) -> None:
            self.close_calls += 1
            events.append(f"provider:close:{self.name}:{self.close_calls}")
            if self.close_calls == 1:
                raise RuntimeError(f"{self.name} close failed")

    async def preflight() -> None:
        events.append("preflight")

    work_owner = FailOnceProvider(events, "work")
    evidence_owner = FailOnceProvider(events, "evidence-drain")
    launcher = LocalBrowserLauncher(
        runtime=RuntimeProbe(events),
        verifier=VerifierProbe(events),
        room_name="hermes-local",
        preflight=preflight,
        providers=(work_owner, evidence_owner),
    )
    await launcher.start()

    with pytest.raises(BaseExceptionGroup) as failure:
        await launcher.close()

    assert [str(error) for error in failure.value.exceptions] == [
        "work close failed",
        "evidence-drain close failed",
    ]
    assert events == [
        "preflight",
        "verifier:connect:hermes-local",
        "runtime:start",
        "runtime:close",
        "verifier:disconnect",
        "provider:close:work:1",
        "provider:close:evidence-drain:1",
    ]

    await launcher.close()

    assert events[-2:] == [
        "provider:close:work:2",
        "provider:close:evidence-drain:2",
    ]


@pytest.mark.asyncio
async def test_conversation_only_task_session_fails_closed_without_transport() -> None:
    session = ConversationOnlyTaskSession()

    with pytest.raises(PermissionError, match="conversation-only"):
        await session.dispatch(cast(WorkDispatchRequestedEvent, object()))
    with pytest.raises(PermissionError, match="conversation-only"):
        await session.cancel(cast(ControlCancelEvent, object()))

    pending = asyncio.create_task(session.next_update())
    await asyncio.sleep(0)
    assert not pending.done()
    await session.close()
    with pytest.raises(RuntimeError, match="closed"):
        await pending


def test_host_inference_selection_is_explicit_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []
    codex_instance = object()

    def fake_codex(**kwargs: object) -> object:
        calls.append(("codex", kwargs))
        return codex_instance

    def forbidden_ollama(**kwargs: object) -> object:
        calls.append(("ollama", kwargs))
        raise AssertionError("Codex selection must not construct Ollama")

    monkeypatch.setattr(host_launcher_module, "CodexAppServerStreamingInference", fake_codex)
    monkeypatch.setattr(host_launcher_module, "OllamaStreamingInference", forbidden_ollama)

    selected = _build_streaming_inference(
        inference_provider="codex",
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="local-model",
        codex_model="gpt-5.6-terra",
        codex_effort="low",
        codex_executable="C:/tools/codex.exe",
        hermes_context=HermesRepresentativeContext(
            identity="MrAnderson",
            persona="composed and precise",
        ),
    )

    assert selected is codex_instance
    assert calls[0][1]["current_fact_lookup"] is None
    assert calls == [
        (
            "codex",
            {
                "model": "gpt-5.6-terra",
                "output_style": None,
                "effort": "low",
                "codex_executable": "C:/tools/codex.exe",
                "hermes_context": HermesRepresentativeContext(
                    identity="MrAnderson",
                    persona="composed and precise",
                ),
                "token_usage_observer": None,
                "current_fact_lookup": calls[0][1]["current_fact_lookup"],
                "knowledge_coordinator": None,
                "knowledge_timing_observer": None,
                "request_timeout_seconds": 60.0,
            },
        )
    ]

    with pytest.raises(ValueError, match="requires --inference-provider codex"):
        _build_streaming_inference(
            inference_provider="ollama",
            ollama_base_url="http://127.0.0.1:11434",
            ollama_model="local-model",
            codex_model="gpt-5.6-terra",
            codex_effort="low",
            codex_executable=None,
            hermes_context=HermesRepresentativeContext(identity="MrAnderson"),
        )


def test_codex_coordinator_preserves_same_lookup_for_dynamic_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    lookup = DdgsCurrentFactLookup(timeout_seconds=3.5, max_results=5, enrich_results=2)
    coordinator = KnowledgePrefetchCoordinator(
        lookup=lookup,
        enabled=True,
        owns_lookup=False,
    )

    def fake_codex(**kwargs: object) -> object:
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(
        host_launcher_module,
        "CodexAppServerStreamingInference",
        fake_codex,
    )

    _build_streaming_inference(
        inference_provider="codex",
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="local-model",
        codex_model="gpt-5.6-terra",
        codex_effort="low",
        codex_executable="C:/tools/codex.exe",
        knowledge_coordinator=coordinator,
    )

    assert calls[0]["knowledge_coordinator"] is coordinator
    assert calls[0]["current_fact_lookup"] is lookup


def test_streaming_inference_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="inference_provider"):
        _build_streaming_inference(
            inference_provider="automatic",
            ollama_base_url="http://127.0.0.1:11434",
            ollama_model="local-model",
            codex_model="gpt-5.6-terra",
            codex_effort="low",
            codex_executable=None,
        )


def test_host_stt_selection_uses_explicit_moonshine_tier_without_whisper_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []
    moonshine_instance = object()

    def fake_moonshine(**kwargs: object) -> object:
        calls.append(("moonshine", kwargs))
        return moonshine_instance

    def forbidden_whisper(**kwargs: object) -> object:
        calls.append(("whisper", kwargs))
        raise AssertionError("Moonshine selection must not construct Faster Whisper")

    monkeypatch.setattr(host_launcher_module, "MoonshineStreamingTranscriber", fake_moonshine)
    monkeypatch.setattr(host_launcher_module, "FasterWhisperTranscriber", forbidden_whisper)

    selected = _build_streaming_transcriber(
        stt_provider="moonshine",
        whisper_model="base.en",
        moonshine_model_tier="medium",
        moonshine_update_interval_seconds=0.2,
    )

    assert selected is moonshine_instance
    assert calls == [
        (
            "moonshine",
            {
                "language": "en",
                "model_tier": "medium",
                "update_interval_seconds": 0.2,
                "sample_rate_hz": 48_000,
                "channels": 1,
            },
        )
    ]
    with pytest.raises(ValueError, match="stt_provider"):
        _build_streaming_transcriber(
            stt_provider="automatic",
            whisper_model="base.en",
            moonshine_model_tier="tiny",
            moonshine_update_interval_seconds=0.2,
        )
    assert len(calls) == 1


def test_host_tts_selection_uses_kokoro_isabella_without_edge_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []
    kokoro_instance = object()

    def fake_kokoro(**kwargs: object) -> object:
        calls.append(("kokoro", kwargs))
        return kokoro_instance

    def forbidden_edge(**kwargs: object) -> object:
        calls.append(("edge", kwargs))
        raise AssertionError("Kokoro selection must not construct Edge TTS")

    monkeypatch.setattr(host_launcher_module, "KokoroSynthesizer", fake_kokoro)
    monkeypatch.setattr(host_launcher_module, "EdgeTtsSynthesizer", forbidden_edge)

    selected = _build_synthesizer(
        tts_provider="kokoro",
        edge_voice="en-US-AriaNeural",
        kokoro_voice="bf_isabella",
        kokoro_speed=1.0,
        kokoro_intra_op_threads=8,
        kokoro_pronunciations={"Hermes": "Her-mees", "LiveKit": "Live Kit"},
        kokoro_stream_chunk_chars=320,
        kokoro_worker_python=Path("C:/isolated-kokoro/python.exe"),
    )

    assert selected is kokoro_instance
    assert calls == [
        (
            "kokoro",
            {
                "voice": "bf_isabella",
                "speed": 1.0,
                "intra_op_threads": 8,
                "pronunciations": {"Hermes": "Her-mees", "LiveKit": "Live Kit"},
                "stream_chunk_chars": 320,
                "worker_python": Path("C:/isolated-kokoro/python.exe"),
                "worker_client_factory": None,
            },
        )
    ]
    with pytest.raises(ValueError, match="tts_provider"):
        _build_synthesizer(
            tts_provider="automatic",
            edge_voice="en-US-AriaNeural",
            kokoro_voice="bf_isabella",
            kokoro_speed=1.0,
            kokoro_intra_op_threads=8,
        )
    assert len(calls) == 1


@pytest.mark.parametrize(
    "arguments",
    (
        ["--evidence-capture"],
        ["--evidence-retention-hours", "24"],
        ["--evidence-db", r"C:\capture\capture-v1.sqlite3"],
        ["--evidence-status"],
        ["--purge-evidence"],
    ),
)
def test_local_launcher_rejects_host_only_evidence_flags(
    arguments: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["hermes-realtime-local", *arguments],
    )

    with pytest.raises(SystemExit) as raised:
        launcher_module.main()

    assert raised.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "unrecognized arguments" in captured.err


def test_host_parser_exposes_moonshine_streaming_tiers_with_tiny_default() -> None:
    parser = host_launcher_module._build_argument_parser()

    assert parser.parse_args([]).moonshine_model_tier == "tiny"
    assert parser.parse_args(["--moonshine-model-tier", "small"]).moonshine_model_tier == "small"
    assert parser.parse_args(["--moonshine-model-tier", "medium"]).moonshine_model_tier == "medium"


def test_host_parser_exposes_bounded_default_off_knowledge_controls() -> None:
    parser = host_launcher_module._build_argument_parser()

    defaults = parser.parse_args([])
    enabled = parser.parse_args(
        [
            "--knowledge-speculation",
            "--knowledge-recovery",
            "--knowledge-budget-seconds",
            "2.25",
        ]
    )

    assert defaults.knowledge_speculation is False
    assert defaults.knowledge_recovery is False
    assert defaults.knowledge_budget_seconds == 3.5
    assert enabled.knowledge_speculation is True
    assert enabled.knowledge_recovery is True
    assert enabled.knowledge_budget_seconds == 2.25
    with pytest.raises(SystemExit):
        parser.parse_args(["--knowledge-budget-seconds", "31"])


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", ["cancel", "sigterm"])
async def test_host_cli_passes_moonshine_tier_to_host_builder(
    monkeypatch: pytest.MonkeyPatch,
    shutdown: str,
) -> None:
    captured: dict[str, object] = {}
    handlers = {}
    if shutdown == "sigterm":
        monkeypatch.setattr(host_launcher_module.sys, "platform", "linux")
        monkeypatch.setattr(host_launcher_module.signal, "signal",
                            lambda signum, callback: handlers.setdefault(signum, callback))

    class LauncherStub:
        async def start(self) -> str:
            return "http://127.0.0.1:8765/#bootstrap=private"

        async def close(self) -> None:
            captured["closed"] = True

    monkeypatch.setattr(host_launcher_module, "_load_tailnet_authorizer", lambda **_kwargs: None)
    monkeypatch.setattr(host_launcher_module, "_load_api_bearer", lambda _path: "b" * 32)
    monkeypatch.setattr(
        host_launcher_module,
        "_load_livekit_credentials",
        lambda **_kwargs: ("key", "s" * 32),
    )
    monkeypatch.setattr(
        host_launcher_module,
        "build_local_host_launcher",
        lambda **kwargs: captured.update(kwargs) or LauncherStub(),
    )
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\owner\AppData\Local")
    args = host_launcher_module._build_argument_parser().parse_args(
        [
            "--moonshine-model-tier",
            "small",
            "--ollama-num-gpu",
            "0",
            "--no-ollama-think",
            "--evidence-capture",
            "--evidence-retention-hours",
            "48",
            "--evidence-db",
            r"C:\capture\capture-v1.sqlite3",
        ]
    )
    running = asyncio.create_task(host_launcher_module._run_host_cli(args))
    await asyncio.sleep(0)
    if shutdown == "cancel":
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
    else:
        try:
            assert host_launcher_module.signal.SIGTERM in handlers
            handlers[host_launcher_module.signal.SIGTERM](host_launcher_module.signal.SIGTERM, None)
            await asyncio.wait_for(running, timeout=1)
        finally:
            if not running.done():
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)
    assert captured["closed"] is True

    assert captured["moonshine_model_tier"] == "small"
    assert captured["ollama_num_gpu"] == 0
    assert captured["ollama_think"] is False
    assert captured["knowledge_speculation"] is False
    assert captured["knowledge_recovery"] is False
    assert captured["knowledge_budget_seconds"] == 3.5
    assert captured["evidence_capture"] is True
    assert captured["evidence_retention_hours"] == 48
    assert captured["evidence_database"] == Path(r"C:\capture\capture-v1.sqlite3")
    assert captured["hermes_run_record"] == Path(
        r"C:\Users\owner\AppData\Local\HermesRealtime\state\hermes-runs-v1.json"
    )
    assert captured["voice_tail"] == Path(
        r"C:\Users\owner\AppData\Local\HermesRealtime\state\voice-tail-v1.json"
    )


@pytest.mark.asyncio
async def test_local_cli_sigterm_closes_before_restoring_handler(monkeypatch):
    handlers, events = {}, []
    class Launcher:
        async def start(self):
            events.append("start")
            return "http://127.0.0.1:8765"
        async def close(self):
            events.append("close")
    def register(signum, callback):
        if signum in handlers:
            events.append("restore")
            return handlers[signum]
        handlers[signum] = callback
        return 0
    monkeypatch.setattr(launcher_module.sys, "platform", "linux")
    monkeypatch.setattr(launcher_module.signal, "signal", register)
    monkeypatch.setattr(launcher_module, "build_local_conversation_launcher",
                        lambda **kwargs: Launcher())
    from argparse import Namespace
    args = Namespace(room="fixture", worker_identity="worker_fixture", port=8765,
                     ollama_model="fixture", whisper_model="fixture", edge_voice="fixture")
    running = asyncio.create_task(launcher_module._run_local_cli(args))
    await asyncio.sleep(0)
    try:
        handlers[launcher_module.signal.SIGTERM](launcher_module.signal.SIGTERM, None)
        await asyncio.wait_for(running, timeout=1)
    finally:
        if not running.done():
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
    assert events == ["start", "close", "restore"]


def test_host_parser_accepts_bounded_repeatable_kokoro_pronunciations() -> None:
    args = host_launcher_module._build_argument_parser().parse_args(
        [
            "--kokoro-pronunciation",
            "Hermes=Her-mees",
            "--kokoro-pronunciation",
            "LiveKit=Live Kit",
            "--kokoro-stream-chunk-chars",
            "320",
            "--kokoro-worker-python",
            sys.executable,
        ]
    )

    assert host_launcher_module._parse_kokoro_pronunciations(args.kokoro_pronunciation) == {
        "Hermes": "Her-mees",
        "LiveKit": "Live Kit",
    }
    assert args.kokoro_stream_chunk_chars == 320
    assert args.kokoro_worker_python == Path(sys.executable).resolve()


def test_host_parser_accepts_explicit_remote_profile() -> None:
    args = host_launcher_module._build_argument_parser().parse_args(
        [
            "--remote",
            "--livekit-url",
            "wss://voice.example.test",
            "--browser-host",
            "192.0.2.10",
            "--browser-origin",
            "https://assistant.example.test:8765",
            "--tls-cert",
            "C:/runtime/cert.pem",
            "--tls-key",
            "C:/runtime/key.pem",
        ]
    )

    assert args.remote is True
    assert args.livekit_url == "wss://voice.example.test"
    assert args.browser_host == "192.0.2.10"
    assert args.browser_origin == "https://assistant.example.test:8765"
    assert args.tls_cert == "C:/runtime/cert.pem"
    assert args.tls_key == "C:/runtime/key.pem"


def test_remote_host_requires_both_tls_files_before_startup() -> None:
    with pytest.raises(ValueError, match="both --tls-cert and --tls-key"):
        host_launcher_module._build_server_ssl_context(
            remote_mode=True,
            certificate_file=None,
            private_key_file=Path("key.pem"),
            canonical_origin="https://assistant.example.test:8765",
        )


def test_remote_host_certificate_must_cover_canonical_origin(
    tls_certificates: dict[str, Path],
) -> None:
    context = host_launcher_module._build_server_ssl_context(
        remote_mode=True,
        certificate_file=tls_certificates["certificate"],
        private_key_file=tls_certificates["private_key"],
        canonical_origin="https://assistant.example.test:8765",
    )
    assert type(context) is ssl.SSLContext

    with pytest.raises(ValueError, match="certificate does not cover canonical origin"):
        host_launcher_module._build_server_ssl_context(
            remote_mode=True,
            certificate_file=tls_certificates["certificate"],
            private_key_file=tls_certificates["private_key"],
            canonical_origin="https://other.example.test:8765",
        )

    with pytest.raises(ValueError, match="certificate does not cover canonical origin"):
        host_launcher_module._build_server_ssl_context(
            remote_mode=True,
            certificate_file=tls_certificates["cn_only_certificate"],
            private_key_file=tls_certificates["cn_only_private_key"],
            canonical_origin="https://assistant.example.test:8765",
        )


def test_remote_certificate_validation_does_not_require_removed_ssl_api(
    monkeypatch: pytest.MonkeyPatch,
    tls_certificates: dict[str, Path],
) -> None:
    monkeypatch.delattr(ssl, "match_hostname")

    context = host_launcher_module._build_server_ssl_context(
        remote_mode=True,
        certificate_file=tls_certificates["certificate"],
        private_key_file=tls_certificates["private_key"],
        canonical_origin="https://assistant.example.test:8765",
    )

    assert type(context) is ssl.SSLContext


def test_remote_host_requires_environment_livekit_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)

    with pytest.raises(RuntimeError, match="LIVEKIT_API_KEY and LIVEKIT_API_SECRET"):
        host_launcher_module._load_livekit_credentials(remote_mode=True)


@pytest.mark.asyncio
async def test_remote_host_wires_secure_browser_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tls_certificates: dict[str, Path],
) -> None:
    captured: dict[str, object] = {}
    transcriber_configuration: dict[str, object] = {}
    foreground_configuration: dict[str, object] = {}
    speech_configuration: dict[str, object] = {}
    foreground_constructor = host_launcher_module.ForegroundTurnCoordinator
    speech_constructor = host_launcher_module.StreamingSpeechLoop

    def capture_foreground(**kwargs: Any) -> Any:
        foreground_configuration.update(kwargs)
        return foreground_constructor(**kwargs)

    def capture_speech(**kwargs: Any) -> Any:
        speech_configuration.update(kwargs)
        return speech_constructor(**kwargs)

    class RuntimeStub:
        async def start(self) -> str:
            return "https://assistant.example.test:8765/#bootstrap=private"

        async def close(self) -> None:
            return None

    def capture_runtime(**kwargs: object) -> RuntimeStub:
        captured.update(kwargs)
        return RuntimeStub()

    def capture_transcriber(**kwargs: object) -> object:
        transcriber_configuration.update(kwargs)
        return object()

    monkeypatch.setattr(host_launcher_module, "BrowserClientRuntime", capture_runtime)
    monkeypatch.setattr(
        host_launcher_module,
        "ForegroundTurnCoordinator",
        capture_foreground,
    )
    monkeypatch.setattr(host_launcher_module, "StreamingSpeechLoop", capture_speech)
    monkeypatch.setattr(
        host_launcher_module,
        "_build_streaming_transcriber",
        capture_transcriber,
    )
    monkeypatch.setattr(
        host_launcher_module,
        "_build_synthesizer",
        lambda **_kwargs: ProviderProbe([], "synthesizer"),
    )

    launcher = build_local_host_launcher(
        hermes_api_bearer="b" * 32,
        livekit_url="wss://voice.example.test",
        livekit_api_key="remote-key",
        livekit_api_secret="s" * 32,
        browser_host="192.0.2.10",
        browser_canonical_origin="https://assistant.example.test:8765",
        browser_certificate_file=tls_certificates["certificate"],
        browser_private_key_file=tls_certificates["private_key"],
        remote_mode=True,
        inference_provider="ollama",
        stt_provider="faster-whisper",
        moonshine_model_tier="medium",
        tts_provider="edge",
        allow_unsandboxed_tasks=True,
    )

    assert isinstance(launcher, LocalBrowserLauncher)
    assert captured["host"] == "192.0.2.10"
    assert captured["lan_mode"] is True
    assert type(captured["ssl_context"]) is ssl.SSLContext
    assert captured["canonical_origin"] == "https://assistant.example.test:8765"
    assert transcriber_configuration["moonshine_model_tier"] == "medium"
    assert (
        foreground_configuration.get("output_capacity")
        == speech_configuration.get("max_segments")
        == DEFAULT_MAX_RESPONSE_SEGMENTS
    )


@pytest.mark.asyncio
async def test_full_host_capture_rejects_unsupported_platform_before_provider_loading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def forbidden_provider(**_kwargs: object) -> object:
        raise AssertionError("unsupported evidence capture must fail before provider loading")

    monkeypatch.setattr(host_launcher_module.sys, "platform", "linux")
    monkeypatch.setattr(host_launcher_module, "_build_streaming_inference", forbidden_provider)

    with pytest.raises(RuntimeError, match="unsupported_platform"):
        build_local_host_launcher(
            hermes_api_bearer="b" * 32,
            allow_unsandboxed_tasks=True,
            evidence_capture=True,
            evidence_database=tmp_path / "capture-v1.sqlite3",
        )


@pytest.mark.asyncio
async def test_full_host_capture_available_composes_one_unconsented_final_owner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured_owner: dict[str, object] = {}
    invalidation_reasons: list[object] = []
    speech_configuration: dict[str, object] = {}
    action_configuration: dict[str, object] = {}
    browser_configuration: dict[str, object] = {}
    retention_configuration: dict[str, object] = {}
    speech_constructor = host_launcher_module.StreamingSpeechLoop
    action_constructor = host_launcher_module.ConversationUpdateExecutor

    class EvidenceOwnerProbe:
        evidence_lifecycle = None
        evidence_admission = None

        def __init__(self) -> None:
            from hermes_realtime.evidence import (
                ConversationOperationScheduler,
                EvidenceLifecycleOwner,
            )

            self.operation_scheduler = ConversationOperationScheduler(
                owner_generation=77,
                max_operations=16,
            )
            self.lifecycle_owner = EvidenceLifecycleOwner(
                owner_generation=77,
                operation_scheduler=self.operation_scheduler,
            )

        @property
        def conversation_authority(self) -> object:
            return self.lifecycle_owner.conversation_authority

        def resolve_evidence_pair(self) -> tuple[None, None]:
            return None, None

        def capture_status(self, *, disclosure_digest: str) -> object:
            del disclosure_digest
            return object()

        def reserve_browser_revoke(self, **kwargs: object) -> object:
            del kwargs
            return object()

        async def activate_revoke(self, *_args: object, **_kwargs: object) -> object:
            return object()

        def configure_retention_owner(self, **kwargs: object) -> None:
            retention_configuration.update(kwargs)

        async def invalidate_active_binding(self, reason: object) -> None:
            invalidation_reasons.append(reason)

        async def close(self) -> None:
            return None

    evidence_owner = EvidenceOwnerProbe()

    def capture_evidence_owner(**kwargs: object) -> EvidenceOwnerProbe:
        captured_owner.update(kwargs)
        return evidence_owner

    def capture_speech(**kwargs: Any) -> Any:
        speech_configuration.update(kwargs)
        return speech_constructor(**kwargs)

    def capture_actions(**kwargs: Any) -> Any:
        action_configuration.update(kwargs)
        return action_constructor(**kwargs)

    class RuntimeStub:
        async def start(self) -> str:
            return "http://127.0.0.1:8765/#bootstrap=private"

        async def close(self) -> None:
            return None

    monkeypatch.setattr(host_launcher_module, "HostEvidenceRuntimeV1", capture_evidence_owner)
    def capture_browser(**kwargs: object) -> RuntimeStub:
        browser_configuration.update(kwargs)
        return RuntimeStub()

    monkeypatch.setattr(host_launcher_module, "BrowserClientRuntime", capture_browser)
    monkeypatch.setattr(host_launcher_module, "StreamingSpeechLoop", capture_speech)
    monkeypatch.setattr(host_launcher_module, "ConversationUpdateExecutor", capture_actions)
    monkeypatch.setattr(
        host_launcher_module,
        "_build_streaming_transcriber",
        lambda **_kwargs: object(),
    )
    monkeypatch.setattr(
        host_launcher_module,
        "_build_synthesizer",
        lambda **_kwargs: ProviderProbe([], "synthesizer"),
    )
    monkeypatch.setattr(
        host_launcher_module,
        "_build_voice_activity_detector",
        lambda **_kwargs: type("VadProbe", (), {"required_pre_roll_frames": 1})(),
    )

    database = tmp_path / "capture-v1.sqlite3"
    launcher = build_local_host_launcher(
        hermes_api_bearer="b" * 32,
        stt_provider="faster-whisper",
        tts_provider="edge",
        allow_unsandboxed_tasks=True,
        evidence_capture=True,
        evidence_retention_hours=24,
        evidence_database=database,
    )

    assert captured_owner["database"] == database
    assert captured_owner["retention_hours"] == 24
    assert type(captured_owner["owner_generation"]) is int
    assert int(captured_owner["owner_generation"]) > 0
    observations = captured_owner["production_observations"]
    recorder = captured_owner["production_observation_recorder"]
    assert type(observations).__name__ == "ProductionObservationViewV1"
    assert type(recorder).__name__ == "_ProductionObservationRecorderV1"
    assert speech_configuration["evidence_admission"] is None
    assert speech_configuration["evidence_resolver"] == evidence_owner.resolve_evidence_pair
    assert speech_configuration["production_observation_recorder"] is recorder
    cancel = retention_configuration["cancel"]
    assert callable(cancel)
    assert cancel.__func__ is speech_constructor.cancel_for_retention_expiry  # type: ignore[attr-defined]
    assert callable(browser_configuration["evidence_consent"])
    assert callable(browser_configuration["evidence_status"])
    assert callable(browser_configuration["evidence_revoke"])
    invalidate = browser_configuration["evidence_invalidate"]
    assert callable(invalidate)
    from hermes_realtime.evidence.models import BindingCloseReason

    await invalidate(BindingCloseReason.MEDIA_INCARNATION_REPLACED)
    assert invalidation_reasons == [BindingCloseReason.MEDIA_INCARNATION_REPLACED]
    assert action_configuration["operation_scheduler"] is evidence_owner.operation_scheduler
    assert action_configuration["evidence_resolver"] == evidence_owner.resolve_evidence_pair
    assert action_configuration["production_observation_recorder"] is recorder
    binding_configuration: dict[str, object] = {}

    class BindingProbe:
        def __init__(self, **kwargs: object) -> None:
            binding_configuration.update(kwargs)

    monkeypatch.setattr(host_launcher_module, "ConversationSessionWorker", BindingProbe)
    livekit_worker = browser_configuration["worker"]
    conversation_runtime = livekit_worker._runtime  # type: ignore[attr-defined]
    conversation_runtime._binding_factory(  # type: ignore[attr-defined]
        "browser_0123456789abcdef",
        1,
        conversation_runtime._actions,  # type: ignore[attr-defined]
    )
    lifecycle_resolver = binding_configuration["evidence_lifecycle_resolver"]
    assert callable(lifecycle_resolver)
    assert lifecycle_resolver() is None
    assert binding_configuration["production_observation_recorder"] is recorder
    assert launcher.production_observations is observations
    assert launcher._providers[-1] is evidence_owner


@pytest.mark.asyncio
async def test_host_revoke_observer_publishes_terminal_capture_status() -> None:
    from hermes_realtime.client import BrowserBindingSnapshot, BrowserEventProjection
    from hermes_realtime.evidence import models as m

    projection = BrowserEventProjection(capacity=4)
    revoked, terminal = projection.reserve_capture_status_slots(2)
    observed: list[object] = []
    retained = iter((revoked, terminal))

    class Runtime:
        def take_lifecycle_status_reservation(self) -> m.ProjectionReservation:
            return next(retained)

        def reserve_browser_revoke(self, **_kwargs: object) -> object:
            return object()

        def capture_status(self, *, disclosure_digest: str) -> m.CaptureStatusV1:
            state = m.CaptureState.REVOKED_PURGING if not observed else m.CaptureState.IDLE
            return m.CaptureStatusV1(
                available=True,
                capture_state=state,
                retention_hours=24,
                consent_version=m.CONSENT_VERSION,
                disclosure_digest=disclosure_digest,
            )

        async def activate_revoke(
            self,
            _authority: object,
            *,
            timeout_seconds: float,
        ) -> m.RevokeDisposition:
            assert timeout_seconds == 2.0
            return m.RevokeDisposition.REVOKE_DURABLY_SCHEDULED

        def observe_revoke_terminal(
            self,
            callback: object,
            release_unpublished: object,
        ) -> None:
            assert callable(release_unpublished)
            observed.append(callback)

    operation = host_launcher_module._reserve_host_evidence_revoke(
        runtime=Runtime(),  # type: ignore[arg-type]
        projection=projection,
        binding=BrowserBindingSnapshot(
            participant_identity="browser_0123456789abcdef",
            binding_generation=1,
        ),
        request=m.EvidenceRevokeRequestV1(sequence=2),
    )
    response = await operation.complete()
    assert response.status == 202
    callback = observed[0]
    assert callable(callback)
    assert callback(m.RevokeDisposition.PURGE_COMPLETED) is True
    assert callback(m.RevokeDisposition.PURGE_COMPLETED) is True

    statuses = [event for event in projection.events_after(0) if event.kind == "capture_status"]
    assert [event.data["captureState"] for event in statuses] == ["revoked_purging", "idle"]


@pytest.mark.asyncio
async def test_conversation_only_launcher_aligns_foreground_queue_and_segment_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    foreground_configuration: dict[str, object] = {}
    speech_configuration: dict[str, object] = {}
    foreground_constructor = launcher_module.ForegroundTurnCoordinator
    speech_constructor = launcher_module.StreamingSpeechLoop

    def capture_foreground(**kwargs: Any) -> Any:
        foreground_configuration.update(kwargs)
        return foreground_constructor(**kwargs)

    def capture_speech(**kwargs: Any) -> Any:
        speech_configuration.update(kwargs)
        return speech_constructor(**kwargs)

    monkeypatch.setattr(launcher_module, "ForegroundTurnCoordinator", capture_foreground)
    monkeypatch.setattr(launcher_module, "StreamingSpeechLoop", capture_speech)
    monkeypatch.setattr(
        launcher_module,
        "OllamaStreamingInference",
        lambda **_kwargs: ProviderProbe([], "inference"),
    )
    monkeypatch.setattr(
        launcher_module,
        "EdgeTtsSynthesizer",
        lambda **_kwargs: ProviderProbe([], "synthesizer"),
    )
    monkeypatch.setattr(launcher_module, "FasterWhisperTranscriber", lambda **_kwargs: object())

    launcher = build_local_conversation_launcher()

    assert isinstance(launcher, LocalBrowserLauncher)
    assert (
        foreground_configuration.get("output_capacity")
        == speech_configuration.get("max_segments")
        == DEFAULT_MAX_RESPONSE_SEGMENTS
    )


@pytest.mark.parametrize("browser_host", ["127.0.0.1", "localhost", "127.1", "2130706433"])
def test_remote_host_rejects_loopback_browser_listener_before_provider_loading(
    browser_host: str,
) -> None:
    fixture_root = Path(__file__).parent / "fixtures" / "tls"

    with pytest.raises(ValueError, match="explicitly non-loopback"):
        build_local_host_launcher(
            hermes_api_bearer="b" * 32,
            livekit_url="wss://voice.example.test",
            livekit_api_key="remote-key",
            livekit_api_secret="s" * 32,
            browser_host=browser_host,
            browser_canonical_origin="https://assistant.example.test:8765",
            browser_certificate_file=fixture_root / "assistant-cert.pem",
            browser_private_key_file=fixture_root / "assistant-key.pem",
            remote_mode=True,
            allow_unsandboxed_tasks=True,
        )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--kokoro-stream-chunk-chars", "31"],
        ["--kokoro-stream-chunk-chars", "1025"],
        ["--kokoro-pronunciation", f"{'x' * 65}=spoken"],
        ["--kokoro-worker-python", "relative/python.exe"],
    ],
)
def test_host_parser_rejects_invalid_kokoro_speech_configuration(
    arguments: list[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        host_launcher_module._build_argument_parser().parse_args(arguments)

    assert raised.value.code == 2


def test_host_main_rejects_duplicate_pronunciations_before_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        host_launcher_module.sys,
        "argv",
        [
            "hermes-realtime-host",
            "--kokoro-pronunciation",
            "Hermes=Her-mees",
            "--kokoro-pronunciation",
            "HERMES=other",
        ],
    )

    async def forbidden_run(_args: object) -> None:
        raise AssertionError("invalid CLI input must not start the host")

    monkeypatch.setattr(host_launcher_module, "_run_host_cli", forbidden_run)
    with pytest.raises(SystemExit) as raised:
        host_launcher_module.main()

    assert raised.value.code == 2


def test_host_tts_defaults_are_platform_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    default_provider = host_launcher_module._default_tts_provider

    monkeypatch.setattr(host_launcher_module.sys, "platform", "win32")
    assert default_provider() == "kokoro"

    monkeypatch.setattr(host_launcher_module.sys, "platform", "linux")
    assert default_provider() == "edge"

    monkeypatch.setattr(host_launcher_module.sys, "platform", "darwin")
    assert default_provider() == "edge"


def test_local_launcher_rejects_non_loopback_livekit_before_provider_loading() -> None:
    with pytest.raises(ValueError, match="loopback"):
        build_local_conversation_launcher(livekit_url="wss://livekit.example.com")


def test_speech_timing_event_is_compact_turn_and_stream_correlated() -> None:
    chunk = SpeechChunk(
        turn_id="turn_001",
        chunk_id="kokoro_abc123",
        text="😀 Hello there",
        audio=AudioFrame(
            pcm=b"\x01\x00" * 240,
            sample_rate_hz=48_000,
            channels=1,
        ),
        word_timings=(
            WordTiming("Hello", 0, 100, 2, 7),
            WordTiming("there", 100, 240, 8, 13),
        ),
        timing_source="estimated",
    )

    assert _encode_speech_timing_event(
        chunk,
        "speech_def456",
        turn_generation=7,
    ) == {
        "turnId": "turn_001",
        "presentationTurnId": "turn_001",
        "turnGeneration": 7,
        "chunkId": "kokoro_abc123",
        "segmentId": "kokoro_abc123",
        "streamId": "speech_def456",
        "sampleRate": 48_000,
        "timingSource": "estimated",
        "timings": "3,8,0,100;9,14,100,240",
    }
    presentation_timing = _encode_speech_timing_event(
        chunk,
        "speech_def456",
        turn_generation=7,
        presentation_turn_id="turn_original",
        segment_id="segment_2",
        segment_text_offset_utf16=20,
    )
    assert presentation_timing is not None
    assert presentation_timing["turnId"] == chunk.turn_id
    assert presentation_timing["presentationTurnId"] == "turn_original"
    assert presentation_timing["chunkId"] == chunk.chunk_id
    assert presentation_timing["segmentId"] == "segment_2"
    assert presentation_timing["timings"] == "23,28,0,100;29,34,100,240"


def test_speech_timing_event_is_absent_without_trustworthy_timing() -> None:
    chunk = SpeechChunk(
        turn_id="turn_001",
        chunk_id="edge_abc123",
        text="Hello",
        audio=AudioFrame(pcm=b"\x01\x00", sample_rate_hz=48_000, channels=1),
    )

    assert _encode_speech_timing_event(chunk, "speech_def456", turn_generation=7) is None


def test_full_host_rejects_non_loopback_hermes_api_before_provider_loading() -> None:
    with pytest.raises(ValueError, match="loopback"):
        build_local_host_launcher(
            hermes_api_bearer="host-test-bearer-value-32-characters",
            hermes_api_url="https://hermes.example.com",
            allow_unsandboxed_tasks=True,
        )


def test_full_host_requires_explicit_unsandboxed_task_opt_in() -> None:
    with pytest.raises(PermissionError, match="unsandboxed"):
        build_local_host_launcher(
            hermes_api_bearer="host-test-bearer-value-32-characters",
        )


@pytest.mark.parametrize("inference_provider", ["codex", "ollama"])
@pytest.mark.parametrize("model_source", [None, "foreground", "gateway"])
def test_full_host_selects_hermes_model_source_without_changing_foreground(
    monkeypatch: pytest.MonkeyPatch,
    inference_provider: str,
    model_source: str | None,
) -> None:
    captured: list[host_launcher_module.HermesApiConfig] = []

    def capture_session(**kwargs: Any) -> None:
        captured.append(kwargs["config"])
        raise RuntimeError("captured task configuration")

    monkeypatch.setattr(host_launcher_module, "HermesApiTaskSession", capture_session)
    options = {} if model_source is None else {"hermes_model_source": model_source}
    with pytest.raises(RuntimeError, match="captured task configuration"):
        build_local_host_launcher(
            hermes_api_bearer="host-test-bearer-value-32-characters",
            inference_provider=inference_provider,
            codex_model="foreground-model",
            codex_effort="medium",
            allow_unsandboxed_tasks=True,
            **options,  # type: ignore[arg-type]
        )
    assert len(captured) == 1
    config = captured[0]
    assert type(config) is host_launcher_module.HermesApiConfig
    overrides = (
        config.run_provider, config.run_model,
        config.run_reasoning_effort, config.run_service_tier,
    )
    assert overrides == (
        ("openai-codex", "foreground-model", "medium", "priority")
        if inference_provider == "codex" and model_source != "gateway"
        else (None, None, None, None)
    )


class _ModelSourceString(str):
    pass


@pytest.mark.parametrize("model_source", [
    "unknown", "", None, True, b"gateway",
    pytest.param(_ModelSourceString("gateway"), id="string-subclass"),
])
def test_full_host_rejects_invalid_hermes_model_source_before_provider_loading(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    model_source: object,
) -> None:
    def forbidden_provider(**_kwargs: object) -> None:
        raise AssertionError("invalid model source reached provider loading")

    monkeypatch.setattr(host_launcher_module, "_build_streaming_inference", forbidden_provider)
    with pytest.raises(ValueError, match="hermes_model_source"):
        build_local_host_launcher(
            hermes_api_bearer="host-test-bearer-value-32-characters",
            hermes_model_source=model_source,  # type: ignore[arg-type]
            allow_unsandboxed_tasks=True,
        )
    assert capsys.readouterr().out.splitlines() == [
        '[hermes-model-source] {"category":"configuration_refused","count":1,"version":1}'
    ]


@pytest.mark.asyncio
async def test_qualification_no_task_composition_routes_through_real_command_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    original_router = host_launcher_module.ConversationTaskCommandRouter

    def capture_router(**kwargs: object) -> object:
        captured.update(kwargs)
        return original_router(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        host_launcher_module,
        "ConversationTaskCommandRouter",
        capture_router,
    )
    monkeypatch.setattr(
        host_launcher_module,
        "_build_streaming_transcriber",
        lambda **_kwargs: ProviderProbe([], "transcriber"),
    )
    monkeypatch.setattr(
        host_launcher_module,
        "_build_synthesizer",
        lambda **_kwargs: ProviderProbe([], "synthesizer"),
    )
    with host_launcher_module._qualification_no_task_composition():
        launcher = build_local_host_launcher(
            hermes_api_bearer=None,
            evidence_capture=True,
            evidence_database=Path("capture-v1.sqlite3"),
        )
    try:
        assert type(captured["surface"]) is host_launcher_module.ConversationWorkControlSurface
        assert captured["lifecycle_owner"] is not None
    finally:
        await launcher.close()


@pytest.mark.asyncio
async def test_qualification_no_task_composition_does_not_require_public_task_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        host_launcher_module,
        "_build_streaming_transcriber",
        lambda **_kwargs: ProviderProbe([], "transcriber"),
    )
    monkeypatch.setattr(
        host_launcher_module,
        "_build_synthesizer",
        lambda **_kwargs: ProviderProbe([], "synthesizer"),
    )
    with host_launcher_module._qualification_no_task_composition():
        launcher = build_local_host_launcher(
            hermes_api_bearer=None,
            evidence_capture=True,
            evidence_database=Path("capture-v1.sqlite3"),
        )

    await launcher.close()


def test_full_host_allows_ollama_natural_work_composition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def provider_loading(**_kwargs: object) -> object:
        raise RuntimeError("reached provider composition")

    monkeypatch.setattr(
        host_launcher_module,
        "_build_streaming_inference",
        provider_loading,
    )

    with pytest.raises(RuntimeError, match="reached provider composition"):
        build_local_host_launcher(
            hermes_api_bearer="host-test-bearer-value-32-characters",
            inference_provider="ollama",
            natural_work_tools=True,
            allow_unsandboxed_tasks=True,
        )


@pytest.mark.asyncio
async def test_full_host_explicit_commands_share_the_composed_work_surface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    original_router = host_launcher_module.ConversationTaskCommandRouter

    def capture_router(**kwargs: object) -> object:
        captured.update(kwargs)
        return original_router(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        host_launcher_module,
        "ConversationTaskCommandRouter",
        capture_router,
    )

    class TranscriberStub:
        async def push(self, _frame: AudioFrame) -> tuple[()]:
            return ()

        async def finish_utterance(self) -> None:
            return None

        async def cancel(self) -> None:
            return None

    monkeypatch.setattr(
        host_launcher_module,
        "FasterWhisperTranscriber",
        lambda **_kwargs: TranscriberStub(),
    )
    monkeypatch.setattr(
        host_launcher_module,
        "_build_synthesizer",
        lambda **_kwargs: ProviderProbe([], "synthesizer"),
    )
    launcher = build_local_host_launcher(
        hermes_api_bearer="host-test-bearer-value-32-characters",
        inference_provider="ollama",
        stt_provider="faster-whisper",
        tts_provider="edge",
        allow_unsandboxed_tasks=True,
    )
    try:
        surface = captured["surface"]
        assert type(surface) is host_launcher_module.ConversationWorkControlSurface
        assert "controller" not in captured
        close_owner = next(
            provider for provider in launcher._providers if hasattr(provider, "_owners")
        )
        assert close_owner._owners[1] is surface
    finally:
        await launcher.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("lookup_policy,web_contract", [
    (None, None), ("ordinary-lookup/v1", None), (None, "hermes.web-evidence/v1"),
])
async def test_full_host_hands_its_hermes_run_record_to_the_task_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    lookup_policy: str | None,
    web_contract: str | None,
) -> None:
    class TranscriberStub:
        async def push(self, _frame: AudioFrame) -> tuple[()]:
            return ()

        async def finish_utterance(self) -> None:
            return None

        async def cancel(self) -> None:
            return None

    monkeypatch.setattr(
        host_launcher_module,
        "FasterWhisperTranscriber",
        lambda **_kwargs: TranscriberStub(),
    )
    monkeypatch.setattr(
        host_launcher_module,
        "_build_synthesizer",
        lambda **_kwargs: ProviderProbe([], "synthesizer"),
    )
    record = tmp_path / "state" / "hermes-runs-v1.json"
    launcher = build_local_host_launcher(
        hermes_api_bearer="host-test-bearer-value-32-characters",
        inference_provider="ollama",
        stt_provider="faster-whisper",
        tts_provider="edge",
        allow_unsandboxed_tasks=True,
        hermes_run_record=record,
        hermes_lookup_policy=lookup_policy,
        hermes_web_evidence_contract=web_contract,
    )
    try:
        close_owner = next(
            provider for provider in launcher._providers if hasattr(provider, "_owners")
        )
        task_session = close_owner._owners[3]
        assert type(task_session) is host_launcher_module.HermesApiTaskSession
        assert task_session._run_record_path == record
        assert task_session._config.lookup_policy == lookup_policy
        assert task_session._config.web_evidence_contract == web_contract
    finally:
        await launcher.close()


@pytest.mark.parametrize("record", ["hermes-runs-v1.json", b"hermes-runs-v1.json"])
def test_full_host_rejects_a_hermes_run_record_that_is_not_a_path(record: object) -> None:
    with pytest.raises(TypeError, match="hermes_run_record"):
        build_local_host_launcher(
            hermes_api_bearer="host-test-bearer-value-32-characters",
            allow_unsandboxed_tasks=True,
            hermes_run_record=record,  # type: ignore[arg-type]
        )


def test_qualification_no_task_composition_rejects_web_evidence_selection() -> None:
    with (
        host_launcher_module._qualification_no_task_composition(),
        pytest.raises(ValueError, match="web evidence contract"),
    ):
        build_local_host_launcher(
            hermes_api_bearer=None, hermes_web_evidence_contract="hermes.web-evidence/v1",
        )


def test_qualification_no_task_composition_rejects_a_hermes_run_record() -> None:
    with (
        host_launcher_module._qualification_no_task_composition(),
        pytest.raises(ValueError, match="run record"),
    ):
        build_local_host_launcher(
            hermes_api_bearer=None,
            hermes_run_record=Path("hermes-runs-v1.json"),
        )


@pytest.mark.parametrize("tail", ["voice-tail-v1.json", b"voice-tail-v1.json"])
def test_full_host_rejects_a_voice_tail_that_is_not_a_path(tail: object) -> None:
    with pytest.raises(TypeError, match="voice_tail"):
        build_local_host_launcher(
            hermes_api_bearer="host-test-bearer-value-32-characters",
            allow_unsandboxed_tasks=True,
            voice_tail=tail,  # type: ignore[arg-type]
        )


def test_qualification_no_task_composition_rejects_a_voice_tail() -> None:
    with (
        host_launcher_module._qualification_no_task_composition(),
        pytest.raises(ValueError, match="voice tail"),
    ):
        build_local_host_launcher(
            hermes_api_bearer=None,
            voice_tail=Path("voice-tail-v1.json"),
        )


class _FullHostHarness:
    """Compose the real full host with only transport and providers replaced."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        settlement: object | None = None,
        preflight_error: BaseException | None = None,
    ) -> None:
        from hermes_realtime.integration.voice_tail import VoiceTailWriter

        self.preflight_terminal_task_count: int | None = None
        self.events: list[str] = []
        self.announced: list[tuple[str, str]] = []
        self.announce_results: list[bool] = []
        self.speech: StreamingSpeechLoop | None = None
        self.recorded_inputs: list[object] = []
        self.preflight_rows: list[tuple[str, str, bool]] | None = None
        self.context: ConversationContextStore | None = None
        self.browser: dict[str, Any] = {}
        self.conversation: dict[str, Any] = {}
        self.router: dict[str, Any] = {}
        self.bindings: list[dict[str, Any]] = []
        harness = self
        events = self.events

        class RecordingTail(VoiceTailWriter):
            async def open(self, store: ConversationContextStore) -> None:
                events.append("tail:open")
                await super().open(store)

            async def close(self) -> None:
                events.append("tail:close")
                await super().close()

        action_constructor = host_launcher_module.ConversationUpdateExecutor
        speech_constructor = host_launcher_module.StreamingSpeechLoop

        # The composition checks exact types, so record on the real instances.
        def recording_actions(**kwargs: Any) -> ConversationUpdateExecutor:
            actions = action_constructor(**kwargs)
            close_actions = actions.close

            async def close() -> None:
                await close_actions()
                events.append("actions:closed")

            actions.close = close  # type: ignore[method-assign]
            return actions

        def recording_speech(**kwargs: Any) -> StreamingSpeechLoop:
            speech = speech_constructor(**kwargs)
            harness.speech = speech
            record_input = speech.record_user_input

            async def announce(turn_id: str, text: str, *, floor_refusal=None) -> bool:
                harness.announced.append((turn_id, text))
                results = harness.announce_results
                if not results:
                    return True
                result = results.pop(0)
                if not result:
                    speech._refuse_idle_floor_hold(floor_refusal)
                return result

            async def record_user_input(transcript: Transcript) -> None:
                harness.recorded_inputs.append(transcript)
                await record_input(transcript)

            speech.announce = announce  # type: ignore[method-assign]
            speech.record_user_input = record_user_input  # type: ignore[method-assign]
            return speech

        class RuntimeStub:
            async def start(self) -> str:
                events.append("runtime:start")
                return "http://127.0.0.1:8765/#bootstrap=private"

            async def close_ingress(self) -> None:
                return None

            async def close(self) -> None:
                return None

        def capture_browser(**kwargs: Any) -> RuntimeStub:
            harness.browser.update(kwargs)
            return RuntimeStub()

        class ConversationStub:
            def __init__(self, **kwargs: Any) -> None:
                harness.conversation.update(kwargs)

            async def activate_media(self, **_kwargs: object) -> None:
                return None

        class LiveKitWorkerStub:
            active_generation = 1

            def __init__(self, **_kwargs: object) -> None:
                return None

        class BindingProbe:
            def __init__(self, **kwargs: Any) -> None:
                harness.bindings.append(kwargs)

        async def fake_preflight(*, task_session: Any, surface: Any, **_kwargs: object) -> None:
            events.append("preflight")
            harness.context = surface._context
            harness.preflight_rows = [
                (message.role, message.text, message.interrupted)
                for message in surface._context.snapshot().messages
            ]
            harness.preflight_terminal_task_count = (
                surface._context.snapshot().terminal_task_count
            )
            if preflight_error is not None:
                raise preflight_error
            if settlement is not None:
                task_session._restart_settlement = settlement

        async def no_peer(*_args: object, **_kwargs: object) -> None:
            return None

        original_router = host_launcher_module.ConversationTaskCommandRouter

        def capture_router(**kwargs: Any) -> object:
            harness.router.update(kwargs)
            return original_router(**kwargs)

        class TranscriberStub:
            async def push(self, _frame: AudioFrame) -> tuple[()]:
                return ()

            async def finish_utterance(self) -> None:
                return None

            async def cancel(self) -> None:
                return None

        monkeypatch.setattr(host_launcher_module, "VoiceTailWriter", RecordingTail)
        monkeypatch.setattr(host_launcher_module, "ConversationUpdateExecutor", recording_actions)
        monkeypatch.setattr(host_launcher_module, "StreamingSpeechLoop", recording_speech)
        monkeypatch.setattr(host_launcher_module, "BrowserClientRuntime", capture_browser)
        monkeypatch.setattr(
            host_launcher_module, "ReconnectSafeConversationWorker", ConversationStub
        )
        monkeypatch.setattr(host_launcher_module, "LiveKitConversationWorker", LiveKitWorkerStub)
        monkeypatch.setattr(host_launcher_module, "ConversationSessionWorker", BindingProbe)
        monkeypatch.setattr(host_launcher_module, "ConversationTaskCommandRouter", capture_router)
        monkeypatch.setattr(host_launcher_module, "_run_full_host_preflight", fake_preflight)
        monkeypatch.setattr(host_launcher_module.LiveKitRoomPeer, "connect", no_peer)
        monkeypatch.setattr(host_launcher_module.LiveKitRoomPeer, "disconnect", no_peer)
        monkeypatch.setattr(
            host_launcher_module, "FasterWhisperTranscriber", lambda **_kwargs: TranscriberStub()
        )
        monkeypatch.setattr(
            host_launcher_module,
            "_build_synthesizer",
            lambda **_kwargs: ProviderProbe([], "synthesizer"),
        )
        monkeypatch.setattr(
            host_launcher_module,
            "_build_voice_activity_detector",
            lambda **_kwargs: type("VadProbe", (), {"required_pre_roll_frames": 1})(),
        )

    def build(self, **kwargs: Any) -> LocalBrowserLauncher:
        return build_local_host_launcher(
            hermes_api_bearer="host-test-bearer-value-32-characters",
            inference_provider="ollama",
            stt_provider="faster-whisper",
            tts_provider="edge",
            allow_unsandboxed_tasks=True,
            **kwargs,
        )


@pytest.mark.asyncio
async def test_configured_context_refuses_a_provider_without_ollama_identity(monkeypatch, capsys):
    harness = _FullHostHarness(monkeypatch)
    configured = False

    class OtherInference:
        async def configure_context(self, requested):
            nonlocal configured
            configured = True

        async def cancel(self, turn_id):
            pass

        async def close(self):
            pass

    monkeypatch.setattr(host_launcher_module, "_build_streaming_inference",
                        lambda **kwargs: OtherInference())
    launcher = harness.build(ollama_num_ctx=4096)
    try:
        with pytest.raises(TypeError, match="exact Ollama"):
            await launcher.start()
        assert not configured
        assert capsys.readouterr().out.splitlines() == [
            '[ollama-context] {"version":1,"category":"configuration_refused"}'
        ]
    finally:
        await launcher.close()


@pytest.mark.asyncio
async def test_full_host_context_setting_precedes_warmup_and_browser_publication(monkeypatch):
    import io

    import hermes_realtime.providers.ollama as ollama_module
    from hermes_realtime.conversation import ConversationContextSnapshot, ConversationMessage
    from hermes_realtime.providers.ollama_models import OllamaModelClient

    harness = _FullHostHarness(monkeypatch)
    bodies = []
    metadata_calls = []
    digest = "a" * 64

    async def metadata(endpoint, body):
        metadata_calls.append(endpoint)
        if endpoint == "version":
            payload = {"version": "0.34.4"}
        elif endpoint == "show":
            payload = {"capabilities": ["completion"], "details": {"format": "gguf"},
                "model_info": {
                "general.architecture": "synthetic", "synthetic.context_length": 4096}}
        else:
            payload = {"models": [{"name": "synthetic:latest", "model": "synthetic:latest",
                "digest": digest, "context_length": 4096, "details": {"format": "gguf"}}]}
        return json.dumps(payload).encode()

    client = OllamaModelClient(base_url="http://127.0.0.1:11434", read_request=metadata)

    def generate(request, timeout):
        bodies.append(json.loads(request.data))
        return io.BytesIO(b'{"message":{"content":"Ready."},"done":true}\n')

    inference = ollama_module.OllamaStreamingInference(
        base_url="http://127.0.0.1:11434", model="synthetic:latest", open_request=generate,
        metadata_client=client)
    monkeypatch.setattr(
        host_launcher_module, "_build_streaming_inference", lambda **kwargs: inference)

    async def warmup(**kwargs):
        snapshot = ConversationContextSnapshot(revision=0,
            messages=(ConversationMessage("user", "Synthetic readiness."),), active_tasks=())
        assert [part async for part in inference.stream(snapshot, turn_id="turn_preflight")]

    monkeypatch.setattr(host_launcher_module, "_run_full_host_preflight", warmup)
    launcher = harness.build(ollama_model="synthetic:latest", ollama_num_ctx=4096)
    configuration = harness.browser["model_configuration"]
    with pytest.raises(RuntimeError, match="not been configured"):
        configuration.public_data()
    try:
        await launcher.start()
        assert bodies[0]["options"] == {"num_ctx": 4096}
        assert metadata_calls == ["version", "tags", "tags", "show", "tags", "tags", "ps"]
        assert configuration.public_data() == {
            "authentication": "local", "contextWindowTokens": None, "effort": None,
            "model": "synthetic:latest", "provider": "ollama", "reportsTokenUsage": False,
            "transport": "local-http", "version": 2, "modelDigest": digest,
            "requestedContextTokens": 4096, "advertisedContextTokens": 4096,
            "effectiveContextTokens": 4096,
        }
    finally:
        await launcher.close()


@pytest.mark.asyncio
async def test_full_host_restores_the_voice_tail_before_preflight_and_closes_it_after_actions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.conversation import ConversationMessage, DurableConversation
    from hermes_realtime.integration.run_record import write_run_record
    from hermes_realtime.integration.voice_tail import parse_voice_tail

    tail = DurableConversation(
        messages=(
            ConversationMessage("user", "Earlier question"),
            ConversationMessage("assistant", "Earlier answer", interrupted=True),
        ),
        prior_work=True,
    )
    path = tmp_path / "state" / "voice-tail-v1.json"
    # A version-1 tail, as the previous release wrote it: it migrates on the first write.
    legacy = {
        "messages": [
            {"interrupted": m.interrupted, "role": m.role, "text": m.text} for m in tail.messages
        ],
        "prior_work": True,
        "version": 1,
    }
    write_run_record(path, json.dumps(legacy).encode("utf-8"))
    harness = _FullHostHarness(monkeypatch)
    launcher = harness.build(voice_tail=path)

    await launcher.start()
    try:
        assert harness.events == ["tail:open", "preflight", "runtime:start"]
        assert harness.preflight_rows == [
            ("user", "Earlier question", False),
            ("assistant", "Earlier answer", True),
        ]
        # Work from before the restart is ended history before the first turn.
        assert harness.preflight_terminal_task_count == 1
        assert harness.context is not None
        assert harness.context.snapshot().active_tasks == ()
        harness.context.record_user_transcript(Transcript(text="Later question", final=True))
    finally:
        await launcher.close()

    restored = parse_voice_tail(path.read_bytes(), max_messages=16, max_item_chars=1024)
    assert restored is not None
    assert restored.conversation == DurableConversation(
        messages=(*tail.messages, ConversationMessage("user", "Later question")),
        prior_work=True,
    )


def _recording_sender(monkeypatch: pytest.MonkeyPatch, events: list[str]) -> list[object]:
    from hermes_realtime.integration.voice_archive import VoiceArchiveSender
    from hermes_realtime.integration.voice_memory import VoiceMemoryReceiver
    from hermes_realtime.integration.voice_review import VoiceReviewSender

    connectors: list[object] = []

    class RecordingSender(VoiceArchiveSender):
        def start(self) -> None:
            events.append("archive:start")
            super().start()

        async def close(self) -> None:
            events.append("archive:close")
            await super().close()

    class RecordingReviewSender(VoiceReviewSender):
        def start(self) -> None:
            events.append("review:start")
            super().start()

        async def close(self) -> None:
            events.append("review:close")
            await super().close()

    class RecordingMemoryReceiver(VoiceMemoryReceiver):
        def start(self) -> None:
            events.append("memory:start")
            super().start()

        async def close(self) -> None:
            events.append("memory:close")
            await super().close()

    def connector(*, host: str, port: int, token: str) -> object:
        connectors.append((host, port, token))

        async def unreachable() -> object:
            raise ConnectionRefusedError("no companion in this test")

        return unreachable

    from hermes_realtime.integration import voice_archive as voice_archive_module
    from hermes_realtime.integration import voice_forget as voice_forget_module
    from hermes_realtime.integration import voice_review as voice_review_module

    # The harness records on a tail subclass; the sender checks the exact type it gets.
    monkeypatch.setattr(
        voice_archive_module, "VoiceTailWriter", host_launcher_module.VoiceTailWriter
    )
    monkeypatch.setattr(
        voice_forget_module, "VoiceTailWriter", host_launcher_module.VoiceTailWriter
    )
    monkeypatch.setattr(
        voice_review_module, "VoiceTailWriter", host_launcher_module.VoiceTailWriter
    )
    monkeypatch.setattr(host_launcher_module, "VoiceArchiveSender", RecordingSender)
    monkeypatch.setattr(host_launcher_module, "VoiceReviewSender", RecordingReviewSender)
    monkeypatch.setattr(host_launcher_module, "VoiceMemoryReceiver", RecordingMemoryReceiver)
    monkeypatch.setattr(host_launcher_module, "bridge_connector", connector)
    monkeypatch.setattr(host_launcher_module, "review_connector", connector)
    monkeypatch.setattr(host_launcher_module, "memory_connector", connector)
    monkeypatch.setattr(host_launcher_module, "forget_connector", _pending_forget_connector)
    return connectors


async def _offer(harness: Any) -> None:
    """Let one batch leave the host, so the companion may hold the current binding."""
    assert harness.context is not None
    harness.context.record_user_transcript(
        Transcript(text="said before the delete", final=True)
    )
    writer = harness.context._on_change.__self__
    await asyncio.wait_for(writer.next_batch(), 5)


async def _negotiated(harness: Any) -> None:
    """Wait until the forget sender's link has negotiated ``voice_forget``."""
    async with asyncio.timeout(2):
        while harness.browser["voice_delete_status"]() == "unavailable":
            await asyncio.sleep(0.01)


def _pending_forget_connector(*, host: str, port: int, token: str) -> object:
    """A companion that negotiates ``voice_forget`` and keeps every delete pending."""
    from hermes_realtime.protocol import (
        VOICE_FORGET_CAPABILITY,
        VoiceForgetAckEvent,
        VoiceForgetEvent,
    )

    del host, port, token

    class Link:
        capabilities = frozenset({VOICE_FORGET_CAPABILITY})

        async def forget(self, event: VoiceForgetEvent) -> VoiceForgetAckEvent:
            return VoiceForgetAckEvent(
                protocol_version="0.3", type="voice_forget_ack",
                conversation_id=event.conversation_id, generation=event.generation,
                state="pending",
            )

        async def close(self) -> None:
            pass

    async def connect() -> Link:
        return Link()

    return connect


@pytest.mark.asyncio
async def test_voice_delete_memory_close_failure_preserves_old_tail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint

    harness = _FullHostHarness(monkeypatch)
    _recording_sender(monkeypatch, harness.events)
    memory_base = host_launcher_module.VoiceMemoryReceiver
    receivers: list[Any] = []

    class MemoryReceiver(memory_base):
        fail_next_close = False

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            receivers.append(self)

        async def close(self) -> None:
            if self.fail_next_close:
                self.fail_next_close = False
                raise RuntimeError("synthetic memory shutdown failure")
            await super().close()

    class ConversationStub:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def suppress_audio_input(self, **_kwargs: Any) -> object:
            return object()

        async def quiesce_for_delete(self, **_kwargs: Any) -> None:
            pass

        async def resume_audio_input(self, _token: object) -> bool:
            return True

        def release_suppressed_input_after_clear(self, _token: object) -> bool:
            return True

    monkeypatch.setattr(host_launcher_module, "VoiceMemoryReceiver", MemoryReceiver)
    monkeypatch.setattr(host_launcher_module, "ReconnectSafeConversationWorker", ConversationStub)
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json", voice_companion=endpoint)
    await launcher.start()
    try:
        assert harness.context is not None
        harness.context.record_user_transcript(Transcript(text="old conversation", final=True))
        assert receivers
        receivers[0].fail_next_close = True
        await _negotiated(harness)
        delete = harness.browser["delete_voice_conversation"]
        with pytest.raises(RuntimeError, match="memory shutdown failure"):
            await delete("browser_0123456789abcdef", 1)
        assert harness.context.snapshot().messages
        projection = harness.browser["projection"]
        assert [event.kind for event in projection._events].count(
            "voice_conversation_cleared"
        ) == 0
        assert not projection._voice_clear_reservations

        await _offer(harness)
        assert await delete("browser_0123456789abcdef", 1) == "pending"
        assert harness.context.snapshot().messages == ()
        assert [event.kind for event in projection._events].count(
            "voice_conversation_cleared"
        ) == 1
        assert not projection._voice_clear_reservations
        # The pending delete never blocks the next one; the new conversation is cleared too.
        await _offer(harness)
        assert await delete("browser_0123456789abcdef", 1) == "pending"
        assert [event.kind for event in projection._events].count(
            "voice_conversation_cleared"
        ) == 2
    finally:
        await launcher.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("successor_generation", "projection_failure"),
    [(False, False), (True, False), (False, True)],
)
async def test_cancelled_voice_delete_restarts_memory_and_fences_old_browser_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    successor_generation: bool,
    projection_failure: bool,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint

    harness = _FullHostHarness(monkeypatch)
    _recording_sender(monkeypatch, harness.events)

    class ConversationStub:
        instance: ConversationStub | None = None

        def __init__(self, **_kwargs: Any) -> None:
            self.suppressed = False
            self.resumes = 0
            self.admitted: list[str] = []
            ConversationStub.instance = self

        async def suppress_audio_input(self, **_kwargs: Any) -> object:
            assert _kwargs["suppress_typed"] is True
            self.suppressed = True
            return object()

        async def quiesce_for_delete(self, **_kwargs: Any) -> None:
            pass

        async def resume_audio_input(self, _token: object) -> bool:
            self.suppressed = False
            self.resumes += 1
            return True

        def release_suppressed_input_after_clear(self, _token: object) -> bool:
            self.suppressed = False
            self.resumes += 1
            return True

        def admit_input(self, source: str) -> bool:
            if self.suppressed:
                return False
            self.admitted.append(source)
            return True

    monkeypatch.setattr(host_launcher_module, "ReconnectSafeConversationWorker", ConversationStub)
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json", voice_companion=endpoint)
    await launcher.start()
    try:
        assert harness.context is not None
        writer = harness.context._on_change.__self__  # type: ignore[union-attr]
        async with asyncio.timeout(2):
            while writer._written_version < writer._version:
                await asyncio.sleep(0.01)
        await _offer(harness)
        original_write = writer._write
        entered = asyncio.Event()
        release = asyncio.Event()

        async def delayed_write(data: bytes) -> None:
            if (
                writer.pending_deletes
                and writer._written_version < writer._forget_version
            ):
                entered.set()
                await release.wait()
            await original_write(data)

        writer._write = delayed_write
        projection = harness.browser["projection"]
        projection._capacity = len(projection._events) + 2
        await _negotiated(harness)
        delete = harness.browser["delete_voice_conversation"]
        operation = asyncio.create_task(delete("browser_0123456789abcdef", 1))
        await asyncio.wait_for(entered.wait(), 2)
        assert writer.pending_deletes
        projection.publish("notification_queued", {})
        assert projection.publish_advisory("playback_silenced", {}) is None
        operation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await operation
        assert ConversationStub.instance is not None
        typed_before_clear = ConversationStub.instance.admit_input("typed before durable clear")
        microphone_before_clear = ConversationStub.instance.admit_input(
            "microphone before durable clear"
        )
        resumes_before_clear = ConversationStub.instance.resumes
        assert len(projection._voice_clear_reservations) == 1
        if successor_generation:
            monkeypatch.setattr(
                host_launcher_module.LiveKitConversationWorker, "active_generation", 2
            )
        if projection_failure:
            def refuse_clear(_reservation: object) -> None:
                raise RuntimeError("synthetic projection failure")

            monkeypatch.setattr(projection, "publish_voice_clear", refuse_clear)
        release.set()
        async with asyncio.timeout(2):
            while writer._written_version < writer._forget_version:
                await asyncio.sleep(0.01)
        assert [event.kind for event in projection._events].count(
            "voice_conversation_cleared"
        ) == (0 if projection_failure else 1)  # a successor worker still sees the clear
        assert len(projection._voice_clear_reservations) == int(projection_failure)
        assert not typed_before_clear
        assert not microphone_before_clear
        assert resumes_before_clear == 0
        assert ConversationStub.instance.suppressed is projection_failure
        assert ConversationStub.instance.resumes == int(not projection_failure)
        if not projection_failure:
            assert ConversationStub.instance.admit_input("typed after durable clear")
            assert ConversationStub.instance.admit_input("microphone after durable clear")
            assert ConversationStub.instance.admitted == [
                "typed after durable clear", "microphone after durable clear"
            ]
    finally:
        release.set()
        await launcher.close()


def _forget_connector_offering(capabilities: frozenset[str], state: str) -> object:
    from hermes_realtime.protocol import VoiceForgetAckEvent, VoiceForgetEvent

    def connector(*, host: str, port: int, token: str) -> object:
        del host, port, token

        class Link:
            def __init__(self) -> None:
                self.capabilities = capabilities

            async def forget(self, event: VoiceForgetEvent) -> VoiceForgetAckEvent:
                return VoiceForgetAckEvent(
                    protocol_version="0.3", type="voice_forget_ack",
                    conversation_id=event.conversation_id, generation=event.generation,
                    state=state,
                )

            async def close(self) -> None:
                pass

        async def connect() -> Link:
            return Link()

        return connect

    return connector


class _DeleteConversationStub:
    def __init__(self, **_kwargs: Any) -> None:
        pass

    async def suppress_audio_input(self, **_kwargs: Any) -> object:
        return object()

    async def quiesce_for_delete(self, **_kwargs: Any) -> None:
        pass

    async def resume_audio_input(self, _token: object) -> bool:
        return True

    def release_suppressed_input_after_clear(self, _token: object) -> bool:
        return True


@pytest.mark.asyncio
async def test_voice_delete_is_offered_only_when_voice_forget_is_negotiated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint

    harness = _FullHostHarness(monkeypatch)
    _recording_sender(monkeypatch, harness.events)
    connected = asyncio.Event()
    without = _forget_connector_offering(frozenset({"voice_archive"}), "complete")

    def observed(**kwargs: Any) -> Any:
        connect = without(**kwargs)  # type: ignore[operator]

        async def wrapped() -> Any:
            connected.set()
            return await connect()

        return wrapped

    monkeypatch.setattr(host_launcher_module, "forget_connector", observed)
    monkeypatch.setattr(
        host_launcher_module, "ReconnectSafeConversationWorker", _DeleteConversationStub
    )
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json", voice_companion=endpoint)
    await launcher.start()
    try:
        assert harness.context is not None
        harness.context.record_user_transcript(Transcript(text="kept", final=True))
        await asyncio.wait_for(connected.wait(), 2)
        assert harness.browser["voice_delete_status"]() == "unavailable"
        with pytest.raises(RuntimeError, match="unavailable"):
            await harness.browser["delete_voice_conversation"]("browser_0123456789abcdef", 1)
        assert harness.context.snapshot().messages
    finally:
        await launcher.close()


@pytest.mark.asyncio
async def test_a_recorded_delete_reads_unavailable_without_a_capable_link_and_stays_recorded(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint
    from hermes_realtime.integration.voice_deletes import (
        VoiceDeletes,
        parse_voice_deletes,
        voice_deletes_bytes,
    )

    harness = _FullHostHarness(monkeypatch)
    _recording_sender(monkeypatch, harness.events)
    monkeypatch.setattr(
        host_launcher_module,
        "forget_connector",
        _forget_connector_offering(frozenset({"voice_archive"}), "complete"),
    )
    (tmp_path / "voice-tail-v1.deletes.json").write_bytes(
        voice_deletes_bytes(VoiceDeletes(pending=(("old", 0),)))
    )
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json", voice_companion=endpoint)
    await launcher.start()
    try:
        # The host would refuse a delete, so the control is not offered.
        assert harness.browser["voice_delete_status"]() == "unavailable"
    finally:
        await launcher.close()
    recorded = parse_voice_deletes((tmp_path / "voice-tail-v1.deletes.json").read_bytes())
    assert recorded is not None and recorded.pending == (("old", 0),)


@pytest.mark.asyncio
async def test_a_completed_delete_is_not_reported_for_an_unrelated_conversation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint
    from hermes_realtime.integration.voice_deletes import VoiceDeletes, voice_deletes_bytes

    harness = _FullHostHarness(monkeypatch)
    _recording_sender(monkeypatch, harness.events)
    # A delete completed, then the tail was lost: the fresh conversation did not replace it.
    (tmp_path / "voice-tail-v1.deletes.json").write_bytes(
        voice_deletes_bytes(VoiceDeletes(outcome=("old", 0)))
    )
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json", voice_companion=endpoint)
    await launcher.start()
    try:
        await _negotiated(harness)
        assert harness.browser["voice_delete_status"]() == "idle"
    finally:
        await launcher.close()


@pytest.mark.asyncio
async def test_voice_delete_reports_pending_then_complete_for_the_replaced_conversation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint

    harness = _FullHostHarness(monkeypatch)
    _recording_sender(monkeypatch, harness.events)
    from hermes_realtime.protocol import VOICE_FORGET_CAPABILITY

    monkeypatch.setattr(
        host_launcher_module,
        "forget_connector",
        _forget_connector_offering(frozenset({VOICE_FORGET_CAPABILITY}), "complete"),
    )
    monkeypatch.setattr(
        host_launcher_module, "ReconnectSafeConversationWorker", _DeleteConversationStub
    )
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json", voice_companion=endpoint)
    await launcher.start()
    try:
        await _negotiated(harness)
        status = harness.browser["voice_delete_status"]
        assert status() == "idle"
        assert await harness.browser["delete_voice_conversation"](
            "browser_0123456789abcdef", 1
        ) in {"pending", "complete"}
        async with asyncio.timeout(2):
            while status() != "complete":
                await asyncio.sleep(0.01)
    finally:
        await launcher.close()


@pytest.mark.asyncio
async def test_voice_delete_is_unavailable_while_evidence_capture_keeps_a_copy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint

    harness = _FullHostHarness(monkeypatch)
    _recording_sender(monkeypatch, harness.events)
    monkeypatch.setattr(
        host_launcher_module, "ReconnectSafeConversationWorker", _DeleteConversationStub
    )
    senders: list[Any] = []

    class RecordingForgetSender(host_launcher_module.VoiceForgetSender):  # type: ignore[misc]
        def start(self) -> None:
            senders.append(self)
            super().start()

    monkeypatch.setattr(host_launcher_module, "VoiceForgetSender", RecordingForgetSender)
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(
        voice_tail=tmp_path / "voice-tail-v1.json",
        voice_companion=endpoint,
        evidence_capture=True,
        evidence_database=tmp_path / "capture-v1.sqlite3",
    )
    await launcher.start()
    try:
        # The companion does offer voice_forget; only the spool's copy withholds the control.
        async with asyncio.timeout(2):
            while not senders[0].negotiated:
                await asyncio.sleep(0.01)
        assert harness.browser["voice_delete_status"]() == "unavailable"
        with pytest.raises(RuntimeError, match="unavailable"):
            await harness.browser["delete_voice_conversation"]("browser_0123456789abcdef", 1)
    finally:
        await launcher.close()


@pytest.mark.asyncio
async def test_an_unreadable_delete_record_reports_unknown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint

    harness = _FullHostHarness(monkeypatch)
    _recording_sender(monkeypatch, harness.events)
    monkeypatch.setattr(
        host_launcher_module, "ReconnectSafeConversationWorker", _DeleteConversationStub
    )
    (tmp_path / "voice-tail-v1.deletes.json").write_bytes(b"garbage")
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json", voice_companion=endpoint)
    await launcher.start()
    try:
        await _negotiated(harness)
        assert harness.browser["voice_delete_status"]() == "unknown"
        # A later delete that completes never hides that earlier intents were lost.
        assert await harness.browser["delete_voice_conversation"](
            "browser_0123456789abcdef", 1
        ) == "complete"
        assert harness.browser["voice_delete_status"]() == "unknown"
    finally:
        await launcher.close()


@pytest.mark.asyncio
async def test_a_delete_of_a_conversation_never_archived_reports_complete(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint

    harness = _FullHostHarness(monkeypatch)
    _recording_sender(monkeypatch, harness.events)
    monkeypatch.setattr(
        host_launcher_module, "ReconnectSafeConversationWorker", _DeleteConversationStub
    )
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json", voice_companion=endpoint)
    await launcher.start()
    try:
        await _negotiated(harness)
        # No batch ever left the host, so no companion can hold it: nothing to wait for.
        assert await harness.browser["delete_voice_conversation"](
            "browser_0123456789abcdef", 1
        ) == "complete"
        assert harness.browser["voice_delete_status"]() == "complete"
    finally:
        await launcher.close()


@pytest.mark.asyncio
async def test_a_failed_delete_restarts_the_memory_receiver_it_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint

    harness = _FullHostHarness(monkeypatch)
    _recording_sender(monkeypatch, harness.events)
    monkeypatch.setattr(
        host_launcher_module, "ReconnectSafeConversationWorker", _DeleteConversationStub
    )

    async def refused(*_args: object, **_kwargs: object) -> tuple[str, int]:
        raise RuntimeError("synthetic delete refusal")

    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json", voice_companion=endpoint)
    await launcher.start()
    try:
        await _negotiated(harness)
        assert harness.context is not None
        writer = harness.context._on_change.__self__  # type: ignore[union-attr]
        monkeypatch.setattr(writer, "request_forget", refused)
        with pytest.raises(RuntimeError, match="synthetic delete refusal"):
            await harness.browser["delete_voice_conversation"]("browser_0123456789abcdef", 1)
        # The delete's close, then the restart's rebind: it settles and starts again.
        assert harness.events.count("memory:close") == 2
        assert harness.events.count("memory:start") == 2
    finally:
        await launcher.close()


@pytest.mark.asyncio
async def test_a_delete_whose_memory_close_fails_still_restarts_the_receiver(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint

    harness = _FullHostHarness(monkeypatch)
    _recording_sender(monkeypatch, harness.events)
    monkeypatch.setattr(
        host_launcher_module, "ReconnectSafeConversationWorker", _DeleteConversationStub
    )
    receiver_type = host_launcher_module.VoiceMemoryReceiver
    real_close = receiver_type.close
    failures = [True]

    async def close(self: Any) -> None:
        if failures and failures.pop():
            # Close has already cancelled the receiver when its wait is cut short.
            assert self._task is not None
            self._task.cancel()
            raise RuntimeError("memory receiver did not stop before close timeout")
        await real_close(self)

    monkeypatch.setattr(receiver_type, "close", close)
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json", voice_companion=endpoint)
    await launcher.start()
    try:
        await _negotiated(harness)
        with pytest.raises(RuntimeError, match="close timeout"):
            await harness.browser["delete_voice_conversation"]("browser_0123456789abcdef", 1)
        assert harness.events.count("memory:start") == 2
    finally:
        await launcher.close()


@pytest.mark.asyncio
async def test_full_host_archives_through_the_companion_after_the_tail_opens(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint

    harness = _FullHostHarness(monkeypatch)
    connectors = _recording_sender(monkeypatch, harness.events)
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json", voice_companion=endpoint)

    await launcher.start()
    try:
        assert harness.events == [
            "tail:open",
            "archive:start",
            "review:start",
            "memory:start",
            "preflight",
            "runtime:start",
        ]
        assert connectors == [
            ("127.0.0.1", 8766, "companion-token-with-enough-entropy"),
            ("127.0.0.1", 8766, "companion-token-with-enough-entropy"),
            ("127.0.0.1", 8766, "companion-token-with-enough-entropy"),
        ]
    finally:
        await launcher.close()

    # The sender stops before the tail's final write.
    assert harness.events[6:] == [
        "actions:closed",
        "memory:close",
        "archive:close",
        "review:close",
        "tail:close",
    ]


@pytest.mark.asyncio
async def test_full_host_review_idle_waits_for_inbound_voice_to_end(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint
    from hermes_realtime.integration.voice_review import VoiceReviewSender

    harness = _FullHostHarness(monkeypatch)
    _recording_sender(monkeypatch, harness.events)
    idle_checks: list[Any] = []

    class CapturingReviewSender(VoiceReviewSender):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            idle_checks.append(kwargs["idle_allowed"])
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(host_launcher_module, "VoiceReviewSender", CapturingReviewSender)
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json", voice_companion=endpoint)

    await launcher.start()
    try:
        assert len(idle_checks) == 1
        idle_allowed = idle_checks[0]
        assert idle_allowed()

        await harness.browser["activate_media"]("browser_0123456789abcdef", 1, 1)
        harness.conversation["binding_factory"](
            "browser_0123456789abcdef", 1, harness.conversation["actions"]
        )
        inbound_activity = harness.bindings[-1]["on_voice_activity"]
        inbound_activity(True)
        assert not idle_allowed()
        inbound_activity(False)
        assert idle_allowed()

        actions = harness.conversation["actions"]
        actions.start()
        reservation = actions.reserve_response()
        try:
            assert not idle_allowed()
        finally:
            actions.release_response(reservation)
        assert idle_allowed()
    finally:
        await launcher.close()


def test_full_host_refuses_a_companion_without_a_voice_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.companion.host import CompanionEndpoint

    harness = _FullHostHarness(monkeypatch)
    endpoint = CompanionEndpoint(port=8766, token="companion-token-with-enough-entropy")

    with pytest.raises(ValueError, match="voice tail"):
        harness.build(voice_companion=endpoint)
    with pytest.raises(TypeError, match="voice_companion"):
        harness.build(voice_tail=Path("tail.json"), voice_companion=("port", "token"))


@pytest.mark.parametrize(
    ("lines", "environ", "expected"),
    [
        ([], {}, None),
        (
            ["HERMES_REALTIME_COMPANION_PORT=8766",
             "HERMES_REALTIME_COMPANION_TOKEN='companion-token-with-enough-entropy'"],
            {},
            (8766, "companion-token-with-enough-entropy"),
        ),
        (
            None,
            {"HERMES_REALTIME_COMPANION_PORT": "8767",
             "HERMES_REALTIME_COMPANION_TOKEN": "companion-token-with-enough-entropy"},
            (8767, "companion-token-with-enough-entropy"),
        ),
    ],
)
def test_the_companion_endpoint_comes_from_the_hermes_env_file_or_environment(
    tmp_path: Path, lines: list[str] | None, environ: dict[str, str], expected: object
) -> None:
    env_file = None
    if lines is not None:
        env_file = tmp_path / ".env"
        env_file.write_text("\n".join(["API_SERVER_KEY=x", *lines]) + "\n", encoding="utf-8")

    endpoint = host_launcher_module._load_voice_companion(env_file, environ)

    assert (None if endpoint is None else (endpoint.port, endpoint.token)) == expected


def test_a_partial_companion_endpoint_fails_start_closed(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("HERMES_REALTIME_COMPANION_PORT=8766\n", encoding="utf-8")

    with pytest.raises(ValueError, match="companion"):
        host_launcher_module._load_voice_companion(env_file, {})


@pytest.mark.asyncio
async def test_full_host_start_failure_after_the_tail_opened_releases_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.integration.voice_tail import VoiceTailWriter

    path = tmp_path / "voice-tail-v1.json"
    harness = _FullHostHarness(monkeypatch, preflight_error=RuntimeError("preflight failed"))
    launcher = harness.build(voice_tail=path)

    with pytest.raises(RuntimeError, match="preflight failed"):
        await launcher.start()

    assert harness.events[:2] == ["tail:open", "preflight"]
    assert "tail:close" in harness.events
    successor = VoiceTailWriter(path)
    await successor.open(ConversationContextStore(on_change=successor.update))
    await successor.close()
    await launcher.close()


@pytest.mark.asyncio
async def test_full_host_without_a_voice_tail_never_touches_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _FullHostHarness(monkeypatch)
    launcher = harness.build()

    await launcher.start()
    await launcher.close()

    assert "tail:open" not in harness.events
    assert "tail:close" not in harness.events
    assert harness.preflight_rows == []


@pytest.mark.asyncio
async def test_full_host_fails_start_closed_while_another_host_holds_the_voice_tail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hermes_realtime.integration.voice_tail import VoiceTailWriter

    path = tmp_path / "voice-tail-v1.json"
    live_host = VoiceTailWriter(path)
    await live_host.open(ConversationContextStore(on_change=live_host.update))
    harness = _FullHostHarness(monkeypatch)
    launcher = harness.build(voice_tail=path)
    try:
        with pytest.raises(RuntimeError, match="another host holds the voice tail"):
            await launcher.start()
        assert "preflight" not in harness.events
    finally:
        await launcher.close()
        await live_host.close()


async def _bind_voice(harness: _FullHostHarness) -> None:
    await harness.browser["activate_media"]("browser_0123456789abcdef", 1, 1)
    harness.conversation["binding_factory"](
        "browser_0123456789abcdef", 1, harness.conversation["actions"]
    )


async def _ready_voice(harness: _FullHostHarness, *, yields: int = 5) -> None:
    """Bind the browser voice, signal its audio ready once, and let the loop run."""
    await _bind_voice(harness)
    harness.bindings[-1]["on_audio_ready"]()
    for _ in range(yields):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_full_host_restart_settlement_is_inactive_history_announced_once_voice_is_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.integration import HermesRestartSettlement

    settlement = HermesRestartSettlement(stopped=2, unknown=1)
    harness = _FullHostHarness(monkeypatch, settlement=settlement)
    launcher = harness.build()

    await launcher.start()
    try:
        assert harness.context is not None
        snapshot = harness.context.snapshot()
        assert snapshot.terminal_task_count == 1
        assert snapshot.active_tasks == ()
        assert harness.announced == []

        await _bind_voice(harness)
        voice_input_ready = harness.bindings[-1]["on_audio_ready"]
        voice_input_ready()
        voice_input_ready()
        for _ in range(5):
            await asyncio.sleep(0)
    finally:
        await launcher.close()

    assert harness.announced == [
        ("restart_announcement", host_launcher_module._restart_announcement(settlement))
    ]


@pytest.mark.asyncio
async def test_full_host_restart_announcement_refused_over_the_user_is_retried_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused restart notice is kept and retried when the user's voice ends (#631)."""

    from hermes_realtime.integration import HermesRestartSettlement

    settlement = HermesRestartSettlement(stopped=2, unknown=1)
    harness = _FullHostHarness(monkeypatch, settlement=settlement)
    harness.announce_results = [False]
    launcher = harness.build()

    await launcher.start()
    try:
        await _ready_voice(harness)
        # The worker's authoritative hold, which releases the notice (#672).
        voice_activity = harness.conversation["actions"].voice_activity_changed
        voice_activity(True)
        voice_activity(False)
        for _ in range(5):
            await asyncio.sleep(0)
        voice_activity(True)
        voice_activity(False)
        for _ in range(5):
            await asyncio.sleep(0)
    finally:
        await launcher.close()

    notice = ("restart_announcement", host_launcher_module._restart_announcement(settlement))
    assert harness.announced == [notice, notice]


@pytest.mark.asyncio
async def test_full_host_restart_notice_refused_by_a_voice_that_already_ended_is_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An onset and its end both land inside the refused attempt: retry at once (#631)."""

    from hermes_realtime.integration import HermesRestartSettlement

    settlement = HermesRestartSettlement(stopped=2, unknown=1)
    harness = _FullHostHarness(monkeypatch, settlement=settlement)
    launcher = harness.build()
    attempts: list[str] = []

    await launcher.start()
    try:
        speech = harness.speech
        assert speech is not None

        async def announce(turn_id: str, text: str, *, floor_refusal=None) -> bool:
            del turn_id
            attempts.append(text)
            if len(attempts) == 1:
                # Onset during startup refuses it; the voice ends during refusal cleanup.
                speech._set_user_voice_activity(True)
                assert speech._refuse_idle_floor_hold(floor_refusal)
                await asyncio.sleep(0)
                speech._set_user_voice_activity(False)
                return False
            return True

        speech.announce = announce  # type: ignore[method-assign]
        await _ready_voice(harness, yields=10)
    finally:
        await launcher.close()

    notice = host_launcher_module._restart_announcement(settlement)
    assert attempts == [notice, notice]


@pytest.mark.asyncio
async def test_full_host_restart_notice_held_by_an_echo_candidate_is_retried_when_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The authoritative hold releases a refused notice, not the raw voice callback (#672).

    An echo candidate holds the floor with no voice onset, so its rejection ends the hold
    without any voice-activity callback.
    """

    from hermes_realtime.integration import HermesRestartSettlement

    settlement = HermesRestartSettlement(stopped=2, unknown=1)
    harness = _FullHostHarness(monkeypatch, settlement=settlement)
    harness.announce_results = [False]
    launcher = harness.build()

    await launcher.start()
    try:
        actions = harness.conversation["actions"]
        await _bind_voice(harness)
        actions.voice_activity_changed(True)  # The worker's hold for an echo candidate.
        harness.bindings[-1]["on_audio_ready"]()
        for _ in range(5):
            await asyncio.sleep(0)
        actions.voice_activity_changed(False)  # The candidate is rejected.
        for _ in range(5):
            await asyncio.sleep(0)
    finally:
        await launcher.close()

    notice = ("restart_announcement", host_launcher_module._restart_announcement(settlement))
    assert harness.announced == [notice, notice]


@pytest.mark.parametrize(
    ("voice_held", "category"),
    [(True, "user_voice_active"), (False, "floor_busy")],
)
@pytest.mark.asyncio
async def test_full_host_refused_restart_notice_records_bounded_evidence(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    voice_held: bool,
    category: str,
) -> None:
    from hermes_realtime.integration import HermesRestartSettlement

    settlement = HermesRestartSettlement(stopped=2, unknown=1)
    harness = _FullHostHarness(monkeypatch, settlement=settlement)
    harness.announce_results = [False]
    launcher = harness.build()

    await launcher.start()
    try:
        assert harness.speech is not None
        if voice_held:
            harness.speech._set_user_voice_activity(True)
        await _bind_voice(harness)
        capsys.readouterr()
        harness.bindings[-1]["on_audio_ready"]()
        for _ in range(5):
            await asyncio.sleep(0)
        output = capsys.readouterr().out
        if voice_held:
            harness.speech._set_user_voice_activity(False)
    finally:
        await launcher.close()

    lines = _held_lines(output)
    assert lines == [{"version": 1, "kind": "restart", "category": category}]
    notice = host_launcher_module._restart_announcement(settlement)
    assert notice is not None
    assert notice not in output


@pytest.mark.asyncio
async def test_full_host_without_a_restart_settlement_announces_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _FullHostHarness(monkeypatch)
    launcher = harness.build()

    await launcher.start()
    try:
        assert harness.context is not None
        assert harness.context.snapshot().terminal_task_count == 0
        await _ready_voice(harness)
    finally:
        await launcher.close()

    assert harness.announced == []


@pytest.mark.asyncio
async def test_full_host_records_explicit_commands_through_the_speech_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _FullHostHarness(monkeypatch)
    launcher = harness.build()

    await launcher.start()
    try:
        assert harness.context is not None
        assert harness.router["validate_user_input"] == harness.context.validate_user_text
        await harness.router["record_user_input"]("task: check the build")

        assert harness.recorded_inputs == [Transcript(text="task: check the build", final=True)]
        assert harness.context is not None
        assert [
            (message.role, message.text) for message in harness.context.snapshot().messages
        ] == [("user", "task: check the build")]
    finally:
        await launcher.close()


def test_full_host_loads_only_one_strong_api_key_from_explicit_env_file(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    bearer = "env-file-test-bearer-value-32-characters"
    env_file.write_text(
        f"DISCORD_BOT_TOKEN=must-not-be-loaded\nAPI_SERVER_KEY={bearer}\n",
        encoding="utf-8",
    )
    assert _load_api_bearer(env_file) == bearer

    env_file.write_text(
        f"API_SERVER_KEY={bearer}\nAPI_SERVER_KEY={bearer}\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="one explicit strong"):
        _load_api_bearer(env_file)


def test_full_host_loads_bounded_compact_hermes_context(tmp_path: Path) -> None:
    context_file = tmp_path / "realtime-context.json"
    context_file.write_text(
        '{"version":1,"identity":"MrAnderson","persona":"composed, dry, precise",'
        '"user_preferences":"lead with the answer","location":null}',
        encoding="utf-8",
    )

    assert _load_hermes_context(context_file) == HermesRepresentativeContext(
        identity="MrAnderson",
        persona="composed, dry, precise",
        user_preferences="lead with the answer",
    )
    assert _load_hermes_context(None) is None

    context_file.write_bytes(b" " * 4097)
    with pytest.raises(RuntimeError, match="4096-byte"):
        _load_hermes_context(context_file)

    context_file.write_bytes(b"{\xff}")
    with pytest.raises(RuntimeError, match="UTF-8"):
        _load_hermes_context(context_file)

    for invalid in (
        "",
        '{"version":1,"identity":"Hermes","identity":"Other"}',
        '{"version":1,"identity":"Hermes","unknown":true}',
        '{"version":true,"identity":"Hermes"}',
        '{"version":1.0,"identity":"Hermes"}',
        '{"version":1,"identity":"Hermes\\u202ehidden"}',
    ):
        context_file.write_text(invalid, encoding="utf-8")
        with pytest.raises(RuntimeError):
            _load_hermes_context(context_file)


@pytest.mark.asyncio
async def test_full_host_policy_queues_completion_for_the_idle_floor_with_voice_text() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)
    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_release_check",
                status="completed",
                summary="release evidence is consistent",
            ),
            context=ConversationContextStore().snapshot(),
        )
    )

    # Idleness is decided by the executor's idle drain at speech start, never here (#589).
    assert directive.kind == "mention_next"
    assert directive.speech_text == "Release evidence is consistent."
    assert directive.text == "Release evidence is consistent."
    assert "task_release_check" not in directive.text

    assert [(event.kind, dict(event.data)) for event in projection.events_after(0)] == [
        (
            "completion_received",
            {"status": "completed", "taskId": "task_release_check"},
        ),
        (
            "task_state",
            {"status": "completed", "taskId": "task_release_check"},
        ),
        (
            "task_result",
            {
                "status": "completed",
                "taskId": "task_release_check",
                "text": "release evidence is consistent",
            },
        ),
    ]


@pytest.mark.parametrize(
    ("status", "detail", "expected"),
    (
        (
            "failed",
            "LiveKit handshake failed",
            "I ran into a problem with that work. LiveKit handshake failed.",
        ),
        (
            "interrupted",
            "the user stopped it",
            "That work stopped. The user stopped it.",
        ),
    ),
)
def test_completion_failure_leads_are_conversational(
    status: str,
    detail: str,
    expected: str,
) -> None:
    spoken = host_launcher_module._voice_friendly_completion_text(status, detail)
    assert spoken == expected


def test_completion_with_sanitized_empty_detail_hands_off_to_screen() -> None:
    assert host_launcher_module._voice_friendly_completion_text("completed", "•") == (
        "The full result is on screen."
    )


def test_full_host_contains_no_delayed_progress_advisory_surface() -> None:
    assert not hasattr(host_launcher_module, "_BackgroundProgressCueScheduler")
    assert not hasattr(ConversationUpdateExecutor, "announce_advisory")
    assert not hasattr(StreamingSpeechLoop, "_announce_advisory")
    assert "admit" not in inspect.signature(ForegroundTurnLease.publish).parameters
    run_turn_parameters = inspect.signature(StreamingSpeechLoop._run_turn).parameters
    assert "replace_active" not in run_turn_parameters
    assert "admission_guard" not in run_turn_parameters


@pytest.mark.asyncio
async def test_full_host_policy_preserves_source_text_for_deferred_context() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)
    summary = (
        "See https://github.com/NousResearch/hermes-agent/releases/tag/v0.19.1 "
        + "for details. "
        + ("A substantial stabilization detail follows. " * 15)
    )

    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_087a306b24da49c788d2d2cf825c31fd",
                status="completed",
                summary=summary,
            ),
            context=ConversationContextStore(max_item_chars=4096).snapshot(),
        )
    )

    assert directive.text is not None
    assert "task_087a306b24da49c788d2d2cf825c31fd" not in directive.text
    assert "github.com" in directive.text
    assert "https://" not in directive.text
    assert "the source link" not in directive.text
    assert "background result" not in directive.text.casefold()
    assert directive.text.count("A substantial stabilization detail follows.") > 10
    task_result = projection.events_after(0)[-1]
    assert task_result.kind == "task_result"
    assert task_result.data["text"] == summary


@pytest.mark.asyncio
async def test_completed_work_speaks_topic_before_completion_logistics() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)

    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_topic_first",
                status="completed",
                summary=(
                    "<voice>The release checks are clean.</voice>"
                    "<detail>All release checks passed.</detail>"
                ),
            ),
            context=ConversationContextStore().snapshot(),
        )
    )

    assert directive.text == "All release checks passed."
    assert "found" not in directive.text.casefold()


@pytest.mark.asyncio
async def test_completed_work_gives_inference_every_material_background_finding() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)
    summary = (
        "<voice>Several major stories moved today.</voice>"
        "<detail>AP says Iran and Oman moved closer to reopening the Strait of Hormuz, "
        "but there is no final deal. Reuters reports Russian missiles killed 17 people "
        "near Kyiv. Reuters says Taiwan began major defensive drills. AP reports El Niño "
        "could make 2026 the hottest year on record.</detail>"
    )

    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_news_roundup",
                status="completed",
                summary=summary,
            ),
            context=ConversationContextStore().snapshot(),
        )
    )

    assert directive.text is not None
    assert "Iran and Oman" in directive.text
    assert "17 people" in directive.text
    assert "Taiwan" in directive.text
    assert "hottest year" in directive.text
    assert len(directive.text) > len("Several major stories moved today.")


@pytest.mark.asyncio
async def test_completion_context_supplies_material_once_without_spoken_scaffolding() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)
    detail = (
        "The official calendar lists the next council meeting on August 18. "
        "The location is Council Chambers."
    )

    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_public_meetings",
                status="completed",
                summary=(
                    "<voice>The next council meeting is August 18.</voice>"
                    f"<detail>{detail}</detail>"
                ),
            ),
            context=ConversationContextStore().snapshot(),
        )
    )

    assert directive.text == detail
    assert "background result" not in directive.text.casefold()
    assert directive.text.count("August 18") == 1


@pytest.mark.asyncio
async def test_full_host_policy_separates_conversational_voice_from_visual_detail() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)
    summary = (
        "<voice>Indiana plays Portland tonight at seven Pacific. Indiana is favored by seven "
        "and a half.</voice>\n"
        "<detail>Indiana Fever at Portland Fire, 7:00 PM Pacific, Moda Center. DraftKings: "
        "Indiana -7.5, moneyline -325; Portland +260. Total 186.5.</detail>"
    )

    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_wnba",
                status="completed",
                summary=summary,
            ),
            context=ConversationContextStore().snapshot(),
        )
    )

    assert directive.text == (
        "Indiana Fever at Portland Fire, 7:00 PM Pacific, Moda Center. DraftKings: "
        "Indiana -7.5, moneyline -325; Portland +260. Total 186.5."
    )
    task_result = projection.events_after(0)[-1]
    assert task_result.data["text"] == (
        "Indiana Fever at Portland Fire, 7:00 PM Pacific, Moda Center. DraftKings: "
        "Indiana -7.5, moneyline -325; Portland +260. Total 186.5."
    )
    assert "MLB" not in directive.text


@pytest.mark.asyncio
async def test_full_host_policy_does_not_speak_malformed_structured_result() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)
    overlong_voice = "x" * 241

    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_malformed_voice",
                status="completed",
                summary=(
                    f"<voice>{overlong_voice}</voice>"
                    "<detail>The bounded visual result remains available.</detail>"
                ),
            ),
            context=ConversationContextStore().snapshot(),
        )
    )

    assert directive.text == "The bounded visual result remains available."
    assert projection.events_after(0)[-1].data["text"] == (
        "The bounded visual result remains available."
    )


@pytest.mark.asyncio
async def test_full_host_policy_supplies_bounded_visual_detail_once() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)
    detail = "x" * 721

    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_long_detail",
                status="completed",
                summary=f"<voice>The short answer is ready.</voice><detail>{detail}</detail>",
            ),
            context=ConversationContextStore(max_item_chars=2048).snapshot(),
        )
    )

    assert directive.text is not None
    assert directive.text == detail
    assert projection.events_after(0)[-1].data["text"] == detail


@pytest.mark.asyncio
async def test_full_host_policy_strips_stray_closing_tag_without_speaking_it() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)

    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_stray_tag",
                status="completed",
                summary="Indiana is favored by seven.</detail>",
            ),
            context=ConversationContextStore().snapshot(),
        )
    )

    assert directive.text == "Indiana is favored by seven."
    assert projection.events_after(0)[-1].data["text"] == "Indiana is favored by seven."


@pytest.mark.asyncio
async def test_full_host_policy_replaces_empty_protocol_elements_without_leaking_tags() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)

    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_empty_tags",
                status="completed",
                summary="<voice></voice><detail>   </detail>",
            ),
            context=ConversationContextStore().snapshot(),
        )
    )

    assert directive.text == "The full result is on screen."
    assert projection.events_after(0)[-1].data["text"] == ("No displayable result was returned.")


@pytest.mark.asyncio
async def test_full_host_policy_reuses_valid_voice_when_detail_is_empty() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)

    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_empty_detail",
                status="completed",
                summary="<voice>Indiana is favored by seven.</voice><detail></detail>",
            ),
            context=ConversationContextStore().snapshot(),
        )
    )

    assert directive.text == "Indiana is favored by seven."
    assert projection.events_after(0)[-1].data["text"] == "Indiana is favored by seven."


@pytest.mark.asyncio
async def test_full_host_policy_strips_nested_protocol_tags_from_valid_visual_detail() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)

    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_nested_tags",
                status="completed",
                summary=(
                    "<voice>Short answer.</voice><detail>Detail one</detail> and more</detail>"
                ),
            ),
            context=ConversationContextStore().snapshot(),
        )
    )

    assert directive.text == "Detail one and more"
    assert projection.events_after(0)[-1].data["text"] == "Detail one and more"


@pytest.mark.asyncio
async def test_full_host_policy_redacts_private_run_handles_before_projection() -> None:
    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)
    directive = await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_ci",
                status="completed",
                summary="CI workflow run_20260731ab finished green.",
            ),
            context=ConversationContextStore().snapshot(),
        )
    )

    assert directive.text is not None
    assert "run_20260731ab" not in directive.text
    assert projection.events_after(0)[-1].data["text"] == (
        "CI workflow private reference finished green."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1024, 4096])
async def test_full_host_policy_preserves_redaction_or_reports_result_overflow(limit: int) -> None:
    from hermes_realtime.result_limits import UNUSABLE_RESULT_NOTICE

    projection = BrowserEventProjection()
    policy = ProactiveCompletionUpdatePolicy(projection=projection)
    private_prefix = "run_a1b2c3d4 "
    summary = private_prefix + ("x" * (limit - len(private_prefix)))

    await policy.decide(
        UpdatePolicyInput(
            sequence=1,
            completion=TaskTerminalOutcome(
                task_id="task_ci_bound",
                status="completed",
                summary=summary,
            ),
            context=ConversationContextStore().snapshot(),
        )
    )

    projected = projection.events_after(0)[-1].data["text"]
    assert type(projected) is str
    if limit == 1024:
        assert projected == "private reference " + summary[len(private_prefix):]
    else:
        assert projected == UNUSABLE_RESULT_NOTICE
    assert len(projected) <= 4096
    assert "run_a1b2c3d4" not in projected


def test_qualification_no_task_composition_rejects_lookup_policy() -> None:
    with (
        host_launcher_module._qualification_no_task_composition(),
        pytest.raises(ValueError, match="lookup policy"),
    ):
        build_local_host_launcher(hermes_api_bearer=None, hermes_lookup_policy="ordinary-lookup/v1")


@pytest.mark.parametrize("policy", [None, True, "auto", ""])
def test_task_start_policy_refuses_before_composition_dependencies(monkeypatch, policy):
    def unexpected():
        raise AssertionError("composition dependencies were reached")

    monkeypatch.setattr(
        host_launcher_module, "_current_qualification_full_host_dependencies", unexpected,
    )
    with pytest.raises(ValueError, match="task start policy"):
        build_local_host_launcher(hermes_api_bearer=None, task_start_policy=policy)


@pytest.mark.asyncio
async def test_full_host_passes_automatic_start_policy_to_proposal_owner(monkeypatch):
    from hermes_realtime.conversation.task_proposals import ConversationTaskProposals

    harness = _FullHostHarness(monkeypatch)
    captured = []

    def proposals(**kwargs):
        captured.append(kwargs["start_policy"])
        return ConversationTaskProposals(**kwargs)

    monkeypatch.setattr(host_launcher_module, "ConversationTaskProposals", proposals)
    launcher = harness.build(natural_work_tools=True, task_start_policy="automatic")
    try:
        assert captured == ["automatic"]
    finally:
        await launcher.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["rebind", "projection_resync"])
@pytest.mark.parametrize("confirmation", ["card", "typed"])
async def test_full_host_replacement_worker_rebinds_proposal_authority(
    monkeypatch,
    replacement,
    confirmation,
):
    from hermes_realtime.client.runtime import BrowserClientRuntime
    from hermes_realtime.conversation.task_proposals import HostTaskProposalRequest
    from hermes_realtime.conversation.work_tools import WorkCommandAdmission
    from hermes_realtime.conversation.worker import (
        ConversationSessionWorker,
        ReconnectSafeConversationWorker,
    )
    from hermes_realtime.livekit.worker import LiveKitConversationWorker

    harness = _FullHostHarness(monkeypatch)
    monkeypatch.setattr(
        host_launcher_module, "ReconnectSafeConversationWorker", ReconnectSafeConversationWorker
    )
    monkeypatch.setattr(
        host_launcher_module, "ConversationSessionWorker", ConversationSessionWorker
    )
    monkeypatch.setattr(
        host_launcher_module, "LiveKitConversationWorker", LiveKitConversationWorker
    )
    monkeypatch.setattr(
        host_launcher_module,
        "_build_voice_activity_detector",
        lambda **kwargs: type(
            "Vad", (), {"required_pre_roll_frames": 1, "process": lambda self, frame: None}
        )(),
    )
    monkeypatch.setattr(
        host_launcher_module,
        "SileroSpeechPresenceVerifier",
        lambda: type("Verifier", (), {"classify": lambda self, frame: None})(),
    )

    async def no_audio(*args, **kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(host_launcher_module.LiveKitRoomPeer, "receive_participant_audio", no_audio)
    runtimes = []

    def capture_runtime(**kwargs):
        runtime = BrowserClientRuntime(**kwargs)
        runtimes.append(runtime)
        return runtime

    monkeypatch.setattr(host_launcher_module, "BrowserClientRuntime", capture_runtime)
    launcher = harness.build(natural_work_tools=True)
    runtime = runtimes[0]
    sessions = runtime._sessions
    worker = runtime._worker._runtime
    calls, events = [], []
    try:
        initial = await sessions.start()
        old_binding = worker._binding
        proposals = old_binding._task_proposals
        observe = proposals._observer

        def observe_proposal(kind, data):
            events.append(dict(data))
            observe(kind, data)

        proposals._observer = observe_proposal

        async def accepted(*, objective, invocation_id):
            calls.append((objective, invocation_id))
            return WorkCommandAdmission.ADMITTED

        monkeypatch.setattr(proposals._surface, "submit_start_command", accepted)
        old = proposals.offer(HostTaskProposalRequest("Inspect the old synthetic release"))
        credential = await getattr(sessions, replacement)(
            participant_identity=initial.participant_identity,
        )
        generation = runtime._worker.active_generation
        assert generation > old.generation
        assert worker._binding is not old_binding
        assert worker._binding._task_proposals is proposals
        assert not proposals.has_pending
        assert any(
            event["proposalId"] == old.proposal_id and event["status"] == "retired"
            for event in events
        )
        with pytest.raises(PermissionError, match="current binding"):
            await sessions.decide_task_proposal(
                participant_identity=initial.participant_identity,
                generation=old.generation,
                proposal_id=old.proposal_id,
                objective=old.objective,
                decision="confirm",
                sequence=1,
            )
        assert calls == []
        fresh = proposals.offer(HostTaskProposalRequest("Inspect the current synthetic release"))
        assert fresh.participant == credential.participant_identity
        assert fresh.generation == generation
        card = events[-1]
        assert card["proposalId"] == fresh.proposal_id
        assert card["generation"] == generation and card["status"] == "pending"
        if confirmation == "card":
            decision = dict(
                participant_identity=credential.participant_identity,
                generation=generation,
                proposal_id=fresh.proposal_id,
                objective=fresh.objective,
                decision="confirm",
                sequence=1,
            )
            await sessions.decide_task_proposal(**decision)
            await sessions.decide_task_proposal(**decision)
        else:
            await sessions.submit_text(
                participant_identity=credential.participant_identity, sequence=1, text="yes"
            )
        assert calls == [(fresh.objective, "confirmed_" + fresh.proposal_id)]
        assert not proposals.has_pending
    finally:
        await runtime.close()
        await launcher.close()


class _HostFatalProbe:
    """Record the real host's one fatal-exit owner; only the process exit is replaced."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, harness: _FullHostHarness) -> None:
        self.exits: list[int] = []
        self.causes: list[str] = []
        self.owner: host_launcher_module.HostFatalExit | None = None
        self.inference_options: dict[str, Any] = {}
        self.conversation_options: dict[str, Any] = {}
        events = harness.events
        probe = self
        real_owner = host_launcher_module.HostFatalExit

        class RecordingOwner(real_owner):  # type: ignore[misc, valid-type]
            def __init__(self, **kwargs: Any) -> None:
                super().__init__(**kwargs, exit_process=probe._exit)
                probe.owner = self

            def reporter(self, cause: str) -> Any:
                probe.causes.append(cause)
                return super().reporter(cause)

        class RuntimeStub:
            async def start(self) -> str:
                events.append("runtime:start")
                return "http://127.0.0.1:8765/#bootstrap=private"

            async def close_ingress(self) -> None:
                events.append("ingress:closed")

            async def close(self) -> None:
                return None

        class ConversationStub:
            def __init__(self, **kwargs: Any) -> None:
                probe.conversation_options.update(kwargs)

            async def activate_media(self, **_kwargs: object) -> None:
                return None

            async def close_binding(self) -> None:
                events.append("binding:closed")

        class InferenceStub:
            async def cancel(self, turn_id: str) -> None:
                del turn_id

            async def close(self) -> None:
                return None

        def capture_inference(**kwargs: Any) -> InferenceStub:
            probe.inference_options.update(kwargs)
            return InferenceStub()

        self._events = events
        monkeypatch.setattr(host_launcher_module, "HostFatalExit", RecordingOwner)
        monkeypatch.setattr(
            host_launcher_module, "BrowserClientRuntime", lambda **_kwargs: RuntimeStub()
        )
        monkeypatch.setattr(
            host_launcher_module, "ReconnectSafeConversationWorker", ConversationStub
        )
        monkeypatch.setattr(host_launcher_module, "_build_streaming_inference", capture_inference)

    def _exit(self, status: int) -> None:
        self._events.append("exit")
        self.exits.append(status)


@pytest.mark.asyncio
async def test_full_host_ends_itself_when_its_task_controller_latches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from hermes_realtime.integration.voice_tail import parse_voice_tail

    path = tmp_path / "voice-tail-v1.json"
    harness = _FullHostHarness(monkeypatch)
    probe = _HostFatalProbe(monkeypatch, harness)
    launcher = harness.build(voice_tail=path)

    await launcher.start()
    try:
        owner = probe.owner
        assert owner is not None and harness.context is not None
        # One owner, and every host-lifetime holder was handed its own fixed cause.
        assert probe.causes == [
            "task_control", "foreground_adapter", "update_director", "update_executor",
        ]
        controller = harness.router["surface"]._controller
        actions = probe.conversation_options["actions"]
        assert callable(controller._on_latched)
        assert callable(actions._on_latched) and callable(actions._director._on_latched)
        assert callable(probe.inference_options["on_latched"])
        harness.context.record_user_transcript(
            Transcript(text="Saved before the fault", final=True)
        )
        capsys.readouterr()
        del harness.events[:]

        # The work session was never started here, so the dispatch raises: a real latch.
        with pytest.raises(RuntimeError):
            await controller.dispatch(objective="Inspect the build", utterance_id="utterance_1")
        assert owner._operation is not None
        await asyncio.wait_for(owner._operation, timeout=5)

        assert probe.exits == [host_launcher_module.HOST_FATAL_EXIT_STATUS]
        assert owner.cause == "task_control"
        # Input first, then the saved conversation, then the exit; no component close ran.
        assert harness.events == ["ingress:closed", "binding:closed", "tail:close", "exit"]
        lines = [
            line for line in capsys.readouterr().out.splitlines()
            if line.startswith("[host-fatal-exit]")
        ]
        assert lines == [
            '[host-fatal-exit] {"cause":"task_control","flush":"done","input":"done",'
            '"version":1}'
        ]
        saved = parse_voice_tail(path.read_bytes(), max_messages=16, max_item_chars=1024)
        assert saved is not None
        assert [(row.role, row.text) for row in saved.conversation.messages] == [
            ("user", "Saved before the fault")
        ]
    finally:
        await launcher.close()
    assert probe.exits == [host_launcher_module.HOST_FATAL_EXIT_STATUS]


@pytest.mark.asyncio
async def test_full_host_reports_no_fatal_exit_before_it_serves_or_after_it_closes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    harness = _FullHostHarness(monkeypatch)
    probe = _HostFatalProbe(monkeypatch, harness)
    launcher = harness.build(voice_tail=tmp_path / "voice-tail-v1.json")
    owner = probe.owner
    assert owner is not None

    # Built but not serving: a failed start is reported by the start.
    owner.reporter("foreground_adapter")()
    assert owner._operation is None

    await launcher.start()
    await launcher.close()
    # An orderly shutdown owns the exit; a latch tripped by it must not replace it.
    owner.reporter("task_control")()
    await asyncio.sleep(0)

    assert owner._operation is None and owner.cause is None
    assert probe.exits == []
    assert "actions:closed" in harness.events


def test_codex_selection_hands_the_adapter_its_latch_observer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_codex(**kwargs: object) -> object:
        captured.update(kwargs)
        return object()

    def report() -> None:
        return None

    monkeypatch.setattr(host_launcher_module, "CodexAppServerStreamingInference", fake_codex)
    _build_streaming_inference(
        inference_provider="codex", ollama_base_url="http://127.0.0.1:11434",
        ollama_model="unused", codex_model="gpt-5.6-terra", codex_effort="low",
        codex_executable=None, on_latched=report,
    )

    assert captured["on_latched"] is report


@pytest.mark.asyncio
async def test_restart_refusal_unrelated_to_voice_does_not_retry_after_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_realtime.integration import HermesRestartSettlement

    settlement = HermesRestartSettlement(stopped=1, unknown=0)
    harness = _FullHostHarness(monkeypatch, settlement=settlement)
    launcher = harness.build()
    attempts: list[str] = []
    await launcher.start()
    try:
        speech = harness.speech
        assert speech is not None

        async def unavailable(turn_id: str, text: str, **kwargs: object) -> bool:
            attempts.append(text)
            if len(attempts) == 1:
                speech._set_user_voice_activity(True)
                speech._set_user_voice_activity(False)
            return False

        speech.announce = unavailable  # type: ignore[method-assign]
        await _ready_voice(harness, yields=10)
        assert len(attempts) == 1
    finally:
        await launcher.close()
