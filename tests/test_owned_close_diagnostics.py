"""Failure-only archived diagnostics contain fixed stages/classes, never content."""

import sys
from types import SimpleNamespace

import pytest


class OpaqueRuntimeError(RuntimeError):
    def __str__(self):
        raise AssertionError("diagnostics must not read exception text")


def test_diagnostic_arm_catalogue_matches_the_maintained_controlled_matrix():
    from hermes_realtime.production_observation import CloseResultV1, CloseStageV1
    from scripts.equivalence_process import _OWNED_CLOSE_ARMS, _OWNED_CLOSE_BOUNDARIES
    from scripts.owned_close_faults import ARMS_V1

    assert frozenset(ARMS_V1) == _OWNED_CLOSE_ARMS
    assert {
        "none_observed", "trace_incomplete", "unavailable", "rollover_settlement.timed_out",
    } | {
        f"{stage.value}.{result.value}"
        for stage in CloseStageV1 for result in CloseResultV1
        if result is not CloseResultV1.SUCCEEDED
    } == _OWNED_CLOSE_BOUNDARIES


def test_bound_diagnostic_does_not_read_or_export_exception_content():
    from scripts.equivalence_process import (
        _bind_owned_close_diagnostic,
        _bound_owned_close_diagnostic,
        _owned_close_diagnostic,
    )

    error = OpaqueRuntimeError("private transcript credential handle")
    value = _owned_close_diagnostic("retry_consented", "close_retry", error)
    assert value == {"stage": "retry_consented.close_retry", "exceptionClass": "other"}
    _bind_owned_close_diagnostic(error, value)
    assert _bound_owned_close_diagnostic(error) == value
    assert _bound_owned_close_diagnostic(RuntimeError("different")) is None
    for arm, phase in (("private transcript", "close_retry"), ("retry_consented", "secret")):
        assert _owned_close_diagnostic(arm, phase, error) is None


def test_legacy_failure_and_bound_stage_survive_the_parent_abort():
    from scripts.equivalence_process import _archived_failure_message

    legacy = {"failure": "runtime", "sourceLine": 111}
    assert _archived_failure_message("owned_close_faults", legacy) == (
        "archived worker failed during owned_close_faults: runtime at source line 111"
    )
    value = legacy | {"diagnostic": {
        "stage": "retry_consented.voice_completion", "exceptionClass": "TimeoutError",
    }}
    message = _archived_failure_message("owned_close_faults", value)
    assert message.endswith(" [retry_consented.voice_completion: TimeoutError]")
    assert len(message) < 256


@pytest.mark.parametrize("change", [
    {"diagnostic": {"stage": "private transcript", "exceptionClass": "RuntimeError"}},
    {"diagnostic": {"stage": "retry_consented.close_retry", "exceptionClass": "secret"}},
    {"diagnostic": {"stage": "retry_consented.close_retry", "exceptionClass": 1}},
    {"diagnostic": {"stage": "retry_consented.close_retry", "exceptionClass": "RuntimeError",
                    "message": "credential"}},
    {"diagnostic": {"stage": "ordinary_consented.close_first", "exceptionClass": "RuntimeError",
                    "closeBoundary": "private transcript"}},
    {"diagnostic": {"stage": "ordinary_consented.close_first", "exceptionClass": "RuntimeError",
                    "closeBoundary": ["writer_drain.failed"]}},
    {"diagnostic": {"stage": "retry_consented.voice_completion",
                    "exceptionClass": "RuntimeError", "closeBoundary": "writer_drain.failed"}},
    {"diagnostic": {"stage": "cancelled_consented.close_release_provider",
                    "exceptionClass": "RuntimeError", "closeBoundary": "private transcript"}},
    *({"diagnostic": {"stage": "ordinary_consented.close_first",
                      "exceptionClass": "RuntimeError", "closeBoundary": boundary,
                      "launcherRemaining": remaining}}
      for boundary, remaining in (
          ("launcher.failed", "private transcript"), ("launcher.failed", "provider[5]"),
          ("launcher.failed", "runtime,runtime"), ("launcher.failed", "verifier,runtime"),
          ("launcher.failed", ["runtime"]), ("writer_drain.failed", "runtime"),
      )),
    {"diagnostic": None}, {"diagnostic": []},
    {"sourceLine": True}, {"sourceLine": -1}, {"sourceLine": 100_001},
    {"failure": "private transcript"}, {"failure": ["credential"]},
    {"extra": "credential"},
])
def test_malformed_failure_diagnostics_are_not_echoed(change):
    from scripts.equivalence_process import _archived_failure_message

    value = {"failure": "runtime", "sourceLine": 111} | change
    assert _archived_failure_message("owned_close_faults", value) == (
        "archived worker failed with malformed diagnostics"
    )


def test_other_scenario_cannot_supply_owned_close_diagnostics():
    from scripts.equivalence_process import _archived_failure_message

    value = {"failure": "runtime", "sourceLine": 111, "diagnostic": {
        "stage": "ordinary_disabled.close_first", "exceptionClass": "RuntimeError",
    }}
    assert _archived_failure_message("revoke_race", value) == (
        "archived worker failed with malformed diagnostics"
    )


@pytest.mark.parametrize("capture", (False, True))
@pytest.mark.asyncio
async def test_overflow_close_failure_retains_arm_boundary_and_original_error(
    capture, tmp_path, monkeypatch,
):
    from livekit import rtc

    from hermes_realtime.production_observation import (
        CloseResultV1,
        CloseStageObservationV1,
        CloseStageV1,
    )
    from scripts.equivalence_process import _archived_failure_message
    from scripts.equivalence_worker import _failure_observation
    from scripts.over_budget_turn_worker import _arm
    from tests.integration import test_qualification_full_host_ingress as ingress
    from tests.support import qualification

    error = RuntimeError("private failure detail")
    events = []
    close_records = [CloseStageObservationV1(
        stage=CloseStageV1.EVIDENCE_RUNTIME, result=CloseResultV1.FAILED,
    )]
    host = SimpleNamespace(
        _runtime_closed=True,
        _verifier_connected=not capture,
        _provider_closed=[True] * 4 + ([False] if capture else []),
    )
    running = SimpleNamespace(_host=host, url="http://127.0.0.1:1")

    class Composition:
        def compose_full_host(self, *args, **kwargs):
            return object()

        async def start_host(self, registration):
            return running

        async def close_host(self, launched):
            assert launched is running
            events.append("close")
            close_records.append(CloseStageObservationV1(
                stage=CloseStageV1.LAUNCHER, result=CloseResultV1.FAILED,
            ))
            raise error

        def production_observations(self, launched):
            assert launched is running
            return SimpleNamespace(
                records=lambda: tuple(close_records),
                status=lambda: SimpleNamespace(trace_complete=True),
            )

    async def fail_connection(**kwargs):
        raise ValueError("primary fixture failure")

    async def disconnect(self):
        events.append("disconnect")

    monkeypatch.setattr(qualification, "InProcessQualificationComposition", Composition)
    monkeypatch.setattr(ingress, "_connect_and_activate", fail_connection)
    monkeypatch.setattr(rtc.Room, "disconnect", disconnect)
    with pytest.raises(RuntimeError) as raised:
        await _arm(tmp_path, "ws://127.0.0.1:1", capture, b"synthetic key")
    assert raised.value is error
    assert events == ["disconnect", "close"]
    value = _failure_observation("over_budget_turn", error, 544)
    arm = "overflow_consented" if capture else "overflow_disabled"
    remaining = "provider[4]" if capture else "verifier"
    assert _archived_failure_message("over_budget_turn", value) == (
        "archived worker failed during over_budget_turn: runtime at source line 544"
        f" [{arm}.close_first: RuntimeError] [close boundary: launcher.failed]"
        f" [launcher remaining: {remaining}]"
    )
    assert "diagnostic" not in _failure_observation("owned_close_faults", error, 544)
    assert _archived_failure_message("owned_close_faults", value) == (
        "archived worker failed with malformed diagnostics"
    )
    assert _archived_failure_message("over_budget_turn", value | {"diagnostic": {
        "stage": "ordinary_disabled.close_first", "exceptionClass": "RuntimeError",
    }}) == "archived worker failed with malformed diagnostics"


def test_worker_includes_diagnostic_only_for_its_owned_close_failure():
    from scripts.equivalence_process import (
        _bind_owned_close_diagnostic,
        _owned_close_diagnostic,
    )
    from scripts.equivalence_worker import _failure_observation

    error = RuntimeError("private")
    diagnostic = _owned_close_diagnostic("ordinary_disabled", "close_first", error)
    _bind_owned_close_diagnostic(error, diagnostic)
    assert _failure_observation("owned_close_faults", error, 111) == {
        "failure": "runtime", "sourceLine": 111, "diagnostic": diagnostic,
    }
    assert _failure_observation("revoke_race", error, 111) == {
        "failure": "runtime", "sourceLine": 111,
    }


@pytest.mark.asyncio
async def test_first_conversation_failure_survives_cleanup_masking_without_changing_raise(
    tmp_path, monkeypatch,
):
    from scripts.equivalence_process import _bound_owned_close_diagnostic
    from scripts.owned_close_faults_worker import _run_arm
    from tests.integration import test_qualification_full_host_ingress as ingress

    primary, cleanup = AssertionError("private transcript"), RuntimeError("private credential")
    calls = []
    running = SimpleNamespace(_host=SimpleNamespace(_closed=False), url="http://127.0.0.1:1")

    class Composition:
        def compose_full_host(self, *args, **kwargs):
            return object()

        async def start_host(self, registration):
            calls.append("start")
            return running

        async def close_host(self, host):
            calls.append("close")
            raise RuntimeError("different private close error")

        async def retry_owned_close(self, host):
            calls.append("retry")
            raise cleanup

    class Room:
        async def disconnect(self):
            calls.append("disconnect")

    async def connect(**kwargs):
        calls.append("connect")
        raise primary

    monkeypatch.setattr(ingress, "InProcessQualificationComposition", Composition)
    monkeypatch.setattr(ingress.rtc, "Room", Room)
    monkeypatch.setattr(ingress, "_connect_and_activate", connect)
    with pytest.raises(RuntimeError) as raised:
        await _run_arm("ordinary_disabled", tmp_path, "ws://127.0.0.1:1", b"x" * 32)
    assert raised.value is cleanup
    assert calls == ["start", "connect", "disconnect", "close", "retry"]
    assert _bound_owned_close_diagnostic(cleanup) == {
        "stage": "ordinary_disabled.connect_activate", "exceptionClass": "AssertionError",
    }


@pytest.mark.asyncio
async def test_a_failing_diagnostic_observer_cannot_replace_the_actual_body_exception(
    tmp_path, monkeypatch,
):
    from tests.integration import test_qualification_full_host_ingress as ingress

    primary = RuntimeError("private actual failure")
    calls = []

    class Composition:
        def compose_full_host(self, *args, **kwargs):
            return object()

        async def start_host(self, registration):
            raise primary

    class Room:
        async def disconnect(self):
            calls.append("disconnect")

    def observer(stage, error):
        assert stage == "start_host" and error is primary
        calls.append("observe")
        raise ValueError("private diagnostic failure")

    monkeypatch.setattr(ingress, "InProcessQualificationComposition", Composition)
    monkeypatch.setattr(ingress.rtc, "Room", Room)
    with pytest.raises(RuntimeError) as raised:
        await ingress._run_non_mutation_arm(
            tmp_path=tmp_path, capture=False, consent=False, writer_fault=False,
            failure_observer=observer,
        )
    assert raised.value is primary
    assert calls == ["observe", "disconnect"]


@pytest.mark.asyncio
async def test_the_expected_injected_and_caught_fault_is_not_reported():
    import asyncio

    from scripts.owned_close_faults_worker import _CloseFault

    failures = []
    fault = _CloseFault("retry_disabled", lambda stage, error: failures.append((stage, error)))

    def completed():
        future = asyncio.get_running_loop().create_future()
        future.set_result(None)
        return future

    host = SimpleNamespace(
        _closed=False, _runtime_closed=False, _provider_closed=[False],
        _close_operation=completed(),
    )
    running = SimpleNamespace(_host=host)

    class Composition:
        async def close_host(self, running):
            await fault.close()

        async def retry_owned_close(self, running):
            await fault.close()
            host._closed = host._runtime_closed = True
            host._provider_closed = [True]
            host._close_operation = completed()

    await fault.drive(Composition(), running)
    assert failures == []
    assert fault.calls == 2
    assert fault.events == [
        "provider_entered", "provider_failed", "caller_failed",
        "provider_entered", "provider_returned", "retry_returned",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.skipif(sys.platform != "win32", reason="capture composition requires Windows")
async def test_snapshot_matches_the_packaged_host_provider_layout(tmp_path, capture):
    from hermes_realtime.host_launcher import build_local_host_launcher
    from scripts.owned_close_faults_worker import _remaining_launcher_components
    from tests.integration.test_qualification_full_host_ingress import (
        _Inference,
        _Presence,
        _Synthesizer,
        _Transcriber,
        _Vad,
    )
    from tests.support.qualification import InProcessQualificationComposition

    composition = InProcessQualificationComposition()
    transcriber = _Transcriber()
    registration = composition.compose_full_host(
        lambda: build_local_host_launcher(
            hermes_api_bearer=None,
            livekit_url="ws://127.0.0.1:1",
            evidence_capture=capture,
            evidence_database=tmp_path / "capture-v1.sqlite3" if capture else None,
        ),
        inference_factory=_Inference,
        speech_presence_factory=_Presence,
        synthesizer_factory=_Synthesizer,
        transcriber_factory=lambda: transcriber,
        vad_factory=lambda: _Vad(transcriber),
        identity_factory=lambda: "snapshot_verifier",
    )
    expected = "runtime,provider[0],provider[1],provider[2],provider[3]"
    if capture:
        expected += ",provider[4]"
    assert _remaining_launcher_components(registration) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("observations", "expected", "remaining"),
    [
        ("observed", "writer_drain.timed_out", None),
        ("rollover", "rollover_settlement.timed_out", None),
        ("absent", "none_observed", None),
        ("incomplete", "trace_incomplete", None),
        ("unavailable", "unavailable", None),
        ("launcher", "launcher.failed", "runtime"),
        ("launcher", "launcher.failed", "verifier"),
        ("launcher", "launcher.failed", "runtime,provider[0],provider[4]"),
        ("launcher", "launcher.failed", "unavailable"),
    ],
)
async def test_ordinary_close_keeps_first_recorded_boundary_before_retry(
    tmp_path, monkeypatch, observations, expected, remaining,
):
    from hermes_realtime.production_observation import (
        CloseResultV1,
        CloseStageObservationV1,
        CloseStageV1,
        RolloverCloseObservationV1,
    )
    from scripts.equivalence_process import _archived_failure_message
    from scripts.equivalence_worker import _failure_observation
    from scripts.owned_close_faults_worker import _run_arm
    from tests.integration import test_qualification_full_host_ingress as ingress

    primary = RuntimeError("private original close failure")
    cleanup = RuntimeError("private cleanup failure")
    host = SimpleNamespace(_closed=False)
    running = SimpleNamespace(_host=host)
    records = [CloseStageObservationV1(CloseStageV1.LIVEKIT_WORKER, CloseResultV1.SUCCEEDED)]
    if observations == "observed":
        records += [
            CloseStageObservationV1(CloseStageV1.WRITER_DRAIN, CloseResultV1.TIMED_OUT),
            CloseStageObservationV1(CloseStageV1.EVIDENCE_RUNTIME, CloseResultV1.FAILED),
        ]
    if observations == "rollover":
        records += [
            RolloverCloseObservationV1(settled_by_deadline=True),
            RolloverCloseObservationV1(settled_by_deadline=False),
            CloseStageObservationV1(CloseStageV1.LAUNCHER, CloseResultV1.FAILED),
        ]
    if observations == "launcher":
        records.append(CloseStageObservationV1(CloseStageV1.LAUNCHER, CloseResultV1.FAILED))
        if remaining != "unavailable":
            host._runtime_closed = not remaining.startswith("runtime")
            host._verifier_connected = remaining == "verifier"
            host._provider_closed = [
                f"provider[{index}]" not in remaining for index in range(5)
            ]
    calls = []

    class Composition:
        async def close_host(self, host):
            calls.append("close")
            raise primary

        def production_observations(self, host):
            calls.append("snapshot")
            if observations == "unavailable":
                raise ValueError("private observer error")
            read = False

            def read_records():
                nonlocal read
                read = True
                return tuple(records)

            return SimpleNamespace(
                records=read_records,
                status=lambda: SimpleNamespace(trace_complete=not (
                    observations == "incomplete" and read
                )),
            )

        async def retry_owned_close(self, host):
            calls.append("retry")
            records.clear()
            host._host._runtime_closed = True
            host._host._verifier_connected = False
            host._host._provider_closed = [True] * 5
            raise cleanup

    async def run_arm(**kwargs):
        await kwargs["close_driver"](Composition(), running)

    monkeypatch.setattr(ingress, "_run_non_mutation_arm", run_arm)
    with pytest.raises(RuntimeError) as raised:
        await _run_arm("ordinary_consented", tmp_path, "ws://127.0.0.1:1", b"x" * 32)
    assert raised.value is cleanup
    assert cleanup.__context__ is primary
    assert calls == ["close", "snapshot", "retry"]
    value = _failure_observation("owned_close_faults", cleanup, 120)
    diagnostic = {
        "stage": "ordinary_consented.close_first", "exceptionClass": "RuntimeError",
        "closeBoundary": expected,
    }
    if remaining is not None:
        diagnostic["launcherRemaining"] = remaining
    if observations == "rollover":
        # This fake host has no evidence runtime to snapshot (#634).
        diagnostic["rolloverFirst"] = diagnostic["rolloverRetry"] = "unavailable"
    assert value["diagnostic"] == diagnostic
    message = _archived_failure_message("owned_close_faults", value)
    suffix = f" [close boundary: {expected}]"
    if remaining is not None:
        suffix += f" [launcher remaining: {remaining}]"
    if observations == "rollover":
        suffix += " [rollover first: unavailable] [rollover retry: unavailable]"
    assert message.endswith(suffix)
    assert "private" not in message


def test_every_close_phase_of_every_arm_carries_and_prints_its_boundary():
    from scripts.equivalence_process import (
        _OWNED_CLOSE_ARMS,
        _OWNED_CLOSE_PHASES,
        _archived_failure_message,
        _owned_close_diagnostic,
    )

    close_phases = sorted(phase for phase in _OWNED_CLOSE_PHASES if phase.startswith("close_"))
    assert len(close_phases) == 8
    for arm in sorted(_OWNED_CLOSE_ARMS):
        for phase in close_phases:
            error = OpaqueRuntimeError("private")
            value = _owned_close_diagnostic(arm, phase, error, close_boundary="launcher.failed")
            assert value == {
                "stage": f"{arm}.{phase}", "exceptionClass": "other",
                "closeBoundary": "launcher.failed",
            }
            message = _archived_failure_message(
                "owned_close_faults", {"failure": "runtime", "sourceLine": 1, "diagnostic": value},
            )
            assert message.endswith(
                f" [{arm}.{phase}: other] [close boundary: launcher.failed]"
            )
    # Conversation phases never carry a close boundary, even an allowlisted one.
    assert _owned_close_diagnostic(
        "retry_consented", "voice_completion", RuntimeError(), close_boundary="launcher.failed",
    ) == {"stage": "retry_consented.voice_completion", "exceptionClass": "RuntimeError"}


def _close_trace(records, calls, *, count_fails=False):
    """A metadata-only observation view over a shared append-only record list."""
    reads = 0

    def production_observations(host):
        nonlocal reads
        reads += 1
        calls.append("snapshot")
        if count_fails and reads == 1:
            raise ValueError("private observer error")
        return SimpleNamespace(
            records=lambda: tuple(records),
            status=lambda: SimpleNamespace(trace_complete=True),
        )

    return production_observations


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("count_fails", "expected"),
    [(False, "writer_drain.timed_out"), (True, "unavailable")],
)
async def test_retry_close_boundary_skips_the_deliberate_fault_and_precedes_cleanup(
    tmp_path, monkeypatch, count_fails, expected,
):
    from hermes_realtime.production_observation import (
        CloseResultV1,
        CloseStageObservationV1,
        CloseStageV1,
    )
    from scripts.equivalence_process import _archived_failure_message
    from scripts.equivalence_worker import _failure_observation
    from scripts.owned_close_faults_worker import _run_arm
    from tests.integration import test_qualification_full_host_ingress as ingress

    primary = RuntimeError("private unexpected retry failure")
    cleanup = RuntimeError("private cleanup failure")
    running = SimpleNamespace(_host=SimpleNamespace(_closed=False, _close_operation=object()))
    records: list[object] = []
    calls: list[str] = []

    async def run_arm(**kwargs):
        provider_close = kwargs["synthesizer_factory"]().close

        class Composition:
            production_observations = staticmethod(
                _close_trace(records, calls, count_fails=count_fails)
            )

            async def close_host(self, host):
                calls.append("close")
                records.append(
                    CloseStageObservationV1(CloseStageV1.LAUNCHER, CloseResultV1.FAILED)
                )
                await provider_close()

            async def retry_owned_close(self, host):
                calls.append("retry")
                if calls.count("retry") == 1:
                    records.append(CloseStageObservationV1(
                        CloseStageV1.WRITER_DRAIN, CloseResultV1.TIMED_OUT,
                    ))
                    raise primary
                records.append(
                    CloseStageObservationV1(CloseStageV1.WRITER_STOP, CloseResultV1.FAILED)
                )
                raise cleanup

        await kwargs["close_driver"](Composition(), running)

    monkeypatch.setattr(ingress, "_run_non_mutation_arm", run_arm)
    with pytest.raises(RuntimeError) as raised:
        await _run_arm("retry_consented", tmp_path, "ws://127.0.0.1:1", b"x" * 32)
    assert raised.value is cleanup
    # An unknown baseline is reported as unavailable without reading the trace again.
    assert calls == ["close", "snapshot", "retry", *(() if count_fails else ("snapshot",)),
                     "retry"]
    value = _failure_observation("owned_close_faults", cleanup, 120)
    assert value["diagnostic"] == {
        "stage": "retry_consented.close_retry", "exceptionClass": "RuntimeError",
        "closeBoundary": expected,
    }
    message = _archived_failure_message("owned_close_faults", value)
    assert message.endswith(f" [close boundary: {expected}]")
    assert "private" not in message


@pytest.mark.asyncio
async def test_retry_first_close_failure_records_its_boundary(tmp_path, monkeypatch):
    from hermes_realtime.production_observation import (
        CloseResultV1,
        CloseStageObservationV1,
        CloseStageV1,
    )
    from scripts.equivalence_worker import _failure_observation
    from scripts.owned_close_faults_worker import _run_arm
    from tests.integration import test_qualification_full_host_ingress as ingress

    cleanup = RuntimeError("private cleanup failure")
    running = SimpleNamespace(_host=SimpleNamespace(_closed=False))
    records: list[object] = []
    calls: list[str] = []

    class Composition:
        production_observations = staticmethod(_close_trace(records, calls))

        async def close_host(self, host):
            calls.append("close")
            records.append(
                CloseStageObservationV1(CloseStageV1.SESSION_WORKER, CloseResultV1.TIMED_OUT)
            )
            raise TimeoutError("private first close timeout")

        async def retry_owned_close(self, host):
            calls.append("retry")
            records.clear()
            raise cleanup

    async def run_arm(**kwargs):
        await kwargs["close_driver"](Composition(), running)

    monkeypatch.setattr(ingress, "_run_non_mutation_arm", run_arm)
    with pytest.raises(RuntimeError) as raised:
        await _run_arm("retry_consented", tmp_path, "ws://127.0.0.1:1", b"x" * 32)
    assert raised.value is cleanup
    assert calls == ["close", "snapshot", "retry"]
    assert _failure_observation("owned_close_faults", cleanup, 120)["diagnostic"] == {
        "stage": "retry_consented.close_first", "exceptionClass": "TimeoutError",
        "closeBoundary": "session_worker.timed_out",
    }


@pytest.mark.asyncio
async def test_cancelled_release_failure_records_its_boundary_before_cleanup(
    tmp_path, monkeypatch,
):
    import asyncio

    from hermes_realtime.production_observation import (
        CloseResultV1,
        CloseStageObservationV1,
        CloseStageV1,
    )
    from scripts.equivalence_worker import _failure_observation
    from scripts.owned_close_faults_worker import _run_arm
    from tests.integration import test_qualification_full_host_ingress as ingress

    primary = RuntimeError("private release failure")
    cleanup = RuntimeError("private cleanup failure")
    host = SimpleNamespace(_closed=False, _close_operation=None)
    running = SimpleNamespace(_host=host)
    records: list[object] = []
    calls: list[str] = []

    async def run_arm(**kwargs):
        provider_close = kwargs["synthesizer_factory"]().close

        class Composition:
            production_observations = staticmethod(_close_trace(records, calls))

            async def close_host(self, running):
                calls.append("close")
                host._close_operation = asyncio.ensure_future(provider_close())
                await asyncio.shield(host._close_operation)

            async def retry_owned_close(self, running):
                calls.append("retry")
                await asyncio.shield(host._close_operation)
                if calls.count("retry") == 1:
                    records.append(
                        CloseStageObservationV1(CloseStageV1.WRITER_STOP, CloseResultV1.FAILED)
                    )
                    raise primary
                records.clear()
                raise cleanup

        await kwargs["close_driver"](Composition(), running)

    monkeypatch.setattr(ingress, "_run_non_mutation_arm", run_arm)
    with pytest.raises(RuntimeError) as raised:
        await _run_arm("cancelled_consented", tmp_path, "ws://127.0.0.1:1", b"x" * 32)
    assert raised.value is cleanup
    assert calls == ["close", "retry", "snapshot", "retry"]
    assert _failure_observation("owned_close_faults", cleanup, 120)["diagnostic"] == {
        "stage": "cancelled_consented.close_release_provider",
        "exceptionClass": "RuntimeError", "closeBoundary": "writer_stop.failed",
    }
