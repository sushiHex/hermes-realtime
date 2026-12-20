"""#634: classify a rollover settlement timeout from fixed tokens, never content."""

import threading
from collections import deque
from types import SimpleNamespace

import pytest


class _Writer:
    """A real writer owner over a real queue whose dispatch the test controls."""

    def __init__(self, dispatch, items):
        from hermes_realtime.evidence.admission import BoundedEvidenceWriterQueueV1
        from hermes_realtime.evidence.runtime import EvidenceWriterRuntimeOwnerV1

        self.queue = BoundedEvidenceWriterQueueV1()
        with self.queue._condition:
            self.queue._ordered.extend(items)
        self.owner = EvidenceWriterRuntimeOwnerV1(source=self.queue, dispatch=dispatch)


def _runtime(*, active, writer=None, queue=None, admission=None):
    from hermes_realtime.evidence.runtime import HostEvidenceRuntimeV1

    runtime = object.__new__(HostEvidenceRuntimeV1)
    runtime._rollover_lock = threading.Lock()
    runtime._active_rollover = active
    runtime._writer = writer
    runtime._queue = queue
    runtime._admission = admission
    runtime._completed_rollovers = {}
    runtime._rollover_completion_claimed = set()
    return runtime


def _running(runtime):
    return SimpleNamespace(_host=SimpleNamespace(_providers=[object()] * 4 + [runtime]))


def _active(item):
    from hermes_realtime.evidence.admission import _RolloverCompletionTicketV1

    return (SimpleNamespace(item=item, ticket=_RolloverCompletionTicketV1()), object())


def test_writer_blocked_on_items_ahead_is_candidate_one():
    from scripts.owned_close_faults_worker import _rollover_state

    gate, entered = threading.Event(), threading.Event()
    item = object()

    def dispatch(queued):
        entered.set()
        gate.wait(10)

    writer = _Writer(dispatch, [object(), object(), object(), item])
    try:
        assert entered.wait(10)
        runtime = _runtime(active=_active(item), writer=writer.owner, queue=writer.queue)
        assert _rollover_state(_running(runtime)) == (
            "class=writer_behind,queued=1,fired=0,result=none,active=1,writer=alive,"
            "ahead=2,death=none,writer_frame=wait,spool_frame=na"
        )
    finally:
        gate.set()
        writer.owner.close(10)


def test_completion_raising_before_publication_is_candidate_two_with_its_type():
    from scripts.owned_close_faults_worker import _rollover_state

    item = object()
    active = _active(item)
    runtime = _runtime(active=active, admission=None)

    def dispatch(queued):
        # The real completion raises before publish_prepared_rollover signals.
        runtime._complete_capacity_rollover(queued, None)

    writer = _Writer(dispatch, [item])
    writer.owner._thread.join(10)
    runtime._writer, runtime._queue = writer.owner, writer.queue
    assert type(writer.owner.failure) is RuntimeError
    assert not active[0].ticket.event.is_set()
    assert _rollover_state(_running(runtime)) == (
        "class=completion_raised,queued=1,fired=0,result=none,active=1,writer=dead,"
        "ahead=out,death=RuntimeError,writer_frame=na,spool_frame=na"
    )


def test_ticket_fired_after_the_deadline_is_a_margin_case():
    from hermes_realtime.evidence.models import StoreDisposition
    from scripts.owned_close_faults_worker import _rollover_state

    item = object()
    active = _active(item)
    active[0].ticket.result = StoreDisposition.COMMITTED
    active[0].ticket.event.set()
    writer = _Writer(lambda queued: None, [])
    try:
        runtime = _runtime(active=active, writer=writer.owner, queue=writer.queue)
        assert _rollover_state(_running(runtime)) == (
            "class=late_signal,queued=1,fired=1,result=committed,active=1,writer=alive,"
            "ahead=out,death=none,writer_frame=wait,spool_frame=na"
        )
    finally:
        writer.owner.close(10)


def test_spool_daemon_innermost_frame_is_a_fixed_token():
    from hermes_realtime.evidence.sqlite_spool import SQLiteEvidenceWriterDaemonV1
    from scripts.owned_close_faults_worker import _rollover_state

    spinning, stop = threading.Event(), [False]

    def _insert_event():
        # Named like the spool's real innermost step; spins without calling out so
        # this exact frame stays innermost.
        spinning.set()
        while not stop[0]:
            pass

    def private_helper():
        spinning.set()
        while not stop[0]:
            pass

    item = object()
    for target, token in ((_insert_event, "_insert_event"), (private_helper, "other")):
        spinning.clear()
        stop[0] = False
        transport = object.__new__(SQLiteEvidenceWriterDaemonV1)
        transport._thread = threading.Thread(target=target, daemon=True)
        writer = _Writer(lambda queued: None, [])
        transport._thread.start()
        try:
            assert spinning.wait(10)
            runtime = _runtime(active=_active(item), writer=writer.owner, queue=writer.queue)
            runtime._transport = transport
            state = _rollover_state(_running(runtime))
            assert state.endswith(f",writer_frame=wait,spool_frame={token}")
            assert "private" not in state
        finally:
            stop[0] = True
            transport._thread.join(10)
            writer.owner.close(10)


def test_unlisted_writer_death_and_huge_backlog_stay_bounded():
    from scripts.owned_close_faults_worker import _rollover_state

    class PrivateDeath(Exception):
        pass

    item = object()
    queue_items = deque([object()] * 500 + [item])
    runtime = _runtime(
        active=_active(item),
        writer=SimpleNamespace(is_running=False, failure=PrivateDeath("private")),
        queue=SimpleNamespace(_ordered=queue_items),
    )
    assert _rollover_state(_running(runtime)).endswith(
        "ahead=64,death=other,writer_frame=na,spool_frame=na"
    )
    assert "private" not in _rollover_state(_running(runtime))


@pytest.mark.parametrize("host", [
    SimpleNamespace(),
    SimpleNamespace(_providers=[]),
    SimpleNamespace(_providers=[object()]),
])
def test_missing_runtime_is_unavailable(host):
    from scripts.owned_close_faults_worker import _rollover_state

    assert _rollover_state(SimpleNamespace(_host=host)) == "unavailable"


def test_malformed_rollover_state_is_not_echoed():
    from scripts.equivalence_process import _archived_failure_message

    diagnostic = {
        "stage": "ordinary_consented.close_first", "exceptionClass": "RuntimeError",
        "closeBoundary": "rollover_settlement.timed_out",
        "rolloverFirst": "class=private",
    }
    assert _archived_failure_message("owned_close_faults", {
        "failure": "runtime", "sourceLine": 1, "diagnostic": diagnostic,
    }) == "archived worker failed with malformed diagnostics"
    # Rollover state belongs only to a rollover settlement boundary.
    diagnostic |= {"closeBoundary": "launcher.failed", "rolloverFirst": "unavailable"}
    assert _archived_failure_message("owned_close_faults", {
        "failure": "runtime", "sourceLine": 1, "diagnostic": diagnostic,
    }) == "archived worker failed with malformed diagnostics"


def _rollover_composition(records, calls, runtime, on_retry):
    from hermes_realtime.production_observation import (
        CloseResultV1,
        CloseStageObservationV1,
        CloseStageV1,
        RolloverCloseObservationV1,
    )

    primary = RuntimeError("private capacity rollover did not settle")
    cleanup = RuntimeError("private cleanup failure")

    class Composition:
        def production_observations(self, host):
            calls.append("snapshot")
            return SimpleNamespace(
                records=lambda: tuple(records),
                status=lambda: SimpleNamespace(trace_complete=True),
            )

        async def close_host(self, host):
            calls.append("close")
            records.append(
                CloseStageObservationV1(CloseStageV1.LIVEKIT_WORKER, CloseResultV1.SUCCEEDED)
            )
            records.append(RolloverCloseObservationV1(settled_by_deadline=False))
            raise primary

        async def retry_owned_close(self, host):
            calls.append("retry")
            on_retry()
            raise cleanup

    return Composition(), primary, cleanup


@pytest.mark.asyncio
@pytest.mark.parametrize(("elapsed", "bucket"), [
    (0.05, "lt100ms"), (0.25, "lt500ms"), (0.5, "lt2s"), (2, "lt5s"), (5, "lt30s"), (30, "ge30s"),
])
async def test_first_and_retry_rollover_state_reach_the_parent_message(
    tmp_path, monkeypatch, elapsed, bucket,
):
    from hermes_realtime.evidence.models import StoreDisposition
    from scripts.equivalence_process import _archived_failure_message
    from scripts.equivalence_worker import _failure_observation
    from scripts.owned_close_faults_worker import _run_arm
    from tests.integration import test_qualification_full_host_ingress as ingress

    gate, entered = threading.Event(), threading.Event()
    item = object()
    active = _active(item)

    def dispatch(queued):
        entered.set()
        gate.wait(10)

    writer = _Writer(dispatch, [object(), item])
    assert entered.wait(10)
    runtime = _runtime(active=active, writer=writer.owner, queue=writer.queue)
    running = _running(runtime)
    running._host._closed = False
    records: list[object] = []
    calls: list[str] = []
    states: list[str] = []

    def progress_during_retry():
        # The item leaves the queue and its ticket fires only while the retry close
        # runs, so only a snapshot taken after the retry can show it (#634).
        with writer.queue._condition:
            writer.queue._ordered.clear()
        active[0].ticket.result = StoreDisposition.COMMITTED
        active[0].ticket.event.set()

    composition, primary, cleanup = _rollover_composition(
        records, calls, runtime, progress_during_retry,
    )

    from scripts import owned_close_faults_worker as worker

    times = iter((10.0, 10.0 + elapsed))
    monkeypatch.setattr(worker, "monotonic", lambda: next(times))
    real_state = worker._rollover_state

    def recording_state(value):
        calls.append("state")
        states.append(real_state(value))
        return states[-1]

    monkeypatch.setattr(worker, "_rollover_state", recording_state)

    async def run_arm(**kwargs):
        await kwargs["close_driver"](composition, running)

    monkeypatch.setattr(ingress, "_run_non_mutation_arm", run_arm)
    try:
        with pytest.raises(RuntimeError) as raised:
            await _run_arm("ordinary_consented", tmp_path, "ws://127.0.0.1:1", b"x" * 32)
    finally:
        gate.set()
        writer.owner.close(10)
    assert raised.value is cleanup
    assert cleanup.__context__ is primary
    assert calls == ["close", "snapshot", "state", "retry", "state"]
    first = (
        "class=writer_behind,queued=1,fired=0,result=none,active=1,writer=alive,"
        "ahead=0,death=none,writer_frame=wait,spool_frame=na"
    )
    retry = (
        "class=late_signal,queued=1,fired=1,result=committed,active=1,writer=alive,"
        "ahead=out,death=none,writer_frame=wait,spool_frame=na"
    )
    assert states == [first, retry]
    retry += f",elapsed={bucket}"
    value = _failure_observation("owned_close_faults", cleanup, 120)
    assert value["diagnostic"] == {
        "stage": "ordinary_consented.close_first", "exceptionClass": "RuntimeError",
        "closeBoundary": "rollover_settlement.timed_out",
        "rolloverFirst": first, "rolloverRetry": retry,
    }
    message = _archived_failure_message("owned_close_faults", value)
    assert message.endswith(
        f" [close boundary: rollover_settlement.timed_out]"
        f" [rollover first: {first}] [rollover retry: {retry}]"
    )
    assert "private" not in message
    for key, bad in (("rolloverRetry", retry.replace(bucket, "private")),
                     ("rolloverFirst", retry)):
        malformed = {**value, "diagnostic": {**value["diagnostic"], key: bad}}
        assert _archived_failure_message("owned_close_faults", malformed).endswith(
            "malformed diagnostics"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["snapshot", "validator", "binder", "clock"])
async def test_a_failing_rollover_diagnostic_never_changes_the_raised_error(
    tmp_path, monkeypatch, broken,
):
    from scripts import equivalence_process as process
    from scripts import owned_close_faults_worker as worker
    from scripts.equivalence_worker import _failure_observation
    from tests.integration import test_qualification_full_host_ingress as ingress

    def explode(*args, **kwargs):
        raise KeyboardInterrupt("private diagnostic failure")

    runtime = _runtime(active=_active(object()))
    running = _running(runtime)
    running._host._closed = False
    if broken == "snapshot":
        # Reading the runtime itself fails: the snapshot degrades to unavailable.
        del runtime._writer
    elif broken == "clock":
        monkeypatch.setattr(worker, "monotonic", explode)
    elif broken == "validator":
        monkeypatch.setattr(worker, "_valid_rollover_state", explode)
        monkeypatch.setattr(process, "_valid_rollover_state", explode)
    else:
        monkeypatch.setattr(worker, "_bind_owned_close_diagnostic", explode)
    composition, primary, cleanup = _rollover_composition([], [], runtime, lambda: None)

    async def run_arm(**kwargs):
        await kwargs["close_driver"](composition, running)

    monkeypatch.setattr(ingress, "_run_non_mutation_arm", run_arm)
    with pytest.raises(RuntimeError) as raised:
        await worker._run_arm("ordinary_consented", tmp_path, "ws://127.0.0.1:1", b"x" * 32)
    assert raised.value is cleanup
    assert cleanup.__context__ is primary
    if broken == "snapshot":
        assert _failure_observation("owned_close_faults", cleanup, 120)["diagnostic"] == {
            "stage": "ordinary_consented.close_first", "exceptionClass": "RuntimeError",
            "closeBoundary": "rollover_settlement.timed_out",
            "rolloverFirst": "unavailable", "rolloverRetry": "unavailable",
        }
