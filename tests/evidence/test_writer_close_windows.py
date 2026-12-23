"""The waits owed by the evidence writer: their window, and what an expiry says (#689).

Every scenario is a timeline of gaps between finished items. The clock moves only when the
waiter sleeps, and each item finishes exactly when its gap ends, on the real writer thread. So
no test depends on how fast this machine is, and a ten-second window costs no ten seconds.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from hermes_realtime.evidence import admission as a
from hermes_realtime.evidence import runtime as r
from hermes_realtime.evidence.models import (
    AppendDisposition,
    BindingCloseReason,
    DrainDisposition,
)
from hermes_realtime.production_observation import RolloverCloseObservationV1

_PREFIX = "[evidence-writer-wait] "
_REFUSALS = {
    "rollover": "capacity rollover did not settle before close timeout",
    "drain": "evidence drain did not stop before close timeout",
}
# Bounds a hang of the writer thread, never the time a scenario may take.
_HANG_SECONDS = 60.0
# The waiter polls at least every 50 ms, and each poll wakes 1 ms late.
_POLL_SECONDS = 0.06
_REAL_SLEEP = asyncio.sleep


@dataclass
class _Finish:
    """One item, finished ``after`` seconds from the item before it or from the wait's start."""

    after: float
    lane: str = "ordered"
    signals: str = ""
    dies: bool = False
    runs_on: bool = False  # It signals, but the item itself has not finished yet.


class _Close:
    """A real runtime and writer thread whose items follow one timeline per opened wait."""

    def __init__(self, monkeypatch, tmp_path, *waits, rollover=True, first_sleep=0.0, **options):
        self.now = 1000.0
        self.waits = deque(waits)
        self.windows: list[float] = []
        self.opened_at: list[float] = []
        self.joins: list[float | None] = []
        self.first_sleep = first_sleep
        self._due: deque[tuple[float, _Finish]] = deque()
        self._stopped = False
        self._go, self._credited = threading.Semaphore(0), threading.Semaphore(0)
        self.signals = {"rollover": threading.Event(), "drain": threading.Event()}

        async def sleep(seconds):
            self._advance(max(seconds + 0.001, self.first_sleep))
            self.first_sleep = 0.0
            await _REAL_SLEEP(0)

        monkeypatch.setattr(r, "monotonic", lambda: self.now)
        monkeypatch.setattr(a, "monotonic", lambda: self.now)
        monkeypatch.setattr(asyncio, "sleep", sleep)

        source = a.BoundedEvidenceWriterQueueV1()
        monkeypatch.setattr(source, "get_blocking", self._next_item)
        monkeypatch.setattr(source, "stop_consumer", self._stop)
        self.writer = r.EvidenceWriterRuntimeOwnerV1(source=source, dispatch=self._dispatch)
        assert self._credited.acquire(timeout=_HANG_SECONDS)
        open_wait, close_writer = self.writer._open_stall_wait, self.writer.close

        def open_stall_wait(window):
            wait = open_wait(window)
            self.windows.append(window)
            self.opened_at.append(self.now)
            at = self.now
            self._due.clear()
            for finish in self.waits.popleft():
                at += finish.after
                self._due.append((at, finish))
            return wait

        def close(timeout=None):
            self.joins.append(timeout)
            return close_writer(_HANG_SECONDS)

        monkeypatch.setattr(self.writer, "_open_stall_wait", open_stall_wait)
        monkeypatch.setattr(self.writer, "close", close)

        self.runtime = r.HostEvidenceRuntimeV1(
            database=tmp_path / "capture-v1.sqlite3",
            owner_generation=7,
            retention_hours=24,
            **options,
        )
        drain = SimpleNamespace(
            terminal_event=self.signals["drain"], disposition=DrainDisposition.STOPPED
        )
        self.runtime._writer = self.writer
        self.runtime._admission = SimpleNamespace(
            final_admission_ordinal=0,
            request_drain=lambda _authority: drain,
            invalidate_binding=lambda _authority: AppendDisposition.SESSION_TAINTED,
        )
        self.runtime._lifecycle_owner = SimpleNamespace(
            mint_drain_authority=lambda **_: object(),
            retire_drain_lineage=lambda: None,
            close_binding=lambda _reason: object(),
        )
        self.runtime._published = True
        if rollover:
            ticket = SimpleNamespace(event=self.signals["rollover"])
            self.runtime._active_rollover = (SimpleNamespace(ticket=ticket), None)

    def _next_item(self):
        # The writer asks for an item only once it has credited the one before.
        self._credited.release()
        return None if self._stopped else SimpleNamespace(lane=None)

    def _dispatch(self, item):
        while item.lane is None:
            self._go.acquire()
            if self._stopped:
                return
            _at, finish = self._due.popleft()
            if finish.dies:
                raise OSError("synthetic writer death")
            if finish.signals:
                a._set_ticket_signal(self.signals[finish.signals])
            if finish.runs_on:
                self._credited.release()
            else:
                item.lane = a.WriterQueueLane(finish.lane)

    def _stop(self):
        self._stopped = True
        self._go.release()
        self._credited.release()

    def _advance(self, seconds):
        target = self.now + seconds
        while self._due and self._due[0][0] <= target and not self._stopped:
            self.now = self._due[0][0]
            self._go.release()
            assert self._credited.acquire(timeout=_HANG_SECONDS)
        self.now = target

    @property
    def waited(self) -> float:
        """How long the last opened wait has lasted on the timeline."""
        return self.now - self.opened_at[-1]

    async def stop(self) -> None:
        """What Stop, reload and inactivity call during a session, while a page may wait."""
        await self.runtime.invalidate_active_binding(BindingCloseReason.CLIENT_CLOSED)

    async def refused(self, wait: str, *, live: bool = False) -> RuntimeError:
        with pytest.raises(RuntimeError) as raised:
            await (self.stop() if live else self.runtime.close())
        assert type(raised.value) is RuntimeError
        assert str(raised.value) == _REFUSALS[wait]
        assert self.runtime._closed is False
        return raised.value


@pytest.fixture
def closing(monkeypatch, tmp_path):
    closes = []

    def build(*waits, **options):
        closes.append(_Close(monkeypatch, tmp_path, *waits, **options))
        return closes[-1]

    yield build
    for close in closes:
        close.writer.close()


def _lines(capsys) -> list[dict[str, object]]:
    printed = capsys.readouterr()
    assert _PREFIX not in printed.err
    return [
        json.loads(line.removeprefix(_PREFIX))
        for line in printed.out.splitlines()
        if line.startswith(_PREFIX)
    ]


def _silent() -> list[_Finish]:
    return []


def _hung(wait: str) -> list[list[_Finish]]:
    """Waits up to and including a ``wait`` in which nothing finishes."""
    settled = [_Finish(0.5, signals="rollover")]
    return [_silent()] if wait == "rollover" else [settled, _silent()]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "stage", "progress"),
    [
        ({}, 2.0, 10.0),
        ({"close_timeout_seconds": 2.0}, 2.0, 2.0),
        ({"close_timeout_seconds": 2}, 2.0, 2.0),
        ({"close_timeout_seconds": 10.0}, 10.0, 10.0),
        ({"close_timeout_seconds": 0.5}, 0.5, 0.5),
    ],
)
async def test_only_the_writer_waits_of_a_close_get_the_longer_default(
    closing, monkeypatch, options, stage, progress
):
    close = closing(
        [_Finish(0.1, signals="rollover")], [_Finish(0.1, signals="drain")], **options
    )
    settled: Future[None] = Future()
    settled.set_result(None)
    close.runtime._rollover_handoffs[settled] = SimpleNamespace(item=None, terminal=True)
    handoffs, real_timeout = [], asyncio.timeout

    def timeout(seconds):
        handoffs.append(seconds)
        return real_timeout(_HANG_SECONDS)

    monkeypatch.setattr(asyncio, "timeout", timeout)
    await close.runtime.close()
    assert close.runtime._closed is True
    assert (handoffs, close.windows, close.joins) == ([stage], [progress, progress], [stage])


@pytest.mark.asyncio
async def test_a_live_retirement_drains_and_joins_with_the_stage_limit(closing, capsys):
    close = closing([_Finish(1.9), _Finish(1.9, lane="drain", signals="drain")], rollover=False)
    await close.stop()
    assert (close.windows, close.joins) == ([2.0], [2.0])
    assert close.runtime._writer is None
    assert _lines(capsys) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "live", "closes"),
    [({}, 2.0, 10.0), ({"close_timeout_seconds": 3.0}, 3.0, 3.0)],
)
async def test_a_close_that_begins_before_a_live_drain_does_not_lengthen_it(
    closing, capsys, options, live, closes
):
    """Stop still waits for retention cleanup when close begins, and only then drains."""
    drained = [_Finish(closes - 0.5, lane="drain", signals="drain")]
    close = closing(_silent(), _silent(), _silent(), drained, rollover=False, **options)
    runtime = close.runtime
    cancelled, cleaned = asyncio.Event(), asyncio.Event()

    async def retention():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
            await cleaned.wait()

    runtime._retention_task = asyncio.create_task(retention())
    await _REAL_SLEEP(0)
    async with asyncio.timeout(_HANG_SECONDS):
        stop = asyncio.create_task(close.stop())
        await cancelled.wait()
        shutdown = asyncio.create_task(runtime.close())
        while not runtime._closing:
            await _REAL_SLEEP(0)
        assert close.windows == []
        cleaned.set()
        with pytest.raises(RuntimeError, match=_REFUSALS["drain"]):
            await stop
        with pytest.raises(ExceptionGroup) as refused:
            await shutdown
    assert [str(error) for error in refused.value.exceptions] == [_REFUSALS["drain"]] * 2
    # The live drain, the recovery that close starts for it, and the drain of close itself.
    assert close.windows == [live, closes, closes]
    assert [line["window_ms"] for line in _lines(capsys)] == [
        live * 1000, closes * 1000, closes * 1000,
    ]
    # A retried close starts another recovery, again with the window of a close.
    await runtime.close()
    assert runtime._closed is True
    assert close.windows == [live, closes, closes, closes]


@pytest.mark.parametrize(
    "invalid", [None, True, False, 0, 0.0, -1, -0.5, 300.5, 301, "omitted", "2", float("nan")]
)
def test_a_close_timeout_must_still_be_an_exact_number_in_range(tmp_path, invalid):
    with pytest.raises(ValueError, match="close_timeout_seconds"):
        r.HostEvidenceRuntimeV1(
            database=tmp_path / "capture-v1.sqlite3",
            owner_generation=7,
            retention_hours=24,
            close_timeout_seconds=invalid,
        )


@pytest.mark.asyncio
async def test_a_slow_writer_that_keeps_finishing_items_now_closes(closing, capsys):
    def waits():
        return (
            [_Finish(2.5), _Finish(9.9), _Finish(6.0, signals="rollover")],
            [_Finish(9.9), _Finish(4.0), _Finish(3.0, lane="drain", signals="drain")],
        )

    close = closing(*waits())
    await close.runtime.close()
    assert close.runtime._closed is True
    assert _lines(capsys) == []

    # The same writer was refused while the window was two seconds.
    before = closing(*waits(), close_timeout_seconds=2.0)
    await before.refused("rollover")
    assert 2.0 < before.waited < 2.0 + _POLL_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wait", "live", "options", "window"),
    [
        ("rollover", False, {}, 10.0),
        ("drain", False, {}, 10.0),
        ("drain", True, {}, 2.0),
        ("rollover", False, {"close_timeout_seconds": 3.0}, 3.0),
        ("drain", False, {"close_timeout_seconds": 3.0}, 3.0),
        ("drain", True, {"close_timeout_seconds": 3.0}, 3.0),
    ],
)
async def test_a_hung_writer_is_refused_at_the_window(
    closing, capsys, wait, live, options, window
):
    """A live retirement is refused as early as before: a browser session waits for it."""
    waits = [_silent()] if live else _hung(wait)
    close = closing(*waits, rollover=not live, **options)
    refusal = await close.refused(wait, live=live)
    assert close.windows[-1] == window
    assert window < close.waited < window + _POLL_SECONDS

    [line] = _lines(capsys)
    gap = line.pop("longest_gap_ms")
    assert window * 1000 <= gap <= (window + _POLL_SECONDS) * 1000
    assert line == {
        "version": 1, "wait": wait, "category": "stalled", "finished": 0,
        "window_ms": window * 1000,
    }
    # The refusal says the same thing, for a process whose output is discarded.
    [note] = refusal.__notes__
    assert json.loads(note.removeprefix("writer wait expired: ")) == {
        **line, "longest_gap_ms": gap,
    }
    settled = [
        record.settled_by_deadline
        for record in close.runtime.production_observations.records()
        if type(record) is RolloverCloseObservationV1
    ]
    assert settled == ([] if live else [wait == "drain"])


@pytest.mark.asyncio
async def test_silence_after_late_progress_is_refused_one_window_later(closing, capsys):
    close = closing([_Finish(4.0), _Finish(9.9)])
    await close.refused("rollover")
    assert 23.9 < close.waited < 23.9 + _POLL_SECONDS
    [line] = _lines(capsys)
    # The longest gap is the last one, in which nothing finished.
    assert (line["category"], line["finished"]) == ("stalled", 2)
    assert 10_000 <= line["longest_gap_ms"] <= 10_000 + _POLL_SECONDS * 1000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("late", "gap"),
    [
        ([_Finish(10.5, signals="rollover")], 10_500),
        ([_Finish(10.5, signals="rollover"), _Finish(0.01)], 10_500),
        # The signal ends the gap, whether its item has finished since or not.
        ([_Finish(10.5, signals="rollover", runs_on=True)], 10_500),
        ([_Finish(10.5, signals="rollover", runs_on=True), _Finish(0.05)], 10_500),
        # So does a late item that finished before the signal came.
        ([_Finish(10.3), _Finish(0.2, signals="rollover")], 10_300),
    ],
)
async def test_a_completion_after_a_missed_deadline_does_not_revive_the_wait(
    closing, capsys, late, gap
):
    """The loop is held for 10.6 s, so the waiter first looks after the late completion."""
    close = closing(late, first_sleep=10.6)
    await close.refused("rollover")
    assert close.waited == pytest.approx(10.6)
    [line] = _lines(capsys)
    assert (line["category"], line["finished"], line["longest_gap_ms"]) == ("stalled", 0, gap)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("timeline", "gap"),
    [([_Finish(10.2, lane="drain", signals="drain")], 10_200), (_silent(), 60_000)],
)
async def test_the_longest_gap_tells_how_long_the_writer_was_silent_not_the_loop(
    closing, capsys, timeline, gap
):
    """The loop is held for 60 s. A drain is never credited, so only its signal has a time."""
    close = closing(timeline, rollover=False, first_sleep=60.0)
    await close.refused("drain")
    [line] = _lines(capsys)
    assert (line["category"], line["finished"], line["longest_gap_ms"]) == ("stalled", 0, gap)


@pytest.mark.asyncio
@pytest.mark.parametrize("lane", ["revoke", "drain"])
async def test_only_ordered_items_extend_the_wait(closing, capsys, lane):
    close = closing([_Finish(4.0, lane=lane), _Finish(4.0, lane=lane), _Finish(4.0)])
    await close.refused("rollover")
    assert 10.0 < close.waited < 10.0 + _POLL_SECONDS
    [line] = _lines(capsys)
    assert line["finished"] == 0
    assert line["longest_gap_ms"] >= 10_000


@pytest.mark.asyncio
@pytest.mark.parametrize("wait", ["rollover", "drain"])
async def test_steady_progress_still_ends_at_the_ceiling(closing, capsys, wait):
    steady = [_Finish(9.0), *(_Finish(5.0) for _ in range(100))]
    close = closing(*_hung(wait)[:-1], steady)
    await close.refused(wait)
    assert 300.0 < close.waited < 300.0 + _POLL_SECONDS
    # 9 s, then one item every 5 s until 299 s: the longest gap is a finished one.
    assert _lines(capsys) == [{
        "version": 1, "wait": wait, "category": "ceiling", "finished": 59,
        "longest_gap_ms": 9000, "window_ms": 10_000,
    }]


@pytest.mark.asyncio
async def test_the_gap_open_at_the_ceiling_counts_and_a_full_window_is_a_stall(closing, capsys):
    close = closing([_Finish(5.0) for _ in range(58)])
    close.waits[0].append(_Finish(2.0))
    await close.refused("rollover")
    [line] = _lines(capsys)
    # The last item finished at 292 s; the ceiling came before that window ended.
    assert (line["category"], line["finished"]) == ("ceiling", 59)
    assert 8000 <= line["longest_gap_ms"] <= 8000 + _POLL_SECONDS * 1000

    whole = closing(_silent(), close_timeout_seconds=300)
    await whole.refused("rollover")
    assert 300.0 < whole.waited < 300.0 + _POLL_SECONDS
    [line] = _lines(capsys)
    assert (line["category"], line["window_ms"]) == ("stalled", 300_000)


@pytest.mark.asyncio
@pytest.mark.parametrize("wait", ["rollover", "drain"])
async def test_a_dead_writer_ends_the_wait_at_once_and_prints_nothing(closing, capsys, wait):
    close = closing(*_hung(wait)[:-1], [_Finish(1.0, dies=True)])
    with pytest.raises(RuntimeError, match="evidence writer failed before signalling") as raised:
        await close.runtime.close()
    assert type(raised.value.__cause__) is OSError
    assert 1.0 <= close.waited < 1.0 + _POLL_SECONDS
    assert not hasattr(raised.value, "__notes__")
    assert _lines(capsys) == []


@pytest.mark.asyncio
async def test_each_wait_and_each_retry_gets_its_own_window(closing, capsys):
    close = closing(
        [_Finish(3.0)],
        [_Finish(9.5, signals="rollover")],
        [_Finish(2.0), _Finish(9.0)],
        [_Finish(9.5, signals="drain")],
    )
    await close.refused("rollover")
    assert 13.0 < close.waited < 13.0 + _POLL_SECONDS
    # The retry settles the rollover after 9.5 s, and the drain then has its own window.
    await close.refused("drain")
    assert 21.0 < close.waited < 21.0 + _POLL_SECONDS
    # Its rollover signal already came, so this retry opens one wait that is over at once.
    close.waits.insert(0, _silent())
    await close.runtime.close()
    assert close.runtime._closed is True
    assert close.windows == [10.0] * 5
    assert [(line["wait"], line["finished"]) for line in _lines(capsys)] == [
        ("rollover", 1), ("drain", 2),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [OSError, ValueError, RuntimeError])
@pytest.mark.parametrize("wait", ["rollover", "drain"])
async def test_a_broken_output_stream_never_replaces_the_refusal(
    closing, monkeypatch, wait, error
):
    close = closing(*_hung(wait))

    class Broken:
        def write(self, _text):
            raise error("synthetic output failure")

        flush = write

    with monkeypatch.context() as patched:
        patched.setattr(sys, "stdout", Broken())
        refusal = await close.refused(wait)
    assert len(refusal.__notes__) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("wait", ["rollover", "drain"])
async def test_the_line_is_printed_while_no_lock_is_held(closing, monkeypatch, wait):
    close = closing(*_hung(wait))
    held = []

    class Output:
        def write(self, text):
            if _PREFIX in text:
                held.append((
                    close.writer._stall_lock.locked(),
                    close.runtime._state_lock.locked(),
                    close.runtime._rollover_lock.locked(),
                    len(close.writer._stall_waits),
                ))

        def flush(self):
            pass

    with monkeypatch.context() as patched:
        patched.setattr(sys, "stdout", Output())
        await close.refused(wait)
    assert held == [(False, False, False, 0)]


@pytest.mark.asyncio
async def test_a_hosted_close_failure_reports_both_refusals_it_could_not_print(
    closing, monkeypatch, tmp_path, capsys
):
    """The archived worker discards its output, so its failure text carries the same facts."""
    from scripts.equivalence_process import _archived_failure_message
    from scripts.equivalence_worker import _failure_observation
    from scripts.owned_close_faults_worker import _run_arm
    from tests.integration import test_qualification_full_host_ingress as ingress

    close = closing([_Finish(3.0)], _silent())
    runtime = close.runtime

    class Composition:
        def production_observations(self, _running):
            return runtime.production_observations

        async def close_host(self, _running):
            await runtime.close()

        retry_owned_close = close_host

    async def run_arm(**arm):
        host = SimpleNamespace(_closed=False, _providers=[runtime])
        await arm["close_driver"](Composition(), SimpleNamespace(_host=host))

    monkeypatch.setattr(ingress, "_run_non_mutation_arm", run_arm)
    with pytest.raises(RuntimeError) as raised:
        await _run_arm("ordinary_consented", tmp_path, "ws://127.0.0.1:1", b"x" * 32)
    printed = [
        line.removeprefix(_PREFIX)
        for line in capsys.readouterr().out.splitlines()
        if line.startswith(_PREFIX)
    ]
    assert [json.loads(line)["finished"] for line in printed] == [1, 0]
    message = _archived_failure_message(
        "owned_close_faults", _failure_observation("owned_close_faults", raised.value, 7)
    )
    assert " [close boundary: rollover_settlement.timed_out]" in message
    assert message.endswith("".join(f" [writer wait expired: {line}]" for line in printed))


def _expired(finished: int = 0) -> str:
    return (
        f'writer wait expired: {{"category":"stalled","finished":{finished},'
        '"longest_gap_ms":10016,"version":1,"wait":"drain","window_ms":10000}'
    )


def test_every_refusal_in_a_group_is_reported_and_other_notes_are_not():
    from scripts.equivalence_process import _archived_failure_message
    from scripts.equivalence_worker import _failure_observation

    errors = [RuntimeError("private"), RuntimeError("private"), RuntimeError("private")]
    for number, error in enumerate(errors):
        error.add_note(_expired(number))
        error.add_note("private note")
        error.add_note(_expired(number) + " private")
    try:
        try:
            raise errors[0]
        finally:
            raise BaseExceptionGroup("private", errors[1:])
    except BaseExceptionGroup as group:
        group.exceptions[0].__context__ = group  # A cycle must not hang the report.
        observation = _failure_observation("over_budget_turn", group, 7)
    assert observation["writerWaits"] == [_expired(0), _expired(1), _expired(2)]
    message = _archived_failure_message("over_budget_turn", observation)
    assert message.endswith(f" [{_expired(0)}] [{_expired(1)}] [{_expired(2)}]")
    assert "private" not in message

    # A long failure chain keeps the latest refusals, as many as the parent accepts.
    chain: BaseException | None = None
    for number in range(20):
        error = RuntimeError("private")
        error.add_note(_expired(number))
        error.__context__ = chain
        chain = error
    observation = _failure_observation("over_budget_turn", chain, 7)
    assert observation["writerWaits"] == [_expired(number) for number in range(12, 20)]
    assert "malformed" not in _archived_failure_message("over_budget_turn", observation)


@pytest.mark.parametrize("waits", [
    None, [], [None], "private", ["private"], (_expired(),), [_expired() + " private"],
    [_expired().replace("drain", "private")], [_expired().replace("10016", '"private"')],
    [_expired()] * 9,
])
def test_the_parent_refuses_any_other_writer_wait_text(waits):
    from scripts.equivalence_process import _archived_failure_message

    failure = {"failure": "runtime", "sourceLine": 7, "writerWaits": waits}
    assert _archived_failure_message("over_budget_turn", failure) == (
        "archived worker failed with malformed diagnostics"
    )
