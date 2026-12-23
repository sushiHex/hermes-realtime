"""Waits on durable evidence writes end when the writes stop, not after a total time (#612)."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from scripts import over_budget_turn_worker
from scripts.equivalence_process import _archived_failure_message, _ProgressTimeout
from scripts.equivalence_worker import _failure_observation
from scripts.evidence_observation import _wait_for_progress


class _Writes:
    """Finish one write every ``pace`` seconds of a clock that only sleeping moves."""

    def __init__(self, monkeypatch, *, pace, writes=59, step=0.0):
        self.now, self.pace, self.writes = 0.0, pace, writes
        real_sleep = asyncio.sleep

        async def sleep(seconds):
            self.now += max(seconds, step)
            await real_sleep(0)

        monkeypatch.setattr(asyncio, "sleep", sleep)
        monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: self.now)

    def count(self):
        return min(int(self.now / self.pace), self.writes)


@pytest.mark.asyncio
@pytest.mark.parametrize("pace", [0.03, 1.5])
async def test_writes_that_keep_coming_are_waited_for(monkeypatch, pace):
    writes = _Writes(monkeypatch, pace=pace)
    await _wait_for_progress(writes.count, 59)
    assert writes.now == pytest.approx(59 * pace, abs=0.05)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "end", "at"),
    [
        (dict(pace=0.45, writes=10), "stalled at 10 of 59", 24.5),
        (dict(pace=0.45, writes=0), "stalled at 0 of 59", 20.0),
        (dict(pace=10.0), "capped at 12 of 59", 120.0),
    ],
)
async def test_writes_that_stop_fail_within_a_bound(monkeypatch, options, end, at):
    writes = _Writes(monkeypatch, **options)
    with pytest.raises(_ProgressTimeout) as raised:
        await _wait_for_progress(writes.count, 59)
    assert str(raised.value) == end
    assert writes.now == pytest.approx(at, abs=0.05)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("writes", "late", "end"),
    [
        (59, 25.0, None),
        (59, 125.0, None),
        (58, 25.0, "stalled"),
        (58, 125.0, "capped"),
    ],
)
async def test_a_late_look_fails_only_while_writes_are_missing(
    monkeypatch, capsys, writes, late, end
):
    clock = _Writes(monkeypatch, pace=1.0, writes=writes, step=late)
    clock.now = writes - 1.0  # One write short; the next look is late and sees it done.
    with pytest.raises(_ProgressTimeout) if end else nullcontext() as raised:
        await _wait_for_progress(clock.count, 59)
    assert end is None or str(raised.value) == f"{end} at 58 of 59"
    assert clock.now == writes - 1.0 + late
    line = '[progress-wait] {"category":"%s","completed":58,"target":59}\n'
    assert capsys.readouterr().err == ("" if end is None else line % end)


@pytest.mark.asyncio
async def test_the_overflow_arm_outwaits_slow_writes(monkeypatch, tmp_path):
    from livekit import rtc

    from hermes_realtime.evidence.sqlite_spool import SQLiteEvidenceSpool
    from tests.integration import test_qualification_full_host_ingress as ingress
    from tests.support import qualification

    writes = _Writes(monkeypatch, pace=0.45)
    held = SimpleNamespace(entered=Event(), release=Event())
    held.entered.set()
    factories = []

    class Composition(MagicMock):
        def compose_full_host(self, launcher, *, writer_transport_factory, **factory):
            factories.append(writer_transport_factory)

        async def start_host(self, registration):
            transport = SimpleNamespace(_spool_factory=lambda: object.__new__(SQLiteEvidenceSpool))
            runtime = MagicMock(create_sqlite_transport=lambda: transport)
            factories[0](runtime)
            runtime.reserve_browser_consent()
            transport._spool_factory()
            return MagicMock()

        def capacity_observations(self, running):
            return [SimpleNamespace(kind="ordinary_completed")] * writes.count()

        close_host = AsyncMock()

    accepted = [(202, {"sequence": n, "version": 1}) for n in (1, 2)]
    for owner, name, value in (
        (qualification, "InProcessQualificationComposition", Composition),
        (rtc.Room, "disconnect", AsyncMock()),
        (ingress, "_connect_and_activate", AsyncMock(return_value=("", "", None))),
        (ingress, "_request", AsyncMock(side_effect=accepted)),
        (ingress, "_wait_event", AsyncMock(return_value={"sequence": 1})),
        (ingress, "_BlockFirstWriterRecordTransport", lambda transport: held),
        (over_budget_turn_worker, "_consent_callback_observation", MagicMock()),
        (over_budget_turn_worker, "_ObserveQueue", MagicMock()),
        (over_budget_turn_worker, "_ObserveThreadOwners", MagicMock()),
        (over_budget_turn_worker, "_live_browser_binding", AsyncMock(return_value="")),
        (over_budget_turn_worker, "_accept_consent", AsyncMock(return_value=({}, "activated"))),
        (over_budget_turn_worker, "_snapshot", MagicMock(side_effect=LookupError("waited"))),
    ):
        monkeypatch.setattr(owner, name, value)
    with pytest.raises(LookupError, match="waited"):
        await over_budget_turn_worker._arm(tmp_path, "ws://127.0.0.1:1", True, b"key")
    assert writes.count() == 59 and writes.now > 20


@pytest.mark.parametrize("masked", [False, True])
def test_the_failure_says_where_the_writes_stopped_even_if_the_close_fails_too(masked):
    wait = _ProgressTimeout("stalled at 10 of 59")
    wait.__context__ = _ProgressTimeout("capped at 1 of 59")  # An older wait is not the cause.
    try:
        try:
            raise wait
        finally:
            if masked:
                raise RuntimeError("private close error")
    except (_ProgressTimeout, RuntimeError) as error:
        observation = _failure_observation("over_budget_turn", error, 7)
    assert _archived_failure_message("over_budget_turn", observation) == (
        f"archived worker failed during over_budget_turn: {'runtime' if masked else 'timeout'}"
        " at source line 7 [stalled at 10 of 59]"
    )


@pytest.mark.parametrize(
    "progress", [None, "", "private", "stalled at 10 of 59 private", "stalled at 1000 of 59"]
)
def test_the_parent_refuses_any_other_progress_text(progress):
    failure = {"failure": "timeout", "sourceLine": 7, "progress": progress}
    assert _archived_failure_message("over_budget_turn", failure) == (
        "archived worker failed with malformed diagnostics"
    )
