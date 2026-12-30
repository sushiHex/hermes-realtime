from __future__ import annotations

import contextlib
import ctypes
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hermes_realtime import json_limits

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "rehearse_desktop_mvp.py"
sys.path.insert(0, str(_PATH.parent))
rehearsal = importlib.import_module("rehearse_desktop_mvp")


def test_empty_cleanup_is_a_healthy_control(tmp_path, monkeypatch, capsys):
    owner = rehearsal.Processes(tmp_path)
    monkeypatch.setattr(rehearsal, "process_table", lambda: {})
    assert owner.survivors(SimpleNamespace(members=lambda: {os.getpid()})) == {}


@pytest.mark.parametrize(
    ("state", "missing", "expected"),
    [
        ("exited", False, {}),
        ("running_or_terminating", False, {"private-image.exe": 1}),
        ("unknown", False, {"<unknown>": 1}),
        ("identity_changed", False, {}),
        ("exited", True, {}),
    ],
)
def test_job_only_cleanup_is_classified_at_refusal(
    tmp_path, monkeypatch, capsys, state, missing, expected
):
    owner = rehearsal.Processes(tmp_path)
    table = {} if missing else {101: (99, "private-image.exe")}
    monkeypatch.setattr(rehearsal, "process_table", lambda: table)
    monkeypatch.setattr(rehearsal, "_cleanup_process_state", lambda *args: state)
    assert owner.survivors(SimpleNamespace(_job=66, members=lambda: {os.getpid(), 101})) == expected
    record = json.loads(capsys.readouterr().out.removeprefix("[desktop-mvp-cleanup] "))
    assert record["current"]["job_only"][state] == 1
    assert record["current"]["tracked"] == dict.fromkeys(
        ("exited", "running_or_terminating", "identity_changed", "unknown"), 0
    )
    assert "private" not in json.dumps(record)
    assert "101" not in json.dumps(record)


def test_cleanup_retains_the_first_refusal(tmp_path, monkeypatch, capsys):
    owner = rehearsal.Processes(tmp_path)
    owner.seen[101] = ("private-image.exe", 42)
    monkeypatch.setattr(rehearsal, "process_table", lambda: {101: (99, "private-image.exe")})
    states = iter(["running_or_terminating", "exited"])
    monkeypatch.setattr(rehearsal, "_cleanup_process_state", lambda *args: next(states))
    assert owner.survivors(None) == {"private-image.exe": 1}
    first = owner.first_cleanup_refusal
    assert owner.survivors(None) == {}
    records = [
        json.loads(row.removeprefix("[desktop-mvp-cleanup] "))
        for row in capsys.readouterr().out.splitlines()
    ]
    assert owner.first_cleanup_refusal == first == records[0]["current"]
    assert records[1]["first_refusal"] == first
    assert first["tracked"]["running_or_terminating"] == 1


@pytest.mark.asyncio
async def test_close_and_emitted_summary_keep_first_cleanup_refusal(tmp_path, monkeypatch, capsys):
    owner = rehearsal.Processes(tmp_path)
    owner.seen[101] = ("private-image.exe", 42)
    monkeypatch.setattr(rehearsal, "process_table", lambda: {101: (99, "private-image.exe")})
    states = iter(["running_or_terminating", "exited"])
    monkeypatch.setattr(rehearsal, "_cleanup_process_state", lambda *args: next(states))
    containment = SimpleNamespace(_job=66, members=lambda: set())
    stops = []
    monkeypatch.setattr(owner, "stop_all", lambda *args: stops.append(args) or 10.0)
    monkeypatch.setattr(rehearsal, "listeners", lambda port, **kwargs: [])
    assert owner.survivors(None)
    first = owner.first_cleanup_refusal
    run = object.__new__(rehearsal.Rehearsal)
    run.browser = run.playwright = None
    run.containment = containment
    run.processes = owner
    run.stand_in = SimpleNamespace(close=AsyncMock())
    run.api_port, run.companion_port, run.host_port = 1, 2, 3
    record = await run.close()
    assert stops == [(containment,)]
    assert record["processes_left"] == {}
    assert record["first_cleanup_refusal"] == first
    rehearsal._emit({"name": "summary"} | record)
    summary = json.loads(capsys.readouterr().out.splitlines()[-1].removeprefix(rehearsal._PREFIX))
    assert summary["first_cleanup_refusal"] == first
    assert "private" not in json.dumps(summary)


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_refusal", [False, True])
async def test_public_summary_refuses_stop_error_even_after_healthy_query(
    tmp_path, monkeypatch, capsys, prior_refusal
):
    owner = rehearsal.Processes(tmp_path)
    if prior_refusal:
        owner.seen[101] = ("private.exe", 42)
        monkeypatch.setattr(rehearsal, "process_table", lambda: {101: (99, "private.exe")})
        monkeypatch.setattr(
            rehearsal, "_cleanup_process_state", lambda *args: "running_or_terminating"
        )
        assert owner.survivors(None)
    first = owner.first_cleanup_refusal
    queries = []

    def healthy_query():
        queries.append(True)
        return {}

    monkeypatch.setattr(rehearsal, "process_table", healthy_query)
    ports = []
    monkeypatch.setattr(rehearsal, "listeners", lambda port, **kwargs: ports.append(port) or [])

    def stop_error(*args):
        raise OSError("private path, process ID and exception detail")

    monkeypatch.setattr(owner, "stop_all", stop_error)
    run = object.__new__(rehearsal.Rehearsal)
    run.browser = run.playwright = run.containment = None
    run.processes = owner
    run.stand_in = SimpleNamespace(close=AsyncMock(), requests={})
    run.api_port, run.companion_port, run.host_port = 1, 2, 3
    run.home, run.logs_dir, run.state_dir = (tmp_path / name for name in ("home", "logs", "state"))
    run.records = [{"step": "1", "outcome": "as_expected"}]
    for name in (
        "setup",
        "gate",
        "start_and_talk",
        "typed",
        "delegate",
        "interrupt",
        "cancel",
        "reconnect",
        "restart",
        "delete",
        "reload_inputs",
        "cleanup",
    ):
        monkeypatch.setattr(run, name, AsyncMock())
    monkeypatch.setattr(rehearsal, "Rehearsal", lambda *args: run)
    monkeypatch.setattr(rehearsal, "Containment", lambda: None)
    monkeypatch.setattr(rehearsal, "_synthesize_clips", AsyncMock(return_value={}))
    assert await rehearsal._rehearse(tmp_path, "stand-in") == 1
    run.stand_in.close.assert_awaited_once()
    assert queries == [True]
    assert ports == [7880, 1, 2, 3]
    summary = json.loads(capsys.readouterr().out.splitlines()[-1].removeprefix(rehearsal._PREFIX))
    assert summary["processes_left"] == {"<unknown>": 1}
    assert summary["cleanup_stop_failed"] is True
    assert summary["ports_listening"] == 0
    assert summary["first_cleanup_refusal"] is not None
    if prior_refusal:
        assert summary["first_cleanup_refusal"] == first
    else:
        assert summary["first_cleanup_refusal"]["stop_failed"] == 1
    assert "private" not in json.dumps(summary)


def _stub_rehearsal(run_dir, monkeypatch):
    run = SimpleNamespace(
        home=run_dir / "home", logs_dir=run_dir / "logs", state_dir=run_dir / "state",
        records=[{"step": "1", "outcome": "as_expected"}], stand_in=SimpleNamespace(requests={}),
        close=AsyncMock(return_value={"processes_left": {}, "ports_listening": 0}),
    )
    for name in (
        "setup", "gate", "start_and_talk", "typed", "delegate", "interrupt", "cancel",
        "reconnect", "restart", "delete", "reload_inputs", "cleanup",
    ):
        setattr(run, name, AsyncMock())
    monkeypatch.setattr(rehearsal, "Rehearsal", lambda *a: run)
    monkeypatch.setattr(rehearsal, "Containment", lambda: None)
    monkeypatch.setattr(rehearsal, "_synthesize_clips", AsyncMock(return_value={}))


@pytest.mark.asyncio
async def test_summary_never_carries_the_caller_chosen_run_directory(
    tmp_path, monkeypatch, capsys
):
    run_dir = tmp_path / "sentinelprivate-run"
    run_dir.mkdir()
    _stub_rehearsal(run_dir, monkeypatch)
    assert await rehearsal._rehearse(run_dir, "stand-in") == 0
    line = capsys.readouterr().out.splitlines()[-1]
    assert "sentinelprivate" not in line
    summary = json.loads(line.removeprefix(rehearsal._PREFIX))
    assert summary["name"] == "summary"
    assert "run_dir" not in summary
    assert summary["default_run_dir"] is False


@pytest.mark.parametrize("chosen", [False, True])
def test_main_reports_only_whether_the_default_run_directory_was_used(
    tmp_path, monkeypatch, chosen
):
    monkeypatch.setattr(rehearsal, "take_rehearsal_lock", lambda: None)
    monkeypatch.setattr(rehearsal, "preflight", lambda model: [])
    monkeypatch.setattr(rehearsal.tempfile, "mkdtemp", lambda prefix: str(tmp_path / "default"))
    seen = []

    async def recorded(run_dir, model, recall_trials, **options):
        seen.append(options)
        return 0

    monkeypatch.setattr(rehearsal, "_rehearse", recorded)
    arguments = ["--ollama-model", "synthetic"]
    if chosen:
        arguments += ["--run-dir", str(tmp_path / "sentinelprivate-run")]
    assert rehearsal.main(arguments) == 0
    assert seen == [{"default_run_dir": not chosen}]


def test_unknown_cleanup_category_cannot_collide_with_an_image(tmp_path, monkeypatch, capsys):
    owner = rehearsal.Processes(tmp_path)
    states = iter(["running_or_terminating", "unknown"])
    monkeypatch.setattr(rehearsal, "_cleanup_process_state", lambda *args: next(states))
    containment = SimpleNamespace(_job=66, members=lambda: {101, 102})
    monkeypatch.setattr(
        rehearsal, "process_table", lambda: {101: (99, "unknown"), 102: (99, "other")}
    )
    assert owner.survivors(containment) == {"unknown": 1, "<unknown>": 1}


def test_absent_historical_identity_does_not_become_perpetually_unknown(
    tmp_path, monkeypatch, capsys
):
    owner = rehearsal.Processes(tmp_path)
    owner.seen[101] = ("private-image.exe", 42)
    monkeypatch.setattr(rehearsal, "process_table", lambda: {})
    assert owner.survivors(None) == {}
    assert owner.first_cleanup_refusal is None


def test_reused_tracked_pid_still_has_independent_job_authority(tmp_path, monkeypatch, capsys):
    owner = rehearsal.Processes(tmp_path)
    owner.seen[101] = ("old-private-image.exe", 42)
    monkeypatch.setattr(rehearsal, "process_table", lambda: {101: (99, "new-private-image.exe")})

    def state(pid, expected_start, job):
        assert (pid, expected_start, job) == (101, 42, 66)
        return "running_or_terminating"

    monkeypatch.setattr(rehearsal, "_cleanup_process_state", state)
    assert owner.survivors(SimpleNamespace(_job=66, members=lambda: {101})) == {
        "new-private-image.exe": 1
    }


@pytest.mark.parametrize("broken", ["snapshot", "bound"])
def test_cleanup_refuses_incomplete_observation(tmp_path, monkeypatch, capsys, broken):
    owner = rehearsal.Processes(tmp_path)
    # Fix the controller identity so the synthetic member range cannot depend on the runner PID.
    monkeypatch.setattr(rehearsal.os, "getpid", lambda: 10000)
    if broken == "snapshot":

        def snapshot():
            raise OSError("private native details")

        monkeypatch.setattr(rehearsal, "process_table", snapshot)
        containment = None
    else:
        monkeypatch.setattr(rehearsal, "process_table", lambda: {})
        controller = os.getpid()
        containment = SimpleNamespace(
            _job=66, members=lambda: set(range(controller + 1, controller + 4098))
        )
    assert owner.survivors(containment) == {"<unknown>": 1}
    record = json.loads(capsys.readouterr().out.removeprefix("[desktop-mvp-cleanup] "))
    assert record["current"]["observation_failed"] == 1
    assert "private" not in json.dumps(record)


def test_cleanup_allows_exact_non_controller_observation_bound(tmp_path, monkeypatch, capsys):
    owner = rehearsal.Processes(tmp_path)
    monkeypatch.setattr(rehearsal.os, "getpid", lambda: 10000)
    monkeypatch.setattr(rehearsal, "process_table", lambda: {})
    monkeypatch.setattr(rehearsal, "_cleanup_process_state", lambda *args: "unknown")
    # The controller is removed before applying the bound to the other 4096 members.
    containment = SimpleNamespace(_job=66, members=lambda: set(range(10000, 14097)))
    assert owner.survivors(containment) == {"<unknown>": 4096}
    record = json.loads(capsys.readouterr().out.removeprefix("[desktop-mvp-cleanup] "))
    assert record["current"]["observation_failed"] == 0
    assert record["current"]["job_only"]["unknown"] == 4096


@pytest.mark.parametrize(
    "state", ["exited", "identity_changed", "unknown", "running_or_terminating"],
)
def test_missing_table_job_candidate_uses_native_handle_at_refusal(
    tmp_path, monkeypatch, capsys, state,
):
    """Mutation: gate the authoritative native handle query on an earlier snapshot row."""
    owner = rehearsal.Processes(tmp_path)
    monkeypatch.setattr(rehearsal, "process_table", lambda: {})
    calls = []

    def native(pid, expected_start, job):
        calls.append((pid, expected_start, job))
        return state

    monkeypatch.setattr(rehearsal, "_cleanup_process_state", native)
    containment = SimpleNamespace(_job=66, members=lambda: {101})
    assert owner.survivors(containment) == (
        {"<unknown>": 1} if state in {"unknown", "running_or_terminating"} else {}
    )
    assert calls == [(101, None, 66)]
    record = json.loads(capsys.readouterr().out.removeprefix("[desktop-mvp-cleanup] "))
    assert record["current"]["job_only"][state] == 1


@pytest.mark.parametrize(
    "state", ["exited", "identity_changed", "unknown", "running_or_terminating"],
)
def test_missing_table_job_candidate_uses_native_handle_at_settlement(
    tmp_path, monkeypatch, capsys, state,
):
    """Mutation: omit the bounded native wait for a member missing from the prior snapshot."""
    owner = rehearsal.Processes(tmp_path)
    monkeypatch.setattr(rehearsal, "process_table", lambda: {})
    calls = []

    def native(pid, expected_start, job, wait_ms):
        assert 0 <= wait_ms <= 5000
        calls.append((pid, expected_start, job))
        return state

    monkeypatch.setattr(rehearsal, "_cleanup_process_state", native)
    owner.stop_all(_fake_job(lambda: {101}))
    assert calls == [(101, None, 66)]
    record = json.loads(capsys.readouterr().out.removeprefix("[desktop-mvp-cleanup-settlement] "))
    assert record[state] == 1
    assert record["candidates"] == 1
    assert record["wait_budget_ms"] == 5000


def _fake_job(members, ended=0):
    """A job for tests with made-up identifiers: it must never reach a real process."""
    return SimpleNamespace(_job=66, members=members, end_others=lambda deadline: ended)


class _EndingKernel:
    """Windows for ``Containment.end_others``: identifiers stand in for their own handles."""

    def __init__(self, *, closed=(), outside=(), unread=(), ending=()):
        self.closed_to_us, self.outside, self.unread = closed, outside, unread
        self.ending = ending
        self.ended, self.left_open = [], []
        self.OpenProcess = self._open

    def _open(self, access, inherit, pid):
        assert access == 0x00101001 and inherit is False
        if pid in self.closed_to_us:
            return 0
        self.left_open.append(pid)
        return pid

    def IsProcessInJob(self, handle, job, member):
        assert job.value == 66
        member._obj.value = handle.value not in self.outside
        return handle.value not in self.unread

    def TerminateProcess(self, handle, code):
        assert code == 1
        self.ended.append(handle.value)
        return handle.value not in self.ending

    def CloseHandle(self, handle):
        self.left_open.remove(handle.value)


def _ending_job(monkeypatch, looks, **kernel):
    job = object.__new__(rehearsal.Containment)
    job._job, job._kernel = 66, _EndingKernel(**kernel)
    given = iter(looks)
    monkeypatch.setattr(job, "members", lambda: next(given) | {os.getpid()})
    return job


def test_the_rest_of_the_job_is_ended_until_a_look_finds_nothing_new(monkeypatch):
    job = _ending_job(monkeypatch, [{101, 102}, {102, 103}, {103}])
    assert job.end_others(rehearsal.time.monotonic() + 60) == 3
    assert sorted(job._kernel.ended) == [101, 102, 103]  # Each once, and never this process.
    assert job._kernel.left_open == []


@pytest.mark.parametrize(("how", "asked"), [
    ("closed", []), ("outside", []), ("unread", []), ("ending", [101])])
def test_only_a_running_member_of_the_job_is_ended_and_counted(monkeypatch, how, asked):
    job = _ending_job(monkeypatch, [{101}, set()], **{how: (101,)})
    assert job.end_others(rehearsal.time.monotonic() + 60) == 0
    assert job._kernel.ended == asked
    assert job._kernel.left_open == []


def test_ending_the_rest_of_the_job_stops_at_the_shared_deadline(monkeypatch):
    job = _ending_job(monkeypatch, ({pid} for pid in range(101, 10_000)))
    now = iter([1.0, 2.0, 3.0])
    monkeypatch.setattr(rehearsal.time, "monotonic", lambda: next(now))
    assert job.end_others(3.0) == 2


def test_a_job_that_cannot_be_read_fails_the_stop(tmp_path, monkeypatch, capsys):
    def unread(deadline):
        raise OSError("private query detail")

    owner = rehearsal.Processes(tmp_path)
    with pytest.raises(OSError):
        owner.stop_all(SimpleNamespace(_job=66, members=set, end_others=unread))
    record = json.loads(capsys.readouterr().out.removeprefix("[desktop-mvp-cleanup-settlement] "))
    assert record["observation_failed"] == 1


class _Kernel:
    def __init__(self, *, wait=258, start=42, member=True, opened=True, times=True, job_query=True):
        self.wait, self.start, self.member = wait, start, member
        self.opened, self.times = opened, times
        self.job_query = job_query
        self.closed = []
        self.access = None
        self.OpenProcess = self.open

    def open(self, access, inherit, pid):
        self.access = access
        assert inherit is False
        assert pid == 101
        return 55 if self.opened else 0

    def GetProcessTimes(self, handle, created, *unused):
        created._obj.value = self.start
        return self.times

    def IsProcessInJob(self, handle, job, member):
        assert job.value == 66
        member._obj.value = self.member
        return self.job_query

    def WaitForSingleObject(self, handle, timeout):
        assert handle.value == 55
        assert timeout == 0
        return self.wait

    def CloseHandle(self, handle):
        self.closed.append(handle.value)


@pytest.mark.parametrize(
    ("kwargs", "expected_start", "job", "expected"),
    [
        ({}, 42, None, "running_or_terminating"),
        ({"wait": 0}, 42, None, "exited"),
        ({"wait": 0xFFFFFFFF}, 42, None, "unknown"),
        ({"start": 43}, 42, None, "identity_changed"),
        ({"times": False}, 42, None, "unknown"),
        ({"opened": False}, 42, None, "unknown"),
        ({}, None, 66, "running_or_terminating"),
        ({"member": False}, None, 66, "identity_changed"),
        ({"start": 43}, 42, 66, "running_or_terminating"),
        ({"job_query": False}, None, 66, "unknown"),
        ({"wait": -1}, 42, None, "unknown"),
    ],
)
def test_cleanup_uses_one_identity_checked_native_handle(
    monkeypatch, kwargs, expected_start, job, expected
):
    kernel = _Kernel(**kwargs)

    # Functions on a real WinDLL allow assigning restype.
    def open_process(*args):
        return kernel.open(*args)

    kernel.OpenProcess = open_process
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kw: kernel, raising=False)
    assert rehearsal._cleanup_process_state(101, expected_start, job) == expected
    assert kernel.access == 0x00101000
    assert kernel.closed == ([55] if kernel.opened else [])


@pytest.mark.parametrize(
    ("kwargs", "last_error", "expected"),
    [
        ({}, 0, 42),
        ({"wait": 0}, 0, None),
        # ERROR_INVALID_PARAMETER: no process has this identifier.
        ({"opened": False}, 87, None),
    ],
)
def test_started_at_uses_the_same_zero_time_handle_liveness(
    monkeypatch, kwargs, last_error, expected
):
    kernel = _Kernel(**kwargs)

    def open_process(*args):
        return kernel.open(*args)

    kernel.OpenProcess = open_process
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kw: kernel, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: last_error, raising=False)
    assert rehearsal.started_at(101) == expected
    assert kernel.access == 0x00101000
    assert kernel.closed == ([55] if kernel.opened else [])


@pytest.mark.parametrize(
    ("kwargs", "last_error"),
    [
        ({"opened": False}, 5),  # ERROR_ACCESS_DENIED: it exists and may be running.
        ({"opened": False}, 0),
        ({"opened": False}, 8),
        ({"opened": False}, True),  # Never the integer 87 by coercion.
        ({"wait": -1}, 0),  # WAIT_FAILED as a signed return.
        ({"wait": 0xFFFFFFFF}, 0),
        ({"wait": 0x80}, 0),
        ({"times": False}, 0),
    ],
)
def test_started_at_never_reads_an_unobservable_process_as_not_running(
    monkeypatch, kwargs, last_error
):
    kernel = _Kernel(**kwargs)

    def open_process(*args):
        return kernel.open(*args)

    kernel.OpenProcess = open_process
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kw: kernel, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: last_error, raising=False)
    with pytest.raises(rehearsal.ProcessUnobservable):
        rehearsal.started_at(101)
    assert kernel.closed == ([55] if kernel.opened else [])


def test_owner_bookkeeping_leaves_an_unobservable_process_to_native_settlement(
    tmp_path, monkeypatch
):
    owner = rehearsal.Processes(tmp_path)
    owner.seen[101] = ("private.exe", 42)

    def unobservable(_pid):
        raise rehearsal.ProcessUnobservable("synthetic")

    monkeypatch.setattr(rehearsal, "started_at", unobservable)
    monkeypatch.setattr(
        rehearsal, "process_table", lambda: {101: (99, "private.exe"), 102: (101, "child.exe")}
    )
    owner.roots["host"] = SimpleNamespace(pid=101)
    # Neither claimed as the same running process nor newly recorded: survivors() classifies
    # it through _cleanup_process_state, where it counts as unknown.
    assert owner.alive() == []
    owner.observe()
    assert owner.seen == {101: ("private.exe", 42)}


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows process handles")
def test_started_at_distinguishes_a_missing_pid_from_one_it_cannot_open():
    table = rehearsal.process_table()
    missing = next(pid for pid in range(400000, 800000, 4) if pid not in table)
    assert rehearsal.started_at(missing) is None
    # The System process is always running, and opens only for an elevated caller.
    with contextlib.suppress(rehearsal.ProcessUnobservable):
        assert type(rehearsal.started_at(4)) is int


@pytest.mark.parametrize(
    ("now", "expected_waits"), [([10, 11, 13], [4000, 2000]), ([10, 11, 16], [4000, 0])]
)
def test_cleanup_settlement_shares_one_wait_budget_including_job_only(
    tmp_path, monkeypatch, capsys, now, expected_waits
):
    owner = rehearsal.Processes(tmp_path)
    owner.seen[101] = ("private.exe", 42)
    monkeypatch.setattr(owner, "alive", lambda: [])
    monkeypatch.setattr(
        rehearsal, "process_table", lambda: {101: (99, "private.exe"), 102: (99, "private.exe")}
    )
    ticks = iter(now)
    monkeypatch.setattr(rehearsal.time, "monotonic", lambda: next(ticks))
    calls = []

    def state(pid, expected_start, job, wait_ms=0):
        calls.append((pid, expected_start, job, wait_ms))
        return "exited" if pid == 101 else "running_or_terminating"

    monkeypatch.setattr(rehearsal, "_cleanup_process_state", state)
    owner.stop_all(_fake_job(lambda: {102}, ended=1))
    assert owner.ended_through_job == 1
    assert calls == [(101, 42, None, expected_waits[0]), (102, None, 66, expected_waits[1])]
    assert owner.first_cleanup_refusal is None
    record = json.loads(capsys.readouterr().out.removeprefix("[desktop-mvp-cleanup-settlement] "))
    assert record == {
        "wait_budget_ms": 5000,
        "ended_through_job": 1,
        "candidates": 2,
        "exited": 1,
        "running_or_terminating": 1,
        "identity_changed": 0,
        "unknown": 0,
        "observation_failed": 0,
    }
    assert "private" not in json.dumps(record)


def test_cleanup_settlement_waits_on_the_identity_checked_handle(monkeypatch):
    kernel = _Kernel(wait=0)

    def open_process(*args):
        return kernel.open(*args)

    kernel.OpenProcess = open_process
    waits = []
    kernel.WaitForSingleObject = lambda handle, ms: waits.append((handle.value, ms)) or 0
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kw: kernel, raising=False)
    assert rehearsal._cleanup_process_state(101, 42, None, wait_ms=1234) == "exited"
    assert waits == [(55, 1234)]
    assert kernel.closed == [55]


@pytest.mark.parametrize("state", ["running_or_terminating", "unknown"])
def test_final_cleanup_requeries_new_job_child_after_settlement(
    tmp_path, monkeypatch, capsys, state
):
    owner = rehearsal.Processes(tmp_path)
    tables = iter(
        [{101: (99, "private.exe")}, {101: (99, "private.exe"), 202: (101, "new-private.exe")}]
    )
    members = iter([{101}, {101, 202}])
    monkeypatch.setattr(rehearsal, "process_table", lambda: next(tables))
    monkeypatch.setattr(
        rehearsal, "_cleanup_process_state", lambda pid, *args: "exited" if pid == 101 else state
    )
    containment = _fake_job(lambda: next(members))
    owner.stop_all(containment)
    assert owner.first_cleanup_refusal is None
    assert owner.survivors(containment) == (
        {"new-private.exe": 1} if state == "running_or_terminating" else {"<unknown>": 1}
    )
    assert owner.first_cleanup_refusal["job_only"][state] == 1


def test_cleanup_settlement_reports_native_failure_without_masking(tmp_path, monkeypatch, capsys):
    owner = rehearsal.Processes(tmp_path)

    def broken():
        raise OSError("private query detail")

    monkeypatch.setattr(rehearsal, "process_table", broken)
    with pytest.raises(OSError):
        owner.stop_all(None)
    record = json.loads(capsys.readouterr().out.removeprefix("[desktop-mvp-cleanup-settlement] "))
    assert record["observation_failed"] == 1
    assert owner.first_cleanup_refusal is None
    assert "private" not in json.dumps(record)


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows process handles")
def test_cleanup_native_wait_recognizes_held_exited_handle_even_exit_259():
    child = subprocess.Popen(
        [sys.executable, "-c", "import os; os._exit(259)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        child.wait(timeout=20)
        assert child.returncode == 259
        # Popen keeps the exited process object/identity alive until its handle closes.
        assert rehearsal.started_at(child.pid) is None
        assert rehearsal._cleanup_process_state(child.pid, None, None) == "exited"
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=20)


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows Job and process handles")
def test_normal_hidden_owned_child_cleanup_with_populated_seen_is_clean(tmp_path):
    assert _native_cleanup_probe(
        tmp_path,
        "owner.spawn('tiny', [sys.executable, '-c', "
        "'import threading; threading.Event().wait()'], env=os.environ, log=Path(os.devnull))\n"
        "assert owner.seen\n"
        "owner.stop_all(job)\n"
        "assert owner.survivors(job) == {}\n"
        "print(json.dumps({'clean': True, 'seenPopulated': bool(owner.seen)}))\n",
    ) == {"clean": True, "seenPopulated": True}


# Leaves a child behind and exits by itself, as a host that stopped normally can (#743).
_LEAVES_A_CHILD = """
import subprocess, sys, time
from pathlib import Path
while not Path(sys.argv[1]).exists():
    time.sleep(0.01)
child = subprocess.Popen(
    [sys.executable, "-c", "import threading; threading.Event().wait()"],
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    creationflags=subprocess.CREATE_NO_WINDOW)
Path(sys.argv[2]).write_text(str(child.pid))
"""


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows Job and process handles")
def test_a_child_that_outlives_its_ended_root_is_ended_and_counted(tmp_path):
    root = tmp_path / "root.py"
    root.write_text(_LEAVES_A_CHILD, encoding="utf-8")
    go, left = tmp_path / "go", tmp_path / "left"
    assert _native_cleanup_probe(
        tmp_path,
        f"root = owner.spawn('host', [sys.executable, {str(root)!r}, {str(go)!r}, "
        f"{str(left)!r}], env=os.environ, log=Path(os.devnull))\n"
        f"Path({str(go)!r}).touch()\n"
        "assert root.wait(timeout=30) == 0\n"
        f"pid = int(Path({str(left)!r}).read_text())\n"
        "assert pid in job.members() and pid not in owner.seen\n"
        "assert r.started_at(pid) is not None\n"
        "owner.stop_all(job)\n"
        "print(json.dumps({'left': sum(owner.survivors(job).values()),\n"
        "    'running': r.started_at(pid) is not None,\n"
        "    'counted': owner.ended_through_job >= 1}))\n",
    ) == {"left": 0, "running": False, "counted": True}


def _native_cleanup_probe(tmp_path, body):
    """Run in a process of its own: the Job holds whoever makes it, and ends them with it."""
    probe = tmp_path / "cleanup.py"
    probe.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(_PATH.parent)!r})\n"
        "import rehearse_desktop_mvp as r\n"
        "job = r.Containment()\n"
        f"owner = r.Processes(Path({str(tmp_path)!r}))\n" + body,
        encoding="utf-8",
    )
    base = getattr(sys, "_base_executable", sys.executable)
    completed = subprocess.run(
        [base, str(probe)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
        timeout=60,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError({
            "returncode": completed.returncode,
            "cleanup": _cleanup_probe_diagnostics(completed.stdout),
        })
    return json.loads(completed.stdout.splitlines()[-1])


def _cleanup_probe_diagnostics(stdout):
    """Keep bounded categorical counts, never child stdout/stderr or native identities."""
    keys = {
        "current", "first_refusal", "tracked", "job_only", "observation_failed", "stop_failed",
        "wait_budget_ms", "candidates", "exited", "running_or_terminating", "identity_changed",
        "unknown",
    }

    def counts(value):
        if type(value) is dict:
            return {key: counts(item) for key, item in value.items() if key in keys}
        return value if type(value) is int and 0 <= value <= 5000 else None

    records = []
    for line in stdout[-16384:].splitlines():
        prefix, _, payload = line.partition(" ")
        if prefix not in {"[desktop-mvp-cleanup]", "[desktop-mvp-cleanup-settlement]"}:
            continue
        try:
            records.append({"marker": prefix, "counts": counts(json_limits.loads(payload))})
        except (ValueError, RecursionError):
            continue
    return records[-4:]


def test_native_cleanup_failure_retains_only_bounded_counts(tmp_path, monkeypatch):
    """Mutations: lose stdout diagnostics, pass raw output, or retain private fields/values."""
    settlement = '[desktop-mvp-cleanup-settlement] {"wait_budget_ms":5000,"unknown":1}'
    cleanup = '[desktop-mvp-cleanup] {"current":{"job_only":{"unknown":1}}}'
    stdout = '\n'.join([
        'private path C:/secret/image.exe',
        '[untrusted-marker] {"unknown":42}',
        '[desktop-mvp-cleanup] not-json',
        '[desktop-mvp-cleanup] {"private":"secret","unknown":"private.exe"}',
        settlement, cleanup,
    ])
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=1, stdout=stdout, stderr="private stderr C:/secret/image.exe",
    ))
    with pytest.raises(AssertionError) as caught:
        test_normal_hidden_owned_child_cleanup_with_populated_seen_is_clean(tmp_path)
    assert caught.value.args == ({"returncode": 1, "cleanup": [
        {"marker": "[desktop-mvp-cleanup]", "counts": {"unknown": None}},
        {"marker": "[desktop-mvp-cleanup-settlement]",
         "counts": {"wait_budget_ms": 5000, "unknown": 1}},
        {"marker": "[desktop-mvp-cleanup]", "counts": {"current": {"job_only": {"unknown": 1}}}},
    ]},)


def test_cleanup_probe_diagnostics_bounds_records_and_counts(recursion_limit):
    """Mutations: remove record/tail bounds or admit invalid numeric counts.

    The deep record is dropped by the stated JSON depth bound at any recursion limit (#543).
    """
    line = '[desktop-mvp-cleanup] {"unknown":%s}'
    assert _cleanup_probe_diagnostics('\n'.join(line % i for i in range(8))) == [
        {"marker": "[desktop-mvp-cleanup]", "counts": {"unknown": i}} for i in range(4, 8)
    ]
    assert _cleanup_probe_diagnostics((line % 1) + '\n' + 'x' * 16384) == []
    assert _cleanup_probe_diagnostics(
        '[desktop-mvp-cleanup] ' + '{"current":' * 1100 + '0' + '}' * 1100
    ) == []
    for invalid in ['true', '-1', '5001']:
        assert _cleanup_probe_diagnostics(line % invalid) == [
            {"marker": "[desktop-mvp-cleanup]", "counts": {"unknown": None}},
        ]
