from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
rehearsal = importlib.import_module("rehearse_desktop_mvp")

_LOOPBACK = [("127.0.0.1", 123)]
_PUBLIC = [("0.0.0.0", 123)]
_BOTH = [rehearsal.port_table.IPV4, rehearsal.port_table.IPV6]


def queries(monkeypatch, results):
    """Each family's answer, or no answer, and the seconds it took."""
    clock, calls = [0.0], []
    answers = iter(results)

    def listener_rows(port, family):
        calls.append((port, family))
        rows, elapsed = next(answers)
        clock[0] += elapsed
        if rows is None:
            raise rehearsal.port_table.PortTableUnreadable("port_table_api", 5)
        return rows

    monkeypatch.setattr(rehearsal.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(rehearsal.port_table, "listener_rows", listener_rows)
    return clock, calls


@pytest.mark.parametrize("failed_family", [0, 1])
def test_a_family_without_an_answer_refuses_the_whole_observation(
    monkeypatch, capsys, failed_family
):
    """Mutation: read an unreadable family as empty, or return the other family's answer."""
    rows = [(_LOOPBACK, 0), (_LOOPBACK, 0)]
    rows[failed_family] = (None, 0)
    queries(monkeypatch, rows)
    with pytest.raises(rehearsal.ListenerQueryFailure, match="listener_query_unreadable"):
        rehearsal.listeners(7880, deadline=10)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0].removeprefix("[desktop-mvp-listener-refusal] "))
    assert record == {
        "category": "listener_query_unreadable", "completed_families": failed_family,
    }


@pytest.mark.parametrize("deadline", [0, float("inf"), float("nan"), None, "10", True])
def test_expired_or_nonfinite_deadline_never_reads(monkeypatch, deadline):
    _, calls = queries(monkeypatch, [([], 0), ([], 0)])
    with pytest.raises(RuntimeError, match="listener_query_deadline"):
        rehearsal.listeners(7880, deadline=deadline)
    assert calls == []


def test_one_deadline_bounds_both_families(monkeypatch):
    _, calls = queries(monkeypatch, [(_LOOPBACK, 3), ([], 1)])
    assert rehearsal.listeners(7880, deadline=10) == ["127.0.0.1"]
    assert calls == [(7880, family) for family in _BOTH]


@pytest.mark.parametrize(("elapsed", "read"), [((10, 0), 1), ((0, 10), 2)])
def test_late_success_does_not_establish_absence(monkeypatch, elapsed, read):
    _, calls = queries(monkeypatch, [([], seconds) for seconds in elapsed])
    with pytest.raises(RuntimeError, match="listener_query_deadline"):
        rehearsal.listeners(7880, deadline=10)
    assert len(calls) == read


@pytest.mark.parametrize(
    "rows,expected", [([], []), (_LOOPBACK, []), (_PUBLIC, [("fail", "api_not_loopback")])]
)
def test_successful_family_controls_keep_existing_verdicts(monkeypatch, rows, expected):
    queries(monkeypatch, [(rows, 0), ([], 0)])
    addresses = rehearsal.listeners(7880, deadline=10)
    if not rows:
        assert addresses == []
    else:
        assert rehearsal.listener_verdict("api", addresses) == expected


def test_successful_ipv6_answer_is_included(monkeypatch):
    queries(monkeypatch, [(_LOOPBACK, 0), ([("[::1]", 123)], 0)])
    assert rehearsal.listeners(7880, deadline=10) == ["127.0.0.1", "[::1]"]


@pytest.mark.asyncio
async def test_cleanup_query_failure_stays_unknown_and_keeps_first_refusal(
    tmp_path, monkeypatch
):
    first = {"tracked": {"unknown": 1}}
    owner = SimpleNamespace(
        stop_all=lambda *a: 10.0, survivors=lambda *a: {},
        first_cleanup_refusal=first, cleanup_stop_failed=False,
    )
    run = object.__new__(rehearsal.Rehearsal)
    run.browser = run.playwright = run.containment = None
    run.processes = owner
    run.stand_in = SimpleNamespace(close=AsyncMock())
    run.api_port, run.companion_port, run.host_port = 1, 2, 3
    queries(monkeypatch, [(None, 0)])
    record = await run.close()
    assert record["ports_listening"] is None
    assert record["listener_query_failure"] == "listener_query_unreadable"
    assert record["first_cleanup_refusal"] == first


def test_preflight_query_failure_is_failure_not_missing_dependency(monkeypatch, capsys):
    monkeypatch.setattr(rehearsal, "take_rehearsal_lock", lambda: None)

    def preflight(model):
        raise rehearsal.ListenerQueryFailure("listener_query_unreadable")

    monkeypatch.setattr(rehearsal, "preflight", preflight)
    assert rehearsal.main(["--ollama-model", "synthetic"]) == 1
    record = json.loads(capsys.readouterr().out.removeprefix(rehearsal._PREFIX))
    assert record["outcome"] == "failed"
    assert record["category"] == "listener_query_unreadable"


@pytest.mark.asyncio
async def test_step_keeps_named_query_failure():
    run = object.__new__(rehearsal.Rehearsal)
    run.logs, run.records, run.page = [], [], None
    async with run.step("1", "synthetic"):
        raise rehearsal.ListenerQueryFailure("listener_query_unreadable")
    assert run.records[0]["outcome"] == "failed"
    assert run.records[0]["category"] == "listener_query_unreadable"


@pytest.mark.asyncio
async def test_cleanup_ports_share_stop_deadline(monkeypatch):
    run = object.__new__(rehearsal.Rehearsal)
    run.browser = run.playwright = run.containment = None
    run.processes = SimpleNamespace(
        stop_all=lambda *a: 10.0, survivors=lambda *a: {},
        first_cleanup_refusal=None, cleanup_stop_failed=False,
    )
    run.stand_in = SimpleNamespace(close=AsyncMock())
    run.api_port, run.companion_port, run.host_port = 1, 2, 3
    _, calls = queries(monkeypatch, [([], 3), ([], 3), ([], 4)] + [([], 0)] * 5)
    result = await run.close()
    assert result["ports_listening"] is None
    assert result["listener_query_failure"] == "listener_query_deadline"
    assert calls == [(7880, _BOTH[0]), (7880, _BOTH[1]), (1, _BOTH[0])]


def test_stop_returns_existing_wait_deadline(tmp_path, monkeypatch):
    owner = rehearsal.Processes(tmp_path)
    clock = [10.0]
    monkeypatch.setattr(rehearsal.time, "monotonic", lambda: clock[0])

    def snapshot():
        clock[0] = 14.0
        return {}

    monkeypatch.setattr(rehearsal, "process_table", snapshot)
    assert owner.stop_all() == 15.0


@pytest.mark.asyncio
async def test_successful_empty_cleanup_control(monkeypatch):
    run = object.__new__(rehearsal.Rehearsal)
    run.browser = run.playwright = run.containment = None
    run.processes = SimpleNamespace(
        stop_all=lambda *a: 10.0, survivors=lambda *a: {},
        first_cleanup_refusal=None, cleanup_stop_failed=False,
    )
    run.stand_in = SimpleNamespace(close=AsyncMock())
    run.api_port, run.companion_port, run.host_port = 1, 2, 3
    _, calls = queries(monkeypatch, [([], 0)] * 8)
    result = await run.close()
    assert result["ports_listening"] == 0
    assert result["listener_query_failure"] is None
    assert len(calls) == 8


@pytest.mark.asyncio
@pytest.mark.parametrize("ports_listening,expected", [(None, 1), (1, 1), (0, 0)])
async def test_overall_completion_requires_known_absence(
    tmp_path, monkeypatch, ports_listening, expected
):
    run = SimpleNamespace(
        home=tmp_path / "home", logs_dir=tmp_path / "logs", state_dir=tmp_path / "state",
        records=[{"step": "1", "outcome": "as_expected"}], stand_in=SimpleNamespace(requests={}),
        close=AsyncMock(return_value={"processes_left": {}, "ports_listening": ports_listening}),
    )
    for name in (
        "setup", "gate", "start_and_talk", "typed", "delegate", "interrupt", "cancel",
        "reconnect", "restart", "delete", "reload_inputs", "cleanup",
    ):
        setattr(run, name, AsyncMock())
    monkeypatch.setattr(rehearsal, "Rehearsal", lambda *a: run)
    monkeypatch.setattr(rehearsal, "Containment", lambda: None)
    monkeypatch.setattr(rehearsal, "_synthesize_clips", AsyncMock(return_value={}))
    assert await rehearsal._rehearse(tmp_path, "synthetic") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,budget", [("gateway", 240), ("livekit", 30)])
async def test_startup_queries_keep_the_health_deadline(tmp_path, monkeypatch, kind, budget):
    clock, observed = [100.0], []
    run = object.__new__(rehearsal.Rehearsal)
    run.home = run.logs_dir = tmp_path
    run.api_port, run.companion_port = 1, 2
    run.ready = {"gateway": False}
    run.processes = SimpleNamespace(spawn=lambda *a, **k: None, observe=lambda: None)
    run._tail = lambda *a: None
    monkeypatch.setattr(rehearsal.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(rehearsal, "_isolated", lambda *a: {})

    def health(url):
        clock[0] += budget - 1
        return 200, b"OK"

    def listener(port, *, deadline):
        observed.append(deadline)
        clock[0] += 0.1
        return ["127.0.0.1"]

    monkeypatch.setattr(rehearsal, "_http", health)
    monkeypatch.setattr(rehearsal, "listeners", listener)
    monkeypatch.setattr(rehearsal.local_livekit, "verified_server", lambda: None)
    monkeypatch.setattr(rehearsal.local_livekit, "server_command", lambda *a: [])
    step = rehearsal.Step("1", "synthetic", [])
    if kind == "gateway":
        await run._start_gateway(step)
        assert run.ready["gateway"]
        assert len(observed) == 3
    else:
        assert await run._start_livekit(step)
        assert len(observed) == 1
    assert observed == [100 + budget] * len(observed)
