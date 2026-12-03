"""Transparent test observers must not own rollover outcomes or resources."""

import json
from threading import Lock
from types import SimpleNamespace

import pytest

from tests.support import rollover_diagnostics as diagnostic


def fake_runtime():
    result = object()
    calls = []
    def called(*args, **kwargs):
        calls.append((args, kwargs))
        return result
    spool = SimpleNamespace(append_record=called, rollover_session=called, drain_and_close=called)
    daemon = SimpleNamespace(_spool_factory=lambda: spool, append_record=called,
                             rollover_session=called, drain_and_close=called)
    runtime = SimpleNamespace(
        _rollover_claimed=called, _accept_rollover_handoff=called,
        _complete_capacity_rollover=called, create_sqlite_transport=lambda: daemon,
        _rollover_lock=Lock(), _active_rollover=None, _rollover_handoffs={},
        _rollover_tasks=set(), _completed_rollovers={},
    )
    return runtime, daemon, spool, calls, result


def test_each_observed_boundary_calls_original_once_and_preserves_identity(monkeypatch):
    runtime, daemon, spool, calls, result = fake_runtime()
    probe = diagnostic.RolloverDiagnostics(runtime, monkeypatch)
    assert runtime.create_sqlite_transport() is daemon
    assert daemon._spool_factory() is spool
    argument = object()
    for target, methods in (
        (runtime, ("_rollover_claimed", "_accept_rollover_handoff", "_complete_capacity_rollover")),
        (daemon, ("append_record", "rollover_session", "drain_and_close")),
        (spool, ("append_record", "rollover_session", "drain_and_close")),
    ):
        for method in methods:
            assert getattr(target, method)(argument, key=argument) is result
    assert calls == [((argument,), {"key": argument})] * 9
    assert all(row[:3] == [1, 1, 0] for row in probe.calls.values())


def test_diagnostic_clock_failure_cannot_prevent_actual_call_or_replace_exception(monkeypatch):
    runtime, _, _, calls, result = fake_runtime()
    probe = diagnostic.RolloverDiagnostics(runtime, monkeypatch)
    def broken():
        raise OSError("private clock")
    monkeypatch.setattr(diagnostic, "monotonic", broken)
    assert runtime._rollover_claimed("private argument") is result
    assert len(calls) == 1 and probe.complete is False
    error = RuntimeError("private path token transcript")
    def refused(*args):
        raise error
    monkeypatch.setattr(runtime, "_rollover_claimed", refused)
    probe.wrap(runtime, "_rollover_claimed", "claim")
    with pytest.raises(RuntimeError) as caught:
        runtime._rollover_claimed(object())
    assert caught.value is error


def test_snapshot_is_bounded_private_and_never_waits_for_runtime_lock(monkeypatch, capsys):
    runtime, _, _, _, _ = fake_runtime()
    probe = diagnostic.RolloverDiagnostics(runtime, monkeypatch)
    runtime._rollover_lock.acquire()
    try:
        for _ in range(20):
            probe.capture("private phase")
    finally:
        runtime._rollover_lock.release()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5 * 15
    rows = [json.loads(line.removeprefix("[rollover-chain]")) for line in lines]
    assert "private" not in "\n".join(lines)
    assert all(row["phase"] == "unknown" for row in rows)
    assert all(row["state_available"] is False for row in rows if row["kind"] == "state")


def test_capture_sink_failure_and_counter_contention_are_nonfatal(monkeypatch):
    runtime, _, _, calls, result = fake_runtime()
    probe = diagnostic.RolloverDiagnostics(runtime, monkeypatch)
    probe.lock.acquire()
    try:
        assert runtime._rollover_claimed(object()) is result
    finally:
        probe.lock.release()
    assert len(calls) == 1 and probe.complete is False
    def broken(*args, **kwargs):
        raise OSError("private sink")
    monkeypatch.setattr("builtins.print", broken)
    probe.capture("wait_failed")


def test_unavailable_counters_are_explicit_before_any_completeness_claim(monkeypatch, capsys):
    runtime, _, _, _, _ = fake_runtime()
    probe = diagnostic.RolloverDiagnostics(runtime, monkeypatch)
    probe.lock.acquire()
    try:
        probe.capture("wait_failed")
    finally:
        probe.lock.release()
    rows = [json.loads(line.removeprefix("[rollover-chain]"))
            for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 6
    assert rows[0]["observer_complete"] is False
    assert rows[0]["counters_available"] is False


def test_observed_stage_results_keep_truth_and_trace_completeness(monkeypatch, capsys):
    from hermes_realtime.production_observation import (
        RolloverObservationV1,
        RolloverResultV1,
        RolloverStageV1,
    )
    runtime, _, _, _, _ = fake_runtime()
    probe = diagnostic.RolloverDiagnostics(runtime, monkeypatch)
    records = (
        RolloverObservationV1(RolloverStageV1.QUEUED, RolloverResultV1.ACCEPTED),
        RolloverObservationV1(RolloverStageV1.TERMINAL, RolloverResultV1.FAULTED),
        SimpleNamespace(stage="private content", result="private content"),
    )
    probe.observe(records, False)
    probe.capture("wait_failed")
    text = capsys.readouterr().out
    rows = [json.loads(line.removeprefix("[rollover-chain]")) for line in text.splitlines()]
    assert rows[0]["trace_complete"] is False
    observations = {row["stage"]: row for row in rows if row["kind"] == "observation"}
    assert observations["queued"]["accepted"] == observations["queued"]["count"] == 1
    assert observations["terminal"]["faulted"] == observations["terminal"]["count"] == 1
    assert observations["durable"]["count"] == 0
    assert "private" not in text
