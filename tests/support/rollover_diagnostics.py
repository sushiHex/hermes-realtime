"""Test-only, non-authoritative observation of the real rollover boundaries."""

from __future__ import annotations

import json
import sqlite3
from threading import Lock
from time import monotonic

KINDS = (
    "claim", "handoff", "completion", "submit_append", "submit_rollover", "submit_drain",
    "store_append", "store_rollover", "store_drain",
)
APPEND_STAGES = (
    "append_plan", "begin_entered", "transaction_started", "commit_entered", "commit_returned",
)
RESULTS = ("accepted", "committed", "idempotent", "rejected", "faulted", "closed")


class RolloverDiagnostics:
    def __init__(self, runtime, monkeypatch, *, append_stages=False):
        self.runtime = runtime
        self.monkeypatch = monkeypatch
        self.started = monotonic()
        self.lock = Lock()
        self.complete = True
        self.snapshots = 0
        kinds = KINDS + APPEND_STAGES if append_stages else KINDS
        self.calls = {kind: [0, 0, 0, 0, 0] for kind in kinds}
        self.observed = {
            stage: [0] * len(RESULTS)
            for stage in ("claimed", "queued", "durable", "published", "terminal")
        }
        self.observation_complete = False
        self.daemon = None
        for method, kind in (
            ("_rollover_claimed", "claim"), ("_accept_rollover_handoff", "handoff"),
            ("_complete_capacity_rollover", "completion"),
        ):
            self.wrap(runtime, method, kind)
        factory = runtime.create_sqlite_transport

        def create():
            daemon = factory()
            self.daemon = daemon
            spool_factory = daemon._spool_factory

            def spool_create():
                spool = spool_factory()
                if append_stages:
                    self.observe_append_stages(spool)
                for method, kind in (
                    ("append_record", "store_append"), ("rollover_session", "store_rollover"),
                    ("drain_and_close", "store_drain"),
                ):
                    self.wrap(spool, method, kind)
                return spool

            monkeypatch.setattr(daemon, "_spool_factory", spool_create)
            for method, kind in (
                ("append_record", "submit_append"), ("rollover_session", "submit_rollover"),
                ("drain_and_close", "submit_drain"),
            ):
                self.wrap(daemon, method, kind)
            return daemon

        monkeypatch.setattr(runtime, "create_sqlite_transport", create)

    def observe_append_stages(self, spool):
        from scripts.storage_queue_diagnostics import ObservedAppendConnection

        if spool._factory is not sqlite3.Connection:
            self.complete = False
            return
        self.monkeypatch.setattr(spool, "_factory", ObservedAppendConnection)
        append = spool.append_record
        plan = spool._plan_append

        def stage(kind):
            self.tick(kind, 0)

        def append_record(*args, **kwargs):
            connection = spool._connection
            if not isinstance(connection, ObservedAppendConnection):
                self.complete = False
                return append(*args, **kwargs)
            connection.append_stage = stage
            try:
                return append(*args, **kwargs)
            finally:
                connection.append_stage = None

        def plan_append(*args, **kwargs):
            connection = spool._connection
            if (
                not isinstance(connection, ObservedAppendConnection)
                or connection.append_stage is not stage
            ):
                return plan(*args, **kwargs)
            self.tick("append_plan", 0)
            try:
                result = plan(*args, **kwargs)
            except BaseException:
                self.tick("append_plan", 2)
                raise
            self.tick("append_plan", 1)
            return result

        self.monkeypatch.setattr(spool, "append_record", append_record)
        self.monkeypatch.setattr(spool, "_plan_append", plan_append)

    def tick(self, kind, index):
        try:
            self._tick(kind, index)
        except Exception:
            self.complete = False

    def _tick(self, kind, index):
        if not self.lock.acquire(blocking=False):
            self.complete = False
            return
        try:
            row = self.calls[kind]
            if row[index] >= 65535:
                self.complete = False
            row[index] = min(65535, row[index] + 1)
            elapsed = int(min(60_000, max(0, (monotonic() - self.started) * 1000)))
            if index == 0 and row[0] == 1:
                row[3] = elapsed
            row[4] = elapsed
        finally:
            self.lock.release()

    def wrap(self, target, name, kind):
        original = getattr(target, name)

        def observed(*args, **kwargs):
            self.tick(kind, 0)
            try:
                result = original(*args, **kwargs)
            except BaseException:
                self.tick(kind, 2)
                raise
            self.tick(kind, 1)
            return result

        self.monkeypatch.setattr(target, name, observed)

    def observe(self, records, complete):
        from hermes_realtime.production_observation import RolloverObservationV1

        try:
            self.observation_complete = complete is True
            self.observed = {
                stage: [min(65535, sum(
                    type(record) is RolloverObservationV1 and record.stage.value == stage
                    and record.result.value == result for record in records
                )) for result in RESULTS]
                for stage in self.observed
            }
        except Exception:
            self.complete = False

    def capture(self, phase):
        """Never wait for runtime locks, alter an outcome, or inspect payloads."""
        try:
            if self.snapshots >= 5:
                return
            self.snapshots += 1
            phase = phase if phase in {
                "wait_returned", "wait_failed", "close_returned", "close_failed", "test_final",
            } else "unknown"
            available = self.runtime._rollover_lock.acquire(blocking=False)
            active = signaled = False
            handoffs = tasks = completed = 0
            if available:
                try:
                    current = self.runtime._active_rollover
                    active = current is not None
                    signaled = current is not None and current[0].ticket.event.is_set()
                    handoffs = len(self.runtime._rollover_handoffs)
                    tasks = len(self.runtime._rollover_tasks)
                    completed = len(self.runtime._completed_rollovers)
                finally:
                    self.runtime._rollover_lock.release()
            counters_available = self.lock.acquire(blocking=False)
            rows = ()
            if counters_available:
                try:
                    rows = tuple((kind, tuple(row)) for kind, row in self.calls.items())
                finally:
                    self.lock.release()
            else:
                self.complete = False
            print("[rollover-chain]" + json.dumps({
                "version": 1, "kind": "state",
                "phase": phase if phase in {
                    "wait_returned", "wait_failed", "close_returned", "close_failed", "test_final",
                } else "unknown",
                "elapsed_ms": int(min(60_000, max(0, (monotonic() - self.started) * 1000))),
                "state_available": bool(available), "active": bool(active),
                "ticket_signaled": bool(signaled), "handoffs": int(min(65535, handoffs)),
                "tasks": int(min(65535, tasks)), "completed": int(min(65535, completed)),
                "observer_complete": bool(self.complete),
                "counters_available": bool(counters_available),
                "trace_complete": bool(self.observation_complete),
            }, sort_keys=True), flush=True)
            for kind, row in rows:
                print("[rollover-chain]" + json.dumps({
                    "version": 1,
                    "phase": phase if phase in {
                        "wait_returned", "wait_failed", "close_returned", "close_failed",
                        "test_final",
                    } else "unknown",
                    "kind": kind if kind in KINDS or kind in APPEND_STAGES else "unknown",
                    "entered": int(row[0]), "returned": int(row[1]), "failed": int(row[2]),
                    "first_ms": int(row[3]), "last_ms": int(row[4]),
                }, sort_keys=True), flush=True)
            for stage, counts in self.observed.items():
                print("[rollover-chain]" + json.dumps({
                    "version": 1, "kind": "observation",
                    "phase": phase if phase in {
                        "wait_returned", "wait_failed", "close_returned", "close_failed",
                        "test_final",
                    } else "unknown",
                    "stage": stage if stage in {
                        "claimed", "queued", "durable", "published", "terminal",
                    } else "unknown",
                    "count": int(sum(counts)),
                    "accepted": int(counts[0]), "committed": int(counts[1]),
                    "idempotent": int(counts[2]), "rejected": int(counts[3]),
                    "faulted": int(counts[4]), "closed": int(counts[5]),
                }, sort_keys=True), flush=True)
        except Exception:
            self.complete = False
