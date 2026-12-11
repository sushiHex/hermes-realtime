"""Diagnostic-only queue progress and controlled boundary failures."""

import os
from types import SimpleNamespace

import pytest

from scripts import storage_process
from scripts import storage_queue_diagnostics as diagnostics
from scripts import synthetic_fault_worker as worker

COUPLED = {"action": "synthetic", "case": "queue_capacity_coupled"}


def capture(monkeypatch):
    writes = []
    clock = [0.0]
    monkeypatch.setattr(diagnostics.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(diagnostics.os, "write", lambda fd, raw: writes.append(raw))
    progress = diagnostics.QueueProgress(123)
    return progress, writes, clock


def test_bounded_records_and_private_or_invalid_bytes_never_render(monkeypatch):
    progress, writes, clock = capture(monkeypatch)
    for _ in range(diagnostics.MAX_RECORDS + 1):
        progress.emit("writes")
    assert len(writes) == diagnostics.MAX_RECORDS
    for ordinal in range(64):
        progress.written = ordinal
        for phase in diagnostics.APPEND_PHASES:
            progress.emit_append(phase)
    assert sum(map(len, writes)) + 12 == diagnostics.MAX_BYTES < 4096
    assert diagnostics.decode_progress(b"private credentials", {})[1:] == ("invalid", None)
    for raw in (b"Q", diagnostics.RECORD.pack(81, 255, 0, 0, 0, 0),
                diagnostics.RECORD.pack(81, 0, 65, 0, 0, 0),
                diagnostics.RECORD.pack(81, 0, 0, 1, 0, 0),
                diagnostics.RECORD.pack(81, 0, 0, 0, 60_001, 0),
                diagnostics.RECORD.pack(81, 0, 0, 0, 1, 2),
                b"X" * (diagnostics.MAX_BYTES + 1), b"A",
                diagnostics.APPEND_RECORD.pack(65, 0, 60_001),
                diagnostics.APPEND_RECORD.pack(65, 0, 0) * 2,
                diagnostics.RECORD.pack(81, 0, 0, 0, 0, 0) * (diagnostics.MAX_RECORDS + 1)):
        assert diagnostics.decode_progress(raw, {})[1:] == ("invalid", None)


def test_broken_diagnostic_sink_never_changes_work_exception(monkeypatch):
    progress, _, _ = capture(monkeypatch)
    def broken(*args):
        raise OSError("private sink failure")
    monkeypatch.setattr(diagnostics.os, "write", broken)
    for _ in range(diagnostics.MAX_RECORDS + 1):
        progress.emit("writes")
    assert progress.attempts == diagnostics.MAX_RECORDS


def setup_queue(monkeypatch, tmp_path, *, delayed_write=False):
    from hermes_realtime.evidence import admission, models

    progress, writes, clock = capture(monkeypatch)
    class Scheduler:
        count = 0
        _capacity = SimpleNamespace(max_records=64, max_canonical_bytes=99999,
                                    max_physical_items=64)
        @property
        def credits(self):
            return (self.count, self.count, self.count)
        def prepare(self, snapshot):
            return SimpleNamespace(canonical_bytes=b"synthetic", payload=snapshot.payload)
        def try_admit(self, prepared):
            self.count += 1
            return prepared
        def _try_admit_observed(self, prepared):
            return None, "record_capacity"
        def dequeue_nowait(self):
            return SimpleNamespace(payload=None)
        def complete(self, item):
            self.count -= 1

    sampled = []
    class Spool:
        connection = SimpleNamespace(append_stage=None)
        appends = 0
        closed = 0
        def append_record(self, item):
            self.appends += 1
            if delayed_write and self.appends == 8:
                sampled.append(b"".join(writes))
                clock[0] += 10.001
                raise TimeoutError("private delayed write")
            clock[0] += .001
            return models.StoreDisposition.COMMITTED
        def close(self):
            self.closed += 1

    spool = Spool()
    monkeypatch.setattr(admission, "_new_production_evidence_scheduler_v1", Scheduler)
    monkeypatch.setattr(worker, "_generated", lambda ordinal: SimpleNamespace(
        payload=SimpleNamespace(text="synthetic")))
    case = tmp_path / "case"
    (case / "evidence").mkdir(parents=True)
    monkeypatch.setattr(worker, "_spool", lambda *args: spool)
    monkeypatch.setattr(worker, "_seed", lambda *args, **kwargs: ())
    monkeypatch.setattr(worker, "observe_database", lambda *args: {})
    monkeypatch.setattr(worker, "scan_rejected_source", lambda *args: {})
    monkeypatch.setattr(worker, "inventory", lambda *args: {})
    # _run owns creation; prepare the directory in the fake spool instead.
    import shutil
    shutil.rmtree(case)
    def open_spool(*args):
        (case / "evidence").mkdir(parents=True)
        return spool
    monkeypatch.setattr(worker, "_spool", open_spool)
    return progress, writes, clock, spool, case, sampled


@pytest.mark.parametrize("delayed_write", [True, False])
def test_actual_queue_and_run_distinguish_write_from_reporting_delay(
    monkeypatch, tmp_path, delayed_write,
):
    progress, writes, clock, spool, case, sampled = setup_queue(
        monkeypatch, tmp_path, delayed_write=delayed_write,
    )
    def prepared():
        progress.emit("prepared_report")
        sampled.append(b"".join(writes))
        clock[0] += 10.001
        raise TimeoutError("private delayed reporting")
    with pytest.raises(TimeoutError):
        worker._run(case, "queue_capacity_coupled", prepared, progress)
    count, stage, observed = diagnostics.decode_progress(sampled[0], {})
    assert count == 0 and stage == "unavailable"
    assert spool.closed == 1
    latest = observed["latest"]
    assert latest["phase"] == ("write_entered" if delayed_write else "prepared_report")
    phases = {row["phase"]: row for row in observed["observed"]}
    assert phases["writes"]["admitted"] == 64
    assert phases["writes"]["written"] == (7 if delayed_write else 64)
    assert phases["write_entered"]["written"] == (7 if delayed_write else 63)
    expected_entry_elapsed = 7 if delayed_write else 63
    assert abs(phases["write_entered"]["phase_elapsed_ms"] - expected_entry_elapsed) <= 1
    assert ("inspection" in phases) is not delayed_write
    assert latest["written"] == (7 if delayed_write else 64)
    assert clock[0] > 10


def test_refusal_retains_queue_diagnostic_without_masking_error(monkeypatch, capsys):
    progress, writes, _ = capture(monkeypatch)
    progress.emit("writes")
    progress.emit_append("begin_entered")
    decoded = diagnostics.decode_progress(b"".join(writes), {})
    monkeypatch.setattr(storage_process, "_read_worker_progress", lambda fd: decoded)
    error = TimeoutError("secret transcript path token")
    with (
        pytest.raises(TimeoutError) as caught,
        storage_process._storage_refusal_evidence(123, "synthetic", "queue_capacity_coupled"),
    ):
        raise error
    assert caught.value is error
    import json
    line = capsys.readouterr().out.strip()
    assert "secret" not in line and "123" not in line
    assert json.loads(line.splitlines()[1].removeprefix("[storage-queue]")) == {
        "version": 1, **COUPLED, **decoded[2]["latest"],
    }
    assert json.loads(line.splitlines()[2].removeprefix("[storage-append]")) == {
        "version": 1, **COUPLED, **decoded[2]["append"][0],
    }


@pytest.mark.parametrize(("action", "case", "failure"), [
    ("crash", "queue_capacity_coupled", True), ("synthetic", "deny_filter", True),
    ("synthetic", "deny_filter", False),
])
def test_queue_rows_only_on_matching_case_failure(monkeypatch, capsys, action, case, failure):
    progress, writes, _ = capture(monkeypatch)
    progress.emit("writes")
    decoded = diagnostics.decode_progress(b"".join(writes), {})
    monkeypatch.setattr(storage_process, "_read_worker_progress", lambda fd: decoded)
    error = TimeoutError("private")
    try:
        with storage_process._storage_refusal_evidence(123, action, case):
            if failure:
                raise error
    except TimeoutError as caught:
        assert caught is error
    output = capsys.readouterr().out
    assert "[storage-queue]" not in output
    if not failure:
        assert output == ""


@pytest.mark.parametrize("failure", [False, True])
def test_coupled_case_prints_counters_once_whether_it_passes_or_fails(
    monkeypatch, capsys, failure,
):
    import json

    progress, writes, clock = capture(monkeypatch)
    progress.admitted = 64
    for ordinal in range(2):
        progress.written = ordinal
        progress.emit("write_entered")
        for boundary in diagnostics.APPEND_PHASES:
            clock[0] += .001
            progress.emit_append(boundary)
        progress.written = ordinal + 1
        progress.emit("writes")
    progress.emit("final_sent")
    decoded = diagnostics.decode_progress(b"".join(writes), {})
    reads = []

    def read(fd):
        reads.append(fd)
        return decoded

    monkeypatch.setattr(storage_process, "_read_worker_progress", read)
    error = TimeoutError("private")
    try:
        with storage_process._storage_refusal_evidence(123, "synthetic", "queue_capacity_coupled"):
            if failure:
                raise error
    except TimeoutError as caught:
        assert failure and caught is error
    output = capsys.readouterr().out
    assert "private" not in output
    lines = output.splitlines()
    queue = [json.loads(line.removeprefix("[storage-queue]"))
             for line in lines if line.startswith("[storage-queue]")]
    append = [json.loads(line.removeprefix("[storage-append]"))
              for line in lines if line.startswith("[storage-append]")]
    workers = [line for line in lines if line.startswith("[storage-worker]")]
    assert reads == [123]
    assert queue == [{"version": 1, **COUPLED, **row} for row in decoded[2]["observed"]]
    assert append == [{"version": 1, **COUPLED, **row} for row in decoded[2]["append"]]
    assert {row["boundary"]: row["complete_count"] for row in append}["commit_returned"] == 2
    assert len(workers) == (1 if failure else 0)
    assert len(lines) == len(workers) + len(queue) + len(append)


@pytest.mark.skipif(os.name != "nt", reason="requires Windows nonblocking pipe sampling")
def test_coupled_case_success_reads_counters_after_every_writer_closed(capsys):
    read, write = os.pipe()
    try:
        os.write(write, b"BC")
        progress = diagnostics.QueueProgress(write)
        progress.admitted = 1
        progress.emit("write_entered")
        for boundary in diagnostics.APPEND_PHASES:
            progress.emit_append(boundary)
        progress.written = 1
        progress.emit("final_sent")
        # On success the worker has exited and the parent closed its write end.
        os.close(write)
        write = None
        with storage_process._storage_refusal_evidence(read, "synthetic", "queue_capacity_coupled"):
            pass
    finally:
        if write is not None:
            os.close(write)
        os.close(read)
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("]", 1)[0] + "]" for line in lines] == (
        ["[storage-queue]"] * 2 + ["[storage-append]"] * len(diagnostics.APPEND_PHASES)
    )


def test_failed_diagnostic_writes_leave_queue_result_and_close_unchanged(monkeypatch, tmp_path):
    progress, _, _, spool, _, _ = setup_queue(monkeypatch, tmp_path)
    def broken(*args):
        raise OSError("private diagnostic failure")
    monkeypatch.setattr(diagnostics.os, "write", broken)
    fault, source = worker._queue(spool, (), progress)
    assert spool.appends == 64 and fault["decisions"] == ["committed"] * 64
    assert fault["reason"] == "record_capacity" and fault["drained"] == [0, 0, 0]
    assert source == "synthetic"
    spool.close()
    assert spool.closed == 1
@pytest.mark.skipif(os.name != "nt", reason="requires Windows nonblocking pipe sampling")
def test_real_pipe_retains_mixed_stages_and_maximum_queue_records():
    read, write = os.pipe()
    try:
        os.write(write, b"BICOSFDRPUEZ")
        progress = diagnostics.QueueProgress(write)
        progress.admitted = progress.written = 64
        for _ in range(diagnostics.MAX_RECORDS + 1):
            progress.emit("final_sent")
        for ordinal in range(64):
            progress.written = ordinal
            for boundary in diagnostics.APPEND_PHASES:
                progress.emit_append(boundary)
        progress.written = 63
        progress.emit_append("commit_returned")
        count, stage, queue = storage_process._read_worker_progress(read)
        assert count == 12 and stage == "complete"
        assert queue["latest"]["phase"] == "final_sent"
        assert queue["latest"]["admitted"] == queue["latest"]["written"] == 64
        assert progress.attempts == diagnostics.MAX_RECORDS
        assert progress.append_attempts == diagnostics.MAX_APPEND_RECORDS
        assert {row["boundary"]: row["ordinal"] for row in queue["append"]} == dict.fromkeys(
            diagnostics.APPEND_PHASES, 64,
        )
    finally:
        os.close(write)
        os.close(read)




def test_append_summary_excludes_incomplete_commit(monkeypatch):
    progress, writes, clock = capture(monkeypatch)
    progress.admitted = 64
    intervals = ((0, 3, 5, 9, 20), (21, 24, 26, 30, 40), (41, 44, 46, 50))
    for ordinal, timestamps in enumerate(intervals):
        progress.written = ordinal
        clock[0] = timestamps[0] / 1000
        progress.emit("write_entered")
        for stage, milliseconds in zip(diagnostics.APPEND_PHASES, timestamps[1:], strict=False):
            clock[0] = milliseconds / 1000
            progress.emit_append(stage)
    snapshot = diagnostics.decode_progress(b"".join(writes), {})[2]
    summary = {row["boundary"]: row for row in snapshot["append"]}
    assert summary["commit_entered"]["ordinal"] == 3
    assert summary["commit_returned"]["ordinal"] == 2
    assert summary["commit_returned"]["complete_count"] == 2
    assert summary["commit_returned"]["total_ms"] == 21
    assert summary["commit_returned"]["max_ms"] == 11
    assert summary["begin_entered"]["complete_count"] == 3


def test_transactions_are_numbered_across_rollback_and_commit_without_begin(monkeypatch):
    progress, writes, clock = capture(monkeypatch)
    for phases in (
        diagnostics.APPEND_PHASES,  # 1: committed
        ("begin_entered", "transaction_started", "rollback_returned"),  # 2: rolled back
        ("commit_entered", "commit_returned"),  # 3: script-opened, then committed
        ("begin_entered",),  # 4: abandoned without commit or rollback
        ("begin_entered",),  # 5: blocked at the checkpoint
    ):
        for phase in phases:
            clock[0] += .001
            progress.emit_transaction(phase)
    progress.emit("checkpoint")
    snapshot = diagnostics.decode_progress(b"".join(writes), {})[2]
    assert {row["boundary"]: row["ordinal"] for row in snapshot["append"]} == {
        "begin_entered": 5, "transaction_started": 2,
        "commit_entered": 3, "commit_returned": 3,
    }
    assert snapshot["latest"]["phase"] == "checkpoint"
    assert (snapshot["latest"]["admitted"], snapshot["latest"]["written"]) == (5, 4)


@pytest.mark.parametrize("failure", [False, True])
def test_crash_case_prints_named_steps_with_bounded_case_on_pass_or_fail(
    monkeypatch, capsys, failure,
):
    import json

    progress, writes, clock = capture(monkeypatch)
    for phase in ("spool_open", "spool_ready", "armed"):
        clock[0] += .25
        progress.emit(phase)
    progress.emit_transaction("begin_entered")
    decoded = diagnostics.decode_progress(b"".join(writes), storage_process._WORKER_STAGES)
    monkeypatch.setattr(storage_process, "_read_worker_progress", lambda fd: decoded)
    error = TimeoutError("private")
    case = {
        "action": "crash", "case": "before_rollback_db_latch",
        "crash_mode": 198, "crash_clock": "regressed",
    }
    try:
        with storage_process._storage_refusal_evidence(
            123, "crash", "before_rollback_db_latch", mode=198, clock="regressed",
        ):
            if failure:
                raise error
    except TimeoutError as caught:
        assert failure and caught is error
    lines = capsys.readouterr().out.splitlines()
    rows = [json.loads(line.split("]", 1)[1]) for line in lines]
    assert [line.split("]", 1)[0] + "]" for line in lines] == (
        ["[storage-worker]"] * failure + ["[storage-queue]"] * 3 + ["[storage-append]"]
    )
    assert [row["phase"] for row in rows[failure:failure + 3]] == [
        "spool_open", "spool_ready", "armed",
    ]
    assert rows[failure + 2]["elapsed_ms"] == 750
    assert rows[-1] == {
        "version": 1, **case, "boundary": "begin_entered", "ordinal": 1,
        "elapsed_ms": 750, "complete_count": 0, "total_ms": 0, "max_ms": 0,
    }
    assert all(row.items() >= case.items() for row in rows)


def test_append_connection_observes_rollback_only_when_selected():
    import sqlite3

    with sqlite3.connect(":memory:", factory=diagnostics.ObservedAppendConnection) as conn:
        stages = []
        conn.execute("BEGIN IMMEDIATE")
        conn.rollback()
        conn.append_stage = stages.append
        conn.execute("BEGIN IMMEDIATE")
        conn.rollback()
        assert stages == ["begin_entered", "transaction_started", "rollback_returned"]
        assert not conn.in_transaction


def test_append_connection_observes_success_and_nonfatal_sink_failure():
    import sqlite3

    with sqlite3.connect(":memory:", factory=diagnostics.ObservedAppendConnection) as conn:
        stages = []
        conn.append_stage = stages.append
        conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("BEGIN IMMEDIATE")
        assert stages == ["begin_entered", "transaction_started", "begin_entered"]
        conn.commit()
        assert stages[-2:] == ["commit_entered", "commit_returned"]

        def broken(_):
            raise OSError("private observer failure")

        conn.append_stage = broken
        assert conn.execute("BEGIN IMMEDIATE").connection is conn
        conn.commit()
        assert not conn.in_transaction

        conn.append_stage = None
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
        conn.execute(
            "CREATE TABLE child (pid REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED)"
        )
        conn.append_stage = stages.append
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO child VALUES (1)")
        with pytest.raises(sqlite3.IntegrityError):
            conn.commit()
        assert stages[-1] == "commit_entered"
        conn.rollback()
