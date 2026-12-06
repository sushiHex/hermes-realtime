"""Diagnostic-only queue progress and controlled boundary failures."""

import os
from types import SimpleNamespace

import pytest

from scripts import storage_process
from scripts import storage_queue_diagnostics as diagnostics
from scripts import synthetic_fault_worker as worker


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
    assert sum(map(len, writes)) + 12 == diagnostics.MAX_BYTES < 4096
    assert diagnostics.decode_progress(b"private credentials", {})[1:] == ("invalid", None)
    for raw in (b"Q", diagnostics.RECORD.pack(81, 255, 0, 0, 0, 0),
                diagnostics.RECORD.pack(81, 0, 65, 0, 0, 0),
                diagnostics.RECORD.pack(81, 0, 0, 1, 0, 0),
                diagnostics.RECORD.pack(81, 0, 0, 0, 60_001, 0),
                diagnostics.RECORD.pack(81, 0, 0, 0, 1, 2),
                b"X" * (diagnostics.MAX_BYTES + 1),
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
        "version": 1, **decoded[2]["latest"],
    }


@pytest.mark.parametrize(("action", "case", "failure"), [
    ("crash", "queue_capacity_coupled", True), ("synthetic", "deny_filter", True),
    ("synthetic", "queue_capacity_coupled", False),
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
        count, stage, queue = storage_process._read_worker_progress(read)
        assert count == 12 and stage == "complete"
        assert queue["latest"]["phase"] == "final_sent"
        assert queue["latest"]["admitted"] == queue["latest"]["written"] == 64
        assert progress.attempts == diagnostics.MAX_RECORDS
    finally:
        os.close(write)
        os.close(read)


