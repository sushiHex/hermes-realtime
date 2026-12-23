"""A crash worker that dies early says why: one bounded frame, and its exit code (#246)."""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
import spool_crash_worker as worker
import test_sqlite_spool as harness

FAILPOINT = "after_sentinel_init_create"
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Task 5D crash workers")


def failure_message(case_root) -> str:
    with pytest.raises(pytest.fail.Exception) as failed:
        harness.run_task_5d_worker(case_root, FAILPOINT, 198)
    return str(failed.value)


@windows_only
def test_an_error_the_worker_raises_is_named(tmp_path):
    assert re.fullmatch(
        rf"worker failed before the '{FAILPOINT}' protocol frame \(exit 0x1\): "
        r"FileExistsError, EEXIST, WinError 183, spool_crash_worker:\d+",
        failure_message(tmp_path),
    )


@windows_only
def test_a_failure_that_create_epoch_reports_only_as_faulted_is_named(tmp_path):
    # The product refuses a store inside a checkout; create_epoch keeps just the fault.
    (tmp_path / ".git").mkdir()

    assert re.fullmatch(
        rf"worker failed before the '{FAILPOINT}' protocol frame \(exit 0x1\): "
        r"other, path_invalid, storage_security:\d+",
        failure_message(tmp_path / "case"),
    )


@windows_only
def test_a_worker_that_dies_without_a_word_leaves_its_exit_code(monkeypatch, tmp_path):
    launch = subprocess.Popen
    dies = ["-I", "-c", "import os; os._exit(0xC0000005 - (1 << 32))"]
    monkeypatch.setattr(
        subprocess, "Popen", lambda command, **options: launch([command[0], *dies], **options)
    )

    assert failure_message(tmp_path / "case") == (
        f"worker exited before the '{FAILPOINT}' protocol frame (exit 0xC0000005)"
    )


def frame_for(capsys, error: Exception) -> dict[str, object]:
    worker._emit_crash_failure(error)
    return json.loads(capsys.readouterr().out)


def test_the_frame_carries_numbers_and_known_names_only(capsys):
    frame = frame_for(capsys, PermissionError(13, "PRIVATE-TEXT", "PRIVATE-PATH", 32))

    assert frame == {
        "protocolVersion": 1,
        "state": "FAILED",
        "exception": "PermissionError",
        "errno": "EACCES",
        "winerror": 32 if sys.platform == "win32" else None,
        "fault": None,
        "line": None,
    }


def test_the_operating_system_error_behind_a_latched_failure_is_shown(capsys, monkeypatch):
    from hermes_realtime.evidence.sqlite_spool import SQLiteEvidenceSpool
    from hermes_realtime.evidence.storage_security import EvidenceStorageError, WriterFault

    monkeypatch.setattr(worker, "_LATCHED", None)
    monkeypatch.setattr(SQLiteEvidenceSpool, "_latch", lambda self, fault: None)
    worker._keep_latched_failures()
    try:
        raise EvidenceStorageError(WriterFault.PATH_INVALID, "PRIVATE") from OSError(22, "PRIVATE")
    except EvidenceStorageError:
        SQLiteEvidenceSpool._latch(None, WriterFault.PATH_INVALID)
    # Only the first latched failure is the cause; later ones follow from it.
    SQLiteEvidenceSpool._latch(None, WriterFault.STORE_CORRUPT)

    frame = frame_for(capsys, RuntimeError("returned without crashing"))

    assert (frame["exception"], frame["errno"], frame["fault"]) == (
        "OSError",
        "EINVAL",
        "path_invalid",
    )
    assert "PRIVATE" not in json.dumps(frame)

    # A later error of its own is not blamed on the latch: a clock rollback latches on purpose.
    later = frame_for(capsys, FileNotFoundError(2, "PRIVATE"))
    assert (later["exception"], later["errno"], later["fault"]) == (
        "FileNotFoundError",
        "ENOENT",
        "path_invalid",
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("exception", "PRIVATE"),
        ("exception", None),
        ("exception", ["OSError"]),
        ("errno", "PRIVATE"),
        ("winerror", "32"),
        ("winerror", True),
        ("winerror", 1 << 32),
        ("fault", "PRIVATE"),
        ("line", "C:/PRIVATE:1"),
        ("line", "sqlite_spool:1\nPRIVATE"),
        ("protocolVersion", True),
        ("state", "READY"),
        ("extra", "PRIVATE"),
    ],
)
def test_a_frame_with_anything_else_in_it_is_refused(capsys, field, value):
    frame = frame_for(capsys, RuntimeError("returned without crashing"))
    assert worker.crash_failure_text(frame) == "RuntimeError"

    assert worker.crash_failure_text(frame | {field: value}) is None


@windows_only
def test_the_parent_does_not_repeat_a_frame_it_refuses(monkeypatch, tmp_path):
    line = json.dumps({"state": "FAILED", "line": "PRIVATE-CHILD-CONTENT"}) + "\n"
    child = SimpleNamespace(stdout=io.StringIO(line), pid=1, poll=lambda: 1, wait=lambda timeout: 1)
    monkeypatch.setattr(subprocess, "Popen", lambda *arguments, **options: child)

    assert failure_message(tmp_path / "case") == (
        f"worker failed before the '{FAILPOINT}' protocol frame (exit 0x1): invalid failure frame"
    )


def test_the_frame_stays_out_of_main_which_the_storage_worker_calls(monkeypatch, tmp_path, capsys):
    def refuse(*_arguments):
        raise OSError(22, "PRIVATE")

    monkeypatch.setattr(worker, "_run_first_create", refuse)
    with pytest.raises(OSError, match="PRIVATE"):
        worker.main(
            ["--case-root", str(tmp_path / "case"), "--failpoint", FAILPOINT, "--exit-mode", "198"]
        )

    assert capsys.readouterr().out == ""
