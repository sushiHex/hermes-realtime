"""Bounded, one-way synthetic queue progress; never an acceptance input.

Times describe the last completed observation, not time inside a blocked call.
The next phase's first timestamp also bounds the preceding close/inspection.
A write_entered sample records completed writes before entering the next append.
It shares the writes phase timer with the post-append sample.
The packaged crash driver reuses these records: its steps are the last four phases,
and admitted/written count SQLite transactions entered/left (emit_transaction).
"""

from __future__ import annotations

import os
import sqlite3
import struct
import time
from collections.abc import Callable
from typing import Any

PHASES = (
    "admission", "writes", "initial_close", "inspection", "scan",
    "prepared_report", "prepared_sent", "purge", "final_report", "final_sent",
    "write_entered", "spool_open", "spool_ready", "armed", "checkpoint",
)
RECORD = struct.Struct("<BBHHII")
MAX_RECORDS = 208
APPEND_PHASES = ("begin_entered", "transaction_started", "commit_entered", "commit_returned")
APPEND_RECORD = struct.Struct("<BBH")
MAX_APPEND_RECORDS = 64 * len(APPEND_PHASES)
MAX_BYTES = MAX_RECORDS * RECORD.size + MAX_APPEND_RECORDS * APPEND_RECORD.size + 12


class ObservedAppendConnection(sqlite3.Connection):
    """Diagnostic connection for owned synthetic tests, disabled outside a selected append."""

    append_stage: Callable[[str], None] | None = None

    def _observe_append(self, phase: str) -> None:
        try:
            if self.append_stage is not None:
                self.append_stage(phase)
        except Exception:
            pass

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        if self.append_stage is None or sql != "BEGIN IMMEDIATE":
            return super().execute(sql, *args, **kwargs)
        # _append has finished planning when it reaches this exact statement.
        self._observe_append("begin_entered")
        cursor = super().execute(sql, *args, **kwargs)
        self._observe_append("transaction_started")
        return cursor

    def commit(self) -> None:
        if self.append_stage is None:
            return super().commit()
        self._observe_append("commit_entered")
        super().commit()
        self._observe_append("commit_returned")

    def rollback(self) -> None:
        if self.append_stage is None:
            return super().rollback()
        super().rollback()
        self._observe_append("rollback_returned")


class QueueProgress:
    def __init__(self, fd: int | None) -> None:
        self.fd = fd
        self.started = time.monotonic()
        self.phase_started = self.started
        self.phase = ""
        self.admitted = 0
        self.written = 0
        self.attempts = 0
        self.append_attempts = 0
        self.transaction_open = False

    def emit(self, phase: str) -> None:
        # All work remains outside this best-effort diagnostic boundary. The
        # lifetime byte limit is below the anonymous pipe's 4 KiB buffer.
        try:
            if phase not in PHASES or self.attempts >= MAX_RECORDS:
                return
            self.attempts += 1
            now = time.monotonic()
            timing_phase = "writes" if phase == "write_entered" else phase
            if timing_phase != self.phase:
                self.phase, self.phase_started = timing_phase, now
            raw = RECORD.pack(
                ord("Q"), PHASES.index(phase),
                min(64, max(0, self.admitted)), min(64, max(0, self.written)),
                int(min(60_000, max(0, (now - self.started) * 1000))),
                int(min(60_000, max(0, (now - self.phase_started) * 1000))),
            )
            if self.fd is not None:
                os.write(self.fd, raw)
        except Exception:
            pass

    def emit_append(self, phase: str) -> None:
        try:
            if (
                phase not in APPEND_PHASES or self.append_attempts >= MAX_APPEND_RECORDS
                or not 0 <= self.written < 64
            ):
                return
            self.append_attempts += 1
            # The ordinal and four-stage index fit in one byte.
            index = self.written * len(APPEND_PHASES) + APPEND_PHASES.index(phase)
            elapsed = int(min(60_000, max(0, (time.monotonic() - self.started) * 1000)))
            if self.fd is not None:
                os.write(self.fd, APPEND_RECORD.pack(ord("A"), index, elapsed))
        except Exception:
            pass

    def emit_transaction(self, phase: str) -> None:
        """Number each transaction by its entry: a BEGIN, or a commit with none open.

        Commit or rollback leaves it; a transaction still open at the next entry
        is counted as left, so ordinals stay strictly increasing.
        """
        try:
            if phase == "begin_entered" or (
                phase == "commit_entered" and not self.transaction_open
            ):
                if self.transaction_open:
                    self.written += 1
                self.admitted += 1
                self.transaction_open = True
            self.emit_append(phase)
            if phase in {"commit_returned", "rollback_returned"} and self.transaction_open:
                self.written += 1
                self.transaction_open = False
        except Exception:
            pass


def _append_summary(
    entered: dict[int, int], stages: list[dict[int, int]],
) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    previous = entered
    for boundary, marks in zip(APPEND_PHASES, stages, strict=True):
        if marks:
            ordinal = max(marks)
            durations = [
                elapsed - previous[index] for index, elapsed in marks.items()
                if index in previous and elapsed >= previous[index]
            ]
            rows.append({
                "boundary": boundary, "ordinal": ordinal, "elapsed_ms": marks[ordinal],
                "complete_count": len(durations), "total_ms": min(60_000, sum(durations)),
                "max_ms": max(durations, default=0),
            })
        previous = marks
    return rows


def decode_progress(raw: bytes, stages: dict[int, str]) -> tuple[int, str, dict[str, Any] | None]:
    """Decode only fixed categories/counts; malformed bytes never become text."""
    count, queue_count, offset = 0, 0, 0
    stage = "unavailable"
    latest = None
    history = {}
    entered: dict[int, int] = {}
    append_marks: list[dict[int, int]] = [{} for _ in APPEND_PHASES]
    previous_append_index = -1
    if len(raw) > MAX_BYTES:
        return len(raw), "invalid", None
    while offset < len(raw):
        code = raw[offset]
        if code == ord("Q"):
            if len(raw) - offset < RECORD.size or queue_count >= MAX_RECORDS:
                return count, "invalid", None
            _, phase, admitted, written, elapsed, phase_elapsed = RECORD.unpack_from(raw, offset)
            if (
                phase >= len(PHASES) or admitted > 64 or written > admitted
                or elapsed > 60_000 or phase_elapsed > elapsed
            ):
                return count, "invalid", None
            queue_count += 1
            latest = {
                "phase": PHASES[phase], "admitted": admitted, "written": written,
                "elapsed_ms": elapsed, "phase_elapsed_ms": phase_elapsed,
            }
            history[PHASES[phase]] = latest
            if PHASES[phase] == "write_entered" and written < 64:
                entered[written + 1] = elapsed
            offset += RECORD.size
        elif code == ord("A"):
            if len(raw) - offset < APPEND_RECORD.size:
                return count, "invalid", None
            _, index, elapsed = APPEND_RECORD.unpack_from(raw, offset)
            if index <= previous_append_index or elapsed > 60_000:
                return count, "invalid", None
            previous_append_index = index
            ordinal, phase = divmod(index, len(APPEND_PHASES))
            append_marks[phase][ordinal + 1] = elapsed
            offset += APPEND_RECORD.size
        else:
            count += 1
            if code not in stages or count > 12:
                return len(raw), "invalid", None
            stage = stages[code]
            offset += 1
    append = _append_summary(entered, append_marks)
    if latest is None and not append:
        return count, stage, None
    progress = {"latest": latest, "observed": list(history.values())}
    if append:
        progress["append"] = append
    return count, stage, progress
