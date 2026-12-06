"""Bounded, one-way synthetic queue progress; never an acceptance input.

Times describe the last completed observation, not time inside a blocked call.
The next phase's first timestamp also bounds the preceding close/inspection.
A write_entered sample records completed writes before entering the next append.
It shares the writes phase timer with the post-append sample.
"""

from __future__ import annotations

import os
import struct
import time
from typing import Any

PHASES = (
    "admission", "writes", "initial_close", "inspection", "scan",
    "prepared_report", "prepared_sent", "purge", "final_report", "final_sent",
    "write_entered",
)
RECORD = struct.Struct("<BBHHII")
MAX_RECORDS = 208
MAX_BYTES = MAX_RECORDS * RECORD.size + 12


class QueueProgress:
    def __init__(self, fd: int | None) -> None:
        self.fd = fd
        self.started = time.monotonic()
        self.phase_started = self.started
        self.phase = ""
        self.admitted = 0
        self.written = 0
        self.attempts = 0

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


def decode_progress(raw: bytes, stages: dict[int, str]) -> tuple[int, str, dict[str, Any] | None]:
    """Decode only fixed categories/counts; malformed bytes never become text."""
    count, queue_count, offset = 0, 0, 0
    stage = "unavailable"
    latest = None
    history = {}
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
            offset += RECORD.size
        else:
            count += 1
            if code not in stages or count > 12:
                return len(raw), "invalid", None
            stage = stages[code]
            offset += 1
    return count, stage, (
        {"latest": latest, "observed": list(history.values())} if latest is not None else None
    )
