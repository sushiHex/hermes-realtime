"""Private Windows process and pipe owner for the archived equivalence harness."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import socket
import struct
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from scripts import candidate_source_archive_oracle as archives
from scripts import qualify_evidence_slice_zero as core
from scripts.candidate_e2e_fast_track import _materialize_archive
from scripts.task13_artifact_orchestrator import CandidateIdentityV1

_MAX_FRAME = 256 * 1024
_OWNED_CLOSE_ARMS = frozenset({
    "ordinary_disabled", "ordinary_consented", "retry_disabled", "retry_consented",
    "cancelled_disabled", "cancelled_consented", "perturbed",
})
_OWNED_CLOSE_PHASES = frozenset({
    "start_host", "connect_activate", "consent_capture", "typed_input", "typed_completion",
    "voice_ready", "pcm_publication", "voice_completion", "close_first", "close_retry",
    "close_wait_provider", "close_join_owner", "close_cancel_caller", "close_release_provider",
    "close_validate", "close_cleanup",
})
_OWNED_CLOSE_STAGES = frozenset(
    arm + "." + phase for arm in _OWNED_CLOSE_ARMS for phase in _OWNED_CLOSE_PHASES
)
_OVERFLOW_CLOSE_STAGES = frozenset({
    "overflow_disabled.close_first", "overflow_consented.close_first",
})
_DIAGNOSTIC_STAGES = {
    "owned_close_faults": _OWNED_CLOSE_STAGES,
    "over_budget_turn": _OVERFLOW_CLOSE_STAGES,
}
_CLOSE_STAGES = _OWNED_CLOSE_STAGES | _OVERFLOW_CLOSE_STAGES
_CLOSE_DRIVER_STAGES = frozenset(
    arm + "." + phase for arm in _OWNED_CLOSE_ARMS for phase in _OWNED_CLOSE_PHASES
    if phase.startswith("close_")
) | _OVERFLOW_CLOSE_STAGES
_OWNED_CLOSE_BOUNDARIES = frozenset({
    "none_observed", "trace_incomplete", "unavailable", "rollover_settlement.timed_out",
}) | frozenset(
    stage + "." + result
    for stage in (
        "binding_cleanup", "browser_client", "consent_settlement", "epoch_retirement",
        "evidence_runtime", "foreground_close", "host_work", "launcher", "livekit_worker",
        "retention_cancellation", "revoke_observer_cancellation", "session_worker",
        "speech_loop", "transport_close", "update_executor", "writer_drain", "writer_stop",
    )
    for result in ("cancelled", "failed", "timed_out")
)
_LAUNCHER_COMPONENTS = (
    "runtime", "verifier",
    "provider[0]", "provider[1]", "provider[2]", "provider[3]", "provider[4]",
)
_LAUNCHER_REMAINING = frozenset({"none", "unavailable"}) | frozenset(
    ",".join(parts)
    for count in range(1, len(_LAUNCHER_COMPONENTS) + 1)
    for parts in combinations(_LAUNCHER_COMPONENTS, count)
)
# Rollover settlement snapshot (#634): fixed tokens and bounded integers only.
_ROLLOVER_CLASSES = frozenset({
    "cleared", "late_signal", "not_queued", "writer_behind", "writer_in_item",
    "completion_raised", "writer_died", "writer_stopped",
})
_ROLLOVER_RESULTS = frozenset({
    "none", "committed", "idempotent", "conflict_tainted", "rejected_state", "faulted", "other",
})
_ROLLOVER_WRITER_DEATHS = frozenset({
    "none", "RuntimeError", "ReservationError", "AssertionError", "ValueError", "TypeError",
    "KeyError", "OSError", "TimeoutError", "other",
})
_ROLLOVER_MAX_AHEAD = 64
# Innermost Python function of the dispatcher and spool daemon threads (#634).
# Idle threads sit in ``wait`` (queue/condition); a spool job runs through
# ``_run`` -> ``_execute`` -> a spool operation -> its private steps. SQLite and
# fsync are C calls, so the innermost Python frame is the spool step that made them.
_ROLLOVER_FRAMES = frozenset({
    "wait", "get", "get_blocking", "_run", "_execute", "_shutdown", "close",
    "dispatch_item", "_call_transport", "_submit", "lambda", "_complete_capacity_rollover",
    "append_record", "append_binding_close", "_append_admitted", "_append", "_write_chain",
    "_plan_append", "_check_quotas", "_insert_event", "_advance_high_water", "_previous_hash",
    "_record_hash", "_taint_session", "_record_conflict", "_write_new_file",
    "create_epoch", "seal_epoch", "rollover_session", "expire_session", "drain_and_close",
    "commit_revoke_request", "finalize_revoke", "_progress_erasure",
})
_ROLLOVER_FIELDS: tuple[tuple[str, frozenset[str]], ...] = (
    ("class", _ROLLOVER_CLASSES),
    ("queued", frozenset({"0", "1", "na"})),
    ("fired", frozenset({"0", "1", "na"})),
    ("result", _ROLLOVER_RESULTS | {"na"}),
    ("active", frozenset({"0", "1"})),
    ("writer", frozenset({"alive", "dead", "absent"})),
    ("ahead", frozenset({"na", "out", *(str(n) for n in range(_ROLLOVER_MAX_AHEAD + 1))})),
    ("death", _ROLLOVER_WRITER_DEATHS),
    ("writer_frame", _ROLLOVER_FRAMES | {"other", "na"}),
    ("spool_frame", _ROLLOVER_FRAMES | {"other", "na"}),
)


_RETRY_INTERVALS = ((0.1, "lt100ms"), (0.5, "lt500ms"), (2, "lt2s"), (5, "lt5s"), (30, "lt30s"))
_RETRY_BUCKETS = frozenset({"na", "ge30s", *(tag for _, tag in _RETRY_INTERVALS)})
_RETRY_FIELDS = (*_ROLLOVER_FIELDS, ("elapsed", _RETRY_BUCKETS))


def _valid_rollover_state(value: Any, *, retry: bool = False) -> bool:
    """Accept only ``unavailable`` or every declared field, in order, from its closed set."""
    if type(value) is not str:
        return False
    if value == "unavailable":
        return True
    parts = value.split(",")
    fields = _RETRY_FIELDS if retry else _ROLLOVER_FIELDS
    if len(parts) != len(fields):
        return False
    for part, (name, allowed) in zip(parts, fields, strict=True):
        key, separator, token = part.partition("=")
        if key != name or separator != "=" or token not in allowed:
            return False
    return True


_EXCEPTION_CLASSES: dict[type[BaseException], str] = {
    AssertionError: "AssertionError", TimeoutError: "TimeoutError", RuntimeError: "RuntimeError",
    ValueError: "ValueError", OSError: "OSError",
}
_EXCEPTION_CLASS_NAMES = frozenset({*_EXCEPTION_CLASSES.values(), "other"})
_DIAGNOSTIC_BINDING = object()
if TYPE_CHECKING:
    from scripts.candidate_wheel import VerifiedCandidateWheelV1

_ArchivedResult = tuple[
    archives.CandidateSourceArchiveMetadataV1, bytes,
    tuple[core._WindowsBoundProcessV1, ...], core._WindowsFinalizationResultV1, int,
]


_PROGRESS_END = re.compile(r"(?:stalled|capped) at [0-9]{1,3} of [0-9]{1,3}")


# The evidence runtime's note on a close it refused because its writer stopped finishing
# items (#689). The runtime prints the same facts, but the worker's output is discarded.
_WRITER_WAIT_EXPIRED = re.compile(
    r'writer wait expired: \{"category":"(?:stalled|ceiling)","finished":[0-9]{1,9},'
    r'"longest_gap_ms":[0-9]{1,9},"version":1,"wait":"(?:rollover|drain)",'
    r'"window_ms":[0-9]{1,6}\}'
)
_MAX_WRITER_WAITS = 8


class _ProgressTimeout(TimeoutError):
    """A wait on progress ended early; its whole text matches ``_PROGRESS_END``."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _owned_close_diagnostic(
    arm: str, phase: str, error: BaseException, *, close_boundary: str | None = None,
    launcher_remaining: str | None = None, rollover_first: str | None = None,
    rollover_retry: str | None = None,
) -> dict[str, str] | None:
    """Only declared stage and exception categories; never inspect exception content."""
    if type(arm) is not str or type(phase) is not str:
        return None
    stage = arm + "." + phase
    if stage not in _CLOSE_STAGES:
        return None
    value = {"stage": stage, "exceptionClass": _EXCEPTION_CLASSES.get(type(error), "other")}
    if (stage in _CLOSE_DRIVER_STAGES and type(close_boundary) is str
            and close_boundary in _OWNED_CLOSE_BOUNDARIES):
        value["closeBoundary"] = close_boundary
        if (close_boundary == "launcher.failed" and type(launcher_remaining) is str
                and launcher_remaining in _LAUNCHER_REMAINING):
            value["launcherRemaining"] = launcher_remaining
        if (close_boundary == "rollover_settlement.timed_out"
                and type(rollover_first) is str and _valid_rollover_state(rollover_first)):
            value["rolloverFirst"] = rollover_first
            if type(rollover_retry) is str and _valid_rollover_state(rollover_retry, retry=True):
                value["rolloverRetry"] = rollover_retry
    return value


def _valid_owned_close_diagnostic(value: Any) -> bool:
    return (type(value) is dict
            and set(value) in ({"stage", "exceptionClass"},
                               {"stage", "exceptionClass", "closeBoundary"},
                               {"stage", "exceptionClass", "closeBoundary", "launcherRemaining"},
                               {"stage", "exceptionClass", "closeBoundary", "rolloverFirst"},
                               {"stage", "exceptionClass", "closeBoundary", "rolloverFirst",
                                "rolloverRetry"})
            and type(value["stage"]) is str and value["stage"] in _CLOSE_STAGES
            and type(value["exceptionClass"]) is str
            and value["exceptionClass"] in _EXCEPTION_CLASS_NAMES
            and ("closeBoundary" not in value or (
                value["stage"] in _CLOSE_DRIVER_STAGES
                and type(value["closeBoundary"]) is str
                and value["closeBoundary"] in _OWNED_CLOSE_BOUNDARIES
            ))
            and ("launcherRemaining" not in value or (
                value["closeBoundary"] == "launcher.failed"
                and type(value["launcherRemaining"]) is str
                and value["launcherRemaining"] in _LAUNCHER_REMAINING
            ))
            and ("rolloverFirst" not in value or (
                value["closeBoundary"] == "rollover_settlement.timed_out"
                and _valid_rollover_state(value["rolloverFirst"])
            ))
            and ("rolloverRetry" not in value
                 or _valid_rollover_state(value["rolloverRetry"], retry=True)))


def _bind_owned_close_diagnostic(error: BaseException, value: dict[str, str] | None) -> None:
    if not _valid_owned_close_diagnostic(value):
        return
    # Diagnostics cannot replace the original exception or its cleanup precedence.
    try:
        assert value is not None
        object.__setattr__(error, "_owned_close_failure", (
            _DIAGNOSTIC_BINDING, value["stage"], value["exceptionClass"],
            value.get("closeBoundary"), value.get("launcherRemaining"),
            value.get("rolloverFirst"), value.get("rolloverRetry"),
        ))
    except BaseException:
        pass


def _bound_owned_close_diagnostic(error: BaseException) -> dict[str, str] | None:
    try:
        value = object.__getattribute__(error, "_owned_close_failure")
    except BaseException:
        return None
    if type(value) is not tuple or len(value) != 7 or value[0] is not _DIAGNOSTIC_BINDING:
        return None
    diagnostic = {"stage": value[1], "exceptionClass": value[2]}
    for key, item in zip(
        ("closeBoundary", "launcherRemaining", "rolloverFirst", "rolloverRetry"), value[3:],
        strict=True,
    ):
        if item is not None:
            diagnostic[key] = item
    return diagnostic if _valid_owned_close_diagnostic(diagnostic) else None


def _archived_failure_message(stage: str, failure: Any) -> str:
    """Keep abort evidence after child cleanup without opening the frame to arbitrary text."""
    malformed = "archived worker failed with malformed diagnostics"
    if (type(failure) is not dict
            or set(failure) - {"diagnostic", "progress", "writerWaits"}
            != {"failure", "sourceLine"}
            or type(failure["failure"]) is not str
            or failure["failure"] not in {"assertion", "timeout", "runtime", "value", "os", "other"}
            or type(failure["sourceLine"]) is not int or not 0 <= failure["sourceLine"] <= 100_000):
        return malformed
    suffix = ""
    if "diagnostic" in failure:
        diagnostic = failure["diagnostic"]
        if (not _valid_owned_close_diagnostic(diagnostic)
                or diagnostic["stage"] not in _DIAGNOSTIC_STAGES.get(stage, ())):
            return malformed
        suffix = f" [{diagnostic['stage']}: {diagnostic['exceptionClass']}]"
        if "closeBoundary" in diagnostic:
            suffix += f" [close boundary: {diagnostic['closeBoundary']}]"
        if "launcherRemaining" in diagnostic:
            suffix += f" [launcher remaining: {diagnostic['launcherRemaining']}]"
        if "rolloverFirst" in diagnostic:
            suffix += f" [rollover first: {diagnostic['rolloverFirst']}]"
        if "rolloverRetry" in diagnostic:
            suffix += f" [rollover retry: {diagnostic['rolloverRetry']}]"
    if "progress" in failure:
        progress = failure["progress"]
        if type(progress) is not str or _PROGRESS_END.fullmatch(progress) is None:
            return malformed
        suffix += f" [{progress}]"
    if "writerWaits" in failure:
        waits = failure["writerWaits"]
        if (type(waits) is not list or not 1 <= len(waits) <= _MAX_WRITER_WAITS
                or any(type(wait) is not str or _WRITER_WAIT_EXPIRED.fullmatch(wait) is None
                       for wait in waits)):
            return malformed
        suffix += "".join(f" [{wait}]" for wait in waits)
    return (f"archived worker failed during {stage}: {failure['failure']} "
            f"at source line {failure['sourceLine']}" + suffix)


def _require_ack(frame: Any, nonce: str, sequence: int) -> None:
    _require(
        type(frame) is dict
        and set(frame) == {"version", "nonce", "sequence"}
        and type(frame["version"]) is int
        and frame["version"] == 1
        and type(frame["nonce"]) is str
        and frame["nonce"] == nonce
        and type(frame["sequence"]) is int
        and frame["sequence"] == sequence,
        "child acknowledgment identity differs",
    )


# GetExtendedTcpTable(AF_INET, TCP_TABLE_OWNER_PID_LISTENER) returns MIB_TCPTABLE_OWNER_PID:
# a DWORD count, then MIB_TCPROW_OWNER_PID rows of six DWORDs (dwState, dwLocalAddr,
# dwLocalPort, dwRemoteAddr, dwRemotePort, dwOwningPid).
_AF_INET = 2
_TCP_TABLE_OWNER_PID_LISTENER = 3
_TCP_ROW_OWNER_PID = struct.Struct("<6I")


def _require_owned_listener_table(table: bytes, port: int, pid: int) -> None:
    """Require exactly one kernel-published listener on ``port``: 127.0.0.1, owned by ``pid``.

    The kernel decides which endpoints are listeners by publishing them in the listener
    table, so ``dwState`` is not consulted; some Windows builds report it as 0 for a held
    listening socket.
    """
    _require(type(port) is int and 1 <= port <= 65535, "invalid signaling port")
    _require(type(table) is bytes, "TCP owner table is not bytes")
    count = int.from_bytes(table[:4], "little")
    end = 4 + count * _TCP_ROW_OWNER_PID.size
    _require(end <= len(table), "TCP owner table is truncated")
    listeners = []
    for _state, local_address, local_port, remote_address, remote_port, owner in (
        _TCP_ROW_OWNER_PID.iter_unpack(table[4:end])
    ):
        if socket.ntohs(local_port & 0xFFFF) == port:
            address = socket.inet_ntoa(local_address.to_bytes(4, "little"))
            listeners.append((address, remote_address, remote_port, owner))
    _require(
        listeners == [("127.0.0.1", 0, 0, pid)],
        "signaling listener is not the retained loopback LiveKit process",
    )


def _require_owned_listener(port: int, pid: int) -> None:
    """Match the selected signaling socket to an already retained Job member."""
    _require(type(port) is int and 1 <= port <= 65535, "invalid signaling port")
    api = ctypes.WinDLL("iphlpapi", use_last_error=True)
    api.GetExtendedTcpTable.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint32,
    ]
    api.GetExtendedTcpTable.restype = ctypes.c_uint32
    size = ctypes.c_uint32()
    table_class = _TCP_TABLE_OWNER_PID_LISTENER
    _require(
        api.GetExtendedTcpTable(None, ctypes.byref(size), False, _AF_INET, table_class, 0) == 122,
        "TCP owner table size is unavailable",
    )
    _require(4 <= size.value <= 8 * 1024 * 1024, "TCP owner table exceeds its bound")
    capacity = size.value
    buffer = (ctypes.c_byte * capacity)()
    _require(
        api.GetExtendedTcpTable(buffer, ctypes.byref(size), False, _AF_INET, table_class, 0) == 0,
        "TCP owner table changed or failed",
    )
    _require(4 <= size.value <= capacity, "TCP owner table exceeds its bound")
    _require_owned_listener_table(ctypes.string_at(buffer, size.value), port, pid)


def _frame_deadline(deadline: float | Callable[[], float]) -> float:
    if not callable(deadline):
        return deadline
    value = deadline()
    _require(
        type(value) is float and math.isfinite(value), "equivalence frame deadline differs"
    )
    return value


def _read_frame(fd: int, deadline: float | Callable[[], float]) -> Any:
    """One reader, bounded frame and deadline; never block waiting for pipe EOF.

    A callable deadline is opt-in and re-read on every poll, so its owner can extend a
    liveness bound while the peer progresses; the owner also caps it. It must return a
    finite float.
    """
    import msvcrt

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.PeekNamedPipe.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
    ]
    api.PeekNamedPipe.restype = ctypes.c_int
    frame = bytearray()
    while time.monotonic() < _frame_deadline(deadline):
        available = ctypes.c_uint32()
        if not api.PeekNamedPipe(
            msvcrt.get_osfhandle(fd), None, 0, None, ctypes.byref(available), None
        ):
            raise ValueError("equivalence pipe closed before its complete frame")
        if available.value:
            # Read only one byte through the LF boundary so the next frame can
            # never be consumed accidentally. Frames have a fixed small cap.
            value = os.read(fd, 1)
            _require(bool(value), "equivalence pipe EOF")
            frame.extend(value)
            _require(len(frame) <= _MAX_FRAME, "equivalence frame exceeds its bound")
            if value == b"\n":
                return core.load_strict_canonical_json(bytes(frame), source="equivalence frame")
        else:
            time.sleep(0.01)
    raise TimeoutError(
        f"equivalence frame deadline expired with {len(frame)} partial frame bytes"
    )


def _read_worker_exit_events(fd: int) -> list[str] | None:
    """Sample eight content-free milestones without waiting for pipe EOF."""
    import _winapi
    import msvcrt

    names = {
        ord("D"): "done_acknowledged",
        ord("T"): "server_stop_entered",
        ord("S"): "server_stop_returned",
        ord("P"): "protocol_closed",
        ord("A"): "atexit_entered",
        ord("L"): "livekit_dispose_entered",
        ord("R"): "livekit_dispose_returned",
        ord("X"): "atexit_callbacks_returned",
    }
    try:
        peek = cast(tuple[bytes, int, int], _winapi.PeekNamedPipe(msvcrt.get_osfhandle(fd), 1))
        available = peek[1]
        # One byte past the eight names, so an overfull pipe is a duplicate, never a prefix.
        raw = os.read(fd, min(available, 9)) if available else b""
    except BrokenPipeError:
        raw = b""
    except OSError:
        return None
    if any(value not in names for value in raw):
        return None
    order = [list(names).index(value) for value in raw]
    if order != sorted(set(order)):
        return None
    return [names[value] for value in raw]


def _write_frame(fd: int, document: Any) -> None:
    raw = core.canonical_json_bytes(document)
    _require(len(raw) <= _MAX_FRAME, "equivalence frame exceeds its bound")
    while raw:
        count = os.write(fd, raw)
        _require(count > 0, "equivalence pipe write failed")
        raw = raw[count:]


def _verify_tree(root: Path, metadata: archives.CandidateSourceArchiveMetadataV1) -> None:
    expected = {item.path: item for item in metadata.manifest if item.kind == "file"}
    actual = {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}
    _require(set(actual) == set(expected), "materialized candidate file set changed")
    for name, path in actual.items():
        info = path.lstat()
        _require(
            not path.is_symlink() and not (getattr(info, "st_file_attributes", 0) & 0x400),
            "materialized candidate contains a reparse point",
        )
        _require(
            hashlib.sha256(path.read_bytes()).hexdigest() == expected[name].sha256,
            "materialized candidate bytes changed",
        )


def _executable(path: Path, digest: str) -> Path:
    _require(type(path) is type(Path()) and type(digest) is str, "executable pin types are invalid")
    _require(
        path.is_absolute() and path.suffix.lower() == ".exe",
        "executable pin must select an absolute .exe",
    )
    _require(
        len(digest) == 64 and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
        "executable pin differs from actual bytes",
    )
    return path.resolve(strict=True)


def run_archived_equivalence(
    archive: archives.VerifiedCandidateSourceArchiveV1,
    identity: CandidateIdentityV1,
    *, livekit_executable: Path, livekit_sha256: str,
) -> _ArchivedResult:
    return _run_archived_scenario(
        archive, identity, scenario="deterministic_equivalence", wheel=None,
        livekit_executable=livekit_executable, livekit_sha256=livekit_sha256,
    )


def run_archived_revoke_race(
    archive: archives.VerifiedCandidateSourceArchiveV1,
    identity: CandidateIdentityV1,
    wheel: VerifiedCandidateWheelV1,
    *, livekit_executable: Path, livekit_sha256: str,
) -> _ArchivedResult:
    return _run_archived_scenario(
        archive, identity, scenario="revoke_race", wheel=wheel,
        livekit_executable=livekit_executable, livekit_sha256=livekit_sha256,
    )


def _verify_wheel_tree(root: Path, members: dict[str, bytes]) -> None:
    files = {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}
    _require(set(files) == set(members), "materialized wheel member set changed")
    for name, path in files.items():
        _require(not path.is_symlink() and path.resolve().is_relative_to(root)
                 and not (getattr(path.lstat(), "st_file_attributes", 0) & 0x400),
                 "materialized wheel contains a reparse point")
        _require(path.read_bytes() == members[name], "materialized wheel bytes changed")


def _run_archived_scenario(
    archive: archives.VerifiedCandidateSourceArchiveV1,
    identity: CandidateIdentityV1,
    *, scenario: str, wheel: VerifiedCandidateWheelV1 | None,
    livekit_executable: Path, livekit_sha256: str,
) -> _ArchivedResult:
    """Launch only verified archive bytes; retain all observed processes to close."""
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8 or sys.flags.optimize:
        raise ValueError("equivalence requires nonoptimized 64-bit Windows Python")
    _require(
        scenario in {
            "deterministic_equivalence", "revoke_race", "capacity_rollover", "over_budget_turn",
            "owned_close_faults",
        },
        "unknown archived scenario",
    )
    _require(
        (scenario != "deterministic_equivalence") == (wheel is not None),
        "scenario package binding differs",
    )
    package = None
    if wheel is not None:
        from scripts.candidate_wheel import _wheel_for_consumer

        package = _wheel_for_consumer(wheel, archive, identity)
    metadata = archives.verified_candidate_source_archive_metadata(archive)
    payload = archives._archive_bytes_for_consumer(archive, identity)
    # The trusted parent must be the same runner implementation as the candidate.
    module_root = Path(__file__).resolve().parent.parent
    for name in (
        "scripts/equivalence_process.py",
        "scripts/deterministic_equivalence.py",
        "scripts/qualify_evidence_slice_zero.py",
        "scripts/candidate_wheel.py",
        "scripts/revoke_race.py",
        "scripts/packaged_scenario.py",
        "scripts/capacity_rollover.py",
        "scripts/over_budget_turn.py",
        "scripts/owned_close_faults.py",
        "scripts/owned_close_faults_worker.py",
        "scripts/evidence_observation.py",
    ):
        matching = [member for member in metadata.manifest if member.path == name]
        _require(
            len(matching) == 1
            and matching[0].sha256 == hashlib.sha256((module_root / name).read_bytes()).hexdigest(),
            "executing runner differs from candidate archive",
        )
    livekit = _executable(livekit_executable, livekit_sha256)
    python = Path(sys.executable).resolve(strict=True)
    base_python = Path(sys._base_executable).resolve(strict=True)  # type: ignore[attr-defined]
    python_hash = hashlib.sha256(python.read_bytes()).hexdigest()
    base_hash = hashlib.sha256(base_python.read_bytes()).hexdigest()
    console_host = Path(os.environ["SYSTEMROOT"]) / "System32" / "conhost.exe"
    console_hash = hashlib.sha256(console_host.read_bytes()).hexdigest()
    kernel = core._CtypesWindowsKernelV1()
    expected_parent = Path(tempfile.gettempdir()).resolve(strict=True)
    workspace: Path | None = None
    job: core._WindowsScenarioJobV1 | None = None
    finalized = False
    runner_handle = kernel.open_process(
        os.getpid(), core._SYNCHRONIZE | core._PROCESS_QUERY_LIMITED_INFORMATION
    )
    try:
        workspace = Path(tempfile.mkdtemp(prefix="hermes-equivalence-"))
        workspace = workspace.resolve(strict=True)
        _require(
            workspace.parent == expected_parent,
            "scenario workspace is outside its owned temporary parent",
        )
        root = _materialize_archive(workspace, payload, metadata)
        _verify_tree(root, metadata)
        package_root = root / "src"
        if package is not None:
            package_root = workspace / "wheel-package"
            package_root.mkdir()
            for name, raw in package.members.items():
                path = package_root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
            _verify_wheel_tree(package_root, package.members)
        raw_runner = kernel.query_process_identity(runner_handle)
        runner = core._WindowsRunnerIdentityV1(raw_runner.pid, raw_runner.creation_filetime)
        with ExitStack() as pipes:
            request_read, request_write = os.pipe()
            response_read, response_write = os.pipe()
            progress_read, progress_write = os.pipe()
            endpoints = {
                fd: pipes.enter_context(
                    os.fdopen(
                        fd, "rb" if fd in {request_read, response_read, progress_read} else "wb",
                        buffering=0
                    )
                )
                for fd in (
                    request_read, request_write, response_read, response_write,
                    progress_read, progress_write,
                )
            }
            os.set_inheritable(request_read, True)
            os.set_inheritable(response_write, True)
            os.set_inheritable(progress_write, True)
            import msvcrt

            handles = tuple(
                msvcrt.get_osfhandle(fd) for fd in (request_read, response_write, progress_write)
            )
            bootstrap = (
                "import sys,runpy;sys.path[:0]=[sys.argv.pop(1),sys.argv.pop(1)];"
                "runpy.run_module('scripts.equivalence_worker',run_name='__main__')"
            )
            command = (
                str(python),
                "-I",
                "-B",
                "-c",
                bootstrap,
                str(package_root),
                str(root),
                *(str(handle) for handle in handles),
            )
            environment = {
                name: os.environ[name]
                for name in ("SystemRoot", "SystemDrive", "WINDIR")
                if name in os.environ
            } | {"TEMP": str(workspace), "TMP": str(workspace), "PATH": str(base_python.parent)}
            spec = core._WindowsScenarioSpecV1(
                scenario,
                command,
                tuple(sorted(environment.items(), key=lambda item: (item[0].casefold(), item[0]))),
                str(workspace),
                10_000,
                handles,
                core._WindowsJobLimitsV1(8, 2 * 1024**3, 4 * 1024**3),
                no_window=True,
            )
            rules = (
                core._WindowsRoleRuleV1("host_root", python.name, python_hash, frozenset(), True),
                core._WindowsRoleRuleV1(
                    "host_runtime", base_python.name, base_hash, frozenset({"host_root"}), False
                ),
                core._WindowsRoleRuleV1(
                    "livekit_owned_descendant",
                    livekit.name,
                    livekit_sha256,
                    frozenset({"host_root", "host_runtime"}),
                    False,
                ),
                core._WindowsRoleRuleV1(
                    "console_owned_descendant",
                    console_host.name,
                    console_hash,
                    frozenset({"host_root", "host_runtime", "livekit_owned_descendant"}),
                    False,
                ),
            )
            job = core._WindowsScenarioJobV1(kernel, spec, runner, rules)
            nonce = secrets.token_hex(32)
            rows: list[Any] = []
            members: dict[int, core._WindowsBoundProcessV1] = {}
            root_process = job.launch_root()
            endpoints[request_read].close()
            endpoints[response_write].close()
            endpoints[progress_write].close()
            observed_exit_code: int | None = None
            exchange_completed = False
            deadline = time.monotonic() + 600

            def execute() -> int:
                nonlocal observed_exit_code, exchange_completed
                _write_frame(
                    request_write,
                    {
                        "version": 1,
                        "scenario": scenario,
                        "nonce": nonce,
                        "livekit": str(livekit),
                        "livekitSha256": livekit_sha256,
                        "workspace": str(workspace),
                        "sourceCommit": metadata.candidate_head_oid,
                        "sourceTree": metadata.candidate_tree_oid,
                    },
                )
                from scripts.deterministic_equivalence import ARMS_V1

                signaling_port = 0
                arms = ARMS_V1 if scenario == "deterministic_equivalence" else (scenario,)
                for sequence, stage in enumerate(("ready", *arms, "done")):
                    frame = _read_frame(response_read, deadline)
                    if type(frame) is dict and frame.get("stage") == "failed":
                        raise ValueError(_archived_failure_message(stage, frame.get("observation")))
                    _require(
                        type(frame) is dict
                        and set(frame) == {"version", "nonce", "sequence", "stage", "observation"},
                        "equivalence envelope fields are not closed",
                    )
                    _require(
                        type(frame["version"]) is int
                        and frame["version"] == 1
                        and frame["nonce"] == nonce
                        and type(frame["sequence"]) is int
                        and frame["sequence"] == sequence
                        and frame["stage"] == stage,
                        "equivalence frame identity or order mismatch",
                    )
                    snapshot = job.checkpoint(stage.replace("_", "-"))
                    for member in snapshot.members:
                        members[member.identity.pid] = member
                    _require(
                        any(
                            member.role == "livekit_owned_descendant" for member in snapshot.members
                        ),
                        "owned LiveKit process is absent at checkpoint",
                    )
                    livekit_members = [
                        member
                        for member in snapshot.members
                        if member.role == "livekit_owned_descendant"
                    ]
                    _require(len(livekit_members) == 1, "LiveKit process ownership is ambiguous")
                    if stage == "ready":
                        _require(
                            type(frame["observation"]) is dict
                            and set(frame["observation"]) == {"port"},
                            "readiness has no exact signaling port",
                        )
                        signaling_port = frame["observation"]["port"]
                    elif stage != "done":
                        _require(
                            type(frame["observation"]) is dict
                            and frame["observation"].get("arm") == stage,
                            "frame is disconnected from its arm",
                        )
                        rows.append(frame["observation"])
                    else:
                        _require(frame["observation"] == {}, "unexpected lifecycle payload")
                    _require_owned_listener(signaling_port, livekit_members[0].identity.pid)
                    _write_frame(
                        request_write, {"version": 1, "nonce": nonce, "sequence": sequence}
                    )
                exchange_completed = True
                kernel.wait(root_process.process_handle, 10_000)
                code = ctypes.c_uint32()
                api = kernel._api()
                api.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
                api.GetExitCodeProcess.restype = ctypes.c_int
                if not api.GetExitCodeProcess(root_process.process_handle, ctypes.byref(code)):
                    raise ctypes.WinError(ctypes.get_last_error())
                observed_exit_code = int(code.value)
                _require(code.value == 0, f"archived worker exit code is {code.value}")
                return int(code.value)

            try:
                exit_code = core._run_with_windows_scenario_job_finalization_v1(job, execute)
            finally:
                # Diagnostic milestones never supply qualification authority. In
                # particular, a complete exchange cannot accept an abnormal exit.
                print("[archived-worker] " + json.dumps({
                    "version": 1,
                    "scenario": scenario,
                    "exchange_completed": exchange_completed,
                    "exit_code": observed_exit_code,
                    "child_events": _read_worker_exit_events(progress_read),
                }))
            finalization = job.last_finalization
            assert finalization is not None
            finalized = finalization.closed and finalization.zero_active_observed
        _verify_tree(root, metadata)
        if package is not None:
            _verify_wheel_tree(package_root, package.members)
        _executable(livekit, livekit_sha256)
        _executable(python, python_hash)
        _executable(base_python, base_hash)
        _executable(console_host, console_hash)
        return (
            metadata,
            core.canonical_json_bytes(rows),
            tuple(members.values()),
            finalization,
            exit_code,
        )
    except BaseException as primary:
        # Retry cleanup once, never the scenario. Preserve the original failure
        # even if the retry releases everything. A further failure retains its
        # Job owner on the exception for explicit subsequent cleanup.
        failed_cleanup = job.last_finalization if job is not None else None
        if job is not None and failed_cleanup is not None and not failed_cleanup.closed:
            try:
                job.finalize()
            except BaseException as cleanup:
                raise BaseExceptionGroup(
                    "equivalence failed and retained cleanup still needs attention",
                    [primary, cleanup],
                ) from None
        raise
    finally:
        kernel.close_handle(runner_handle)
        # Never remove a running scenario's files. The known, fresh temporary
        # directory is the only recursive cleanup target.
        completed_cleanup = job.last_finalization if job is not None else None
        if workspace is not None and (
            job is None
            or finalized
            or (
                completed_cleanup is not None
                and completed_cleanup.closed
                and completed_cleanup.zero_active_observed
                and not completed_cleanup.failures
            )
        ):
            try:
                _require(
                    workspace.resolve(strict=True).parent == expected_parent
                    and not workspace.is_symlink(),
                    "scenario cleanup target changed",
                )
            except BaseException:
                print("[archived-workspace] " + json.dumps({
                    "refusal": "cleanup_target", "version": 1,
                }), flush=True)
                raise
            shutil.rmtree(workspace)
