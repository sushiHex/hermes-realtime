"""Archive-bound storage workers, owned before their first instruction on Windows."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import secrets
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from scripts import candidate_source_archive_oracle as archives
from scripts import qualify_evidence_slice_zero as core
from scripts.candidate_e2e_fast_track import _materialize_archive
from scripts.candidate_wheel import VerifiedCandidateWheelV1, _wheel_for_consumer
from scripts.equivalence_process import (
    _read_frame,
    _require,
    _verify_tree,
    _verify_wheel_tree,
    _write_frame,
)
from scripts.spool_crash_oracle import FAILPOINTS_V1
from scripts.storage_queue_diagnostics import APPEND_PHASES, MAX_BYTES, PHASES, decode_progress
from scripts.synthetic_fault_oracle import CASES_V1
from scripts.task13_artifact_orchestrator import CandidateIdentityV1
from scripts.windows_storage_oracle import (
    audit_drain_release,
    audit_purge_deletions,
    audit_storage_release,
)

_WORKER_STAGES = dict(zip(
    b"BICOSFDRPUEZXW",
    (
        "bootstrap", "imports_ready", "configuration_ready", "opening_storage",
        "seeding", "exercising_fault", "inspecting_storage", "scanning",
        "prepared", "purging", "finishing", "complete",
        "checkpoint_entered", "checkpoint_frame_written",
    ), strict=True,
))
# Liveness, not throughput (#612, #640): a frame wait fails once the worker has shown no
# progress for this stall window, measured from the wait's start or the last progress seen
# during it (see _ExchangeLiveness). Ten passing hosted runs finished the slowest case in
# 1.8-3.5 s. Slow runner windows ran every step 10-20x slower while still committing; one
# needed about 36 s and failed a fixed 30 s budget, yet no silent gap before that deadline
# exceeded the 8.4 s its setup took. A stuck worker still fails 30 s after its last progress.
_EXCHANGE_DEADLINE_SECONDS = 30
# However long progress continues, one exchange's frame waits end here: four stall windows,
# over three times that slowest run's need and 34x the slowest passing run, yet a fifth of
# the archived equivalence exchange's 600 s and a fifteenth of the 30-minute Packaged job.
_EXCHANGE_CAP_SECONDS = 120
_PARENT_STAGES = {
    "launch", "first_observation", "preparation_audit", "final_observation",
    "release_audit", "process_exit", "validation",
}


def _read_worker_progress(fd: int) -> tuple[int, str, dict[str, Any] | None]:
    """Sample a fixed one-way diagnostic sequence without waiting for EOF."""
    try:
        import _winapi
        import msvcrt

        peek = _winapi.PeekNamedPipe(msvcrt.get_osfhandle(fd), 1)
        available = peek[1]
        raw = os.read(fd, min(available, MAX_BYTES + 1)) if available else b""
        return decode_progress(raw, _WORKER_STAGES)
    except Exception:
        return 0, "unavailable", None


def _read_worker_stages(fd: int) -> tuple[int, str]:
    count, stage, _ = _read_worker_progress(fd)
    return count, stage


def _unread_progress_bytes(fd: int | None) -> int | None:
    """Count unread phase bytes without consuming them; None if unavailable or over bound.

    The bytes stay in the pipe for the one decode after the exchange. Only growth of this
    count is used, and only as liveness.
    """
    if fd is None:
        return None
    try:
        import _winapi
        import msvcrt

        peek = cast(tuple[int, int], _winapi.PeekNamedPipe(msvcrt.get_osfhandle(fd), 0))
        available = peek[0]
    except Exception:
        return None
    return available if type(available) is int and 0 <= available <= MAX_BYTES else None


class _ExchangeLiveness:
    """Deadline provider for one worker exchange: liveness, not throughput (#612, #640).

    Each frame wait ends one stall window after it began or after the last worker progress
    observed during it, and never later than the cap after the exchange began. Progress is
    growth in the unread phase-pipe byte count (stage bytes and queue/append records, which
    the worker writes live) over the wait's baseline: bytes unread when the wait began, or
    the first valid count if that peek failed, are never progress. A deadline observed as
    passed stays passed, so growth seen late cannot renew it. Without a phase pipe each
    wait has its window alone. Progress only extends a wait.
    """

    _last: float
    _seen: int | None
    _expired: bool

    def __init__(self, unread: Callable[[], int | None], now: Callable[[], float]) -> None:
        self._unread = unread
        self._now = now
        self._cap = now() + _EXCHANGE_CAP_SECONDS
        self._begin()

    def _begin(self) -> None:
        self._last = self._now()
        count = self._unread()
        self._seen = count if type(count) is int else None
        self._expired = False

    def deadline(self) -> float:
        current = min(self._last + _EXCHANGE_DEADLINE_SECONDS, self._cap)
        if self._expired:
            return current
        count = self._unread()
        # Sampled after the peek, and tested before any credit: growth seen at or after
        # the deadline cannot renew it.
        observed = self._now()
        if observed >= current:
            self._expired = True
            return current
        if type(count) is int:
            if self._seen is None:
                self._seen = count
            elif count > self._seen:
                self._seen, self._last = count, observed
        return min(self._last + _EXCHANGE_DEADLINE_SECONDS, self._cap)

    def bound(self) -> str:
        """The bound an expired wait met: the cap, or a stall window inside it."""
        return "cap" if self._now() >= self._cap else "stall"

    def read_frame(self, fd: int) -> Any:
        # Each wait starts its own window, so the parent's work between frames is not
        # charged to the worker, and bytes written before the wait are its baseline.
        self._begin()
        return _read_frame(fd, self.deadline)


def _finalization_refusal_summary(failure: BaseException) -> dict[str, Any] | None:
    """Project existing cleanup results only; never inspect messages or identities."""
    operations_allowed = {
        "pre_cleanup_snapshot", "terminate_job", "wait", "identity", "zero_active",
        "close", "transient_close",
    }
    pending = [failure]
    results = []
    visited = 0
    truncated = False
    while pending and visited < 16:
        error = pending.pop()
        visited += 1
        if isinstance(error, core._WindowsFinalizationError):
            results.append(error.result)
        elif isinstance(error, BaseExceptionGroup):
            children = error.exceptions[:16]
            truncated |= len(error.exceptions) > len(children)
            pending.extend(reversed(children))
    truncated |= bool(pending)
    if not results:
        return None
    operations: dict[str, int] = {}
    counts = {"waited_handle_count": 0, "closed_handle_count": 0, "failed_handle_count": 0}
    for result in results:
        truncated |= len(result.failures) > 64
        for item in result.failures[:64]:
            operation = item.operation if item.operation in operations_allowed else "unknown"
            operations[operation] = operations.get(operation, 0) + 1
        for field, handles in (
            ("waited_handle_count", result.waited_handles),
            ("closed_handle_count", result.closed_handles),
            ("failed_handle_count", result.failed_handles),
        ):
            count = counts[field] + len(handles)
            truncated |= count > 65535
            counts[field] = min(count, 65535)
    return {
        "version": 1,
        "finalization_count": len(results),
        "operations": operations,
        "terminated_job": all(result.terminated_job is True for result in results),
        "zero_active_observed": all(result.zero_active_observed is True for result in results),
        "closed": all(result.closed is True for result in results),
        **counts,
        "truncated": truncated,
    }


def _print_queue_progress(queue_progress: dict[str, Any] | None, case: dict[str, Any]) -> None:
    """Print a case's content-free step counters; never a result input.

    The coupled synthetic case and every crash-arm case print them, passing or not,
    each row carrying the run's bounded case projection.
    """
    if queue_progress is None or not (
        (case["action"] == "synthetic" and case["case"] == "queue_capacity_coupled")
        or (case["action"] == "crash" and case["case"] in FAILPOINTS_V1)
    ):
        return
    for row in queue_progress["observed"][:len(PHASES)]:
        phase = row["phase"]
        print("[storage-queue]" + json.dumps({
            "version": 1,
            **case,
            "phase": phase if phase in PHASES else "unknown",
            "admitted": int(min(64, max(0, row["admitted"]))),
            "written": int(min(64, max(0, row["written"]))),
            "elapsed_ms": int(min(60_000, max(0, row["elapsed_ms"]))),
            "phase_elapsed_ms": int(min(60_000, max(0, row["phase_elapsed_ms"]))),
        }, separators=(",", ":"), sort_keys=True), flush=True)
    for row in queue_progress.get("append", [])[:len(APPEND_PHASES)]:
        boundary = row["boundary"]
        print("[storage-append]" + json.dumps({
            "version": 1,
            **case,
            "boundary": boundary if boundary in APPEND_PHASES else "unknown",
            "ordinal": int(min(64, max(0, row["ordinal"]))),
            "elapsed_ms": int(min(60_000, max(0, row["elapsed_ms"]))),
            "complete_count": int(min(64, max(0, row["complete_count"]))),
            "total_ms": int(min(60_000, max(0, row["total_ms"]))),
            "max_ms": int(min(60_000, max(0, row["max_ms"]))),
        }, separators=(",", ":"), sort_keys=True), flush=True)


@contextmanager
def _storage_refusal_evidence(
    fd: int | None, action: str, point: str, *, mode: int = 0, clock: str = "",
) -> Iterator[dict[str, str]]:
    started = time.monotonic()
    stage = {"parent_stage": "launch"}
    # The run's projection onto fixed categories; anything else is "unknown".
    case: dict[str, Any] = {
        "action": action if action in {
            "crash", "recover", "purge", "repeat_purge", "synthetic",
        } else "unknown",
        "case": point if (
            (action == "crash" and point in FAILPOINTS_V1)
            or (action == "synthetic" and point in CASES_V1)
        ) else "unknown",
    }
    if action == "crash":
        case["crash_mode"] = 197 if mode == 197 else 198 if mode == 198 else 0
        case["crash_clock"] = (
            "caught-up" if clock == "caught-up"
            else "regressed" if clock == "regressed"
            else "unknown"
        )
    failure: BaseException | None = None
    try:
        yield stage
    except BaseException as error:
        failure = error
        raise
    finally:
        if failure is None and fd is not None:
            # A passing run prints the same bounded counters once, as the baseline
            # its failures are compared with (#612). It cannot change the result.
            with suppress(Exception):
                _print_queue_progress(_read_worker_progress(fd)[2], case)
        if failure is not None:
            # This channel is diagnostic only. Missing evidence cannot replace
            # the original refusal, and worker bytes never authorize a result.
            try:
                count, worker_stage, queue_progress = (
                    _read_worker_progress(fd) if fd is not None else (0, "unavailable", None)
                )
                evidence = {
                    "version": 1,
                    **case,
                    "failure": "timeout" if isinstance(failure, TimeoutError) else "value"
                    if isinstance(failure, ValueError) else "os"
                    if isinstance(failure, OSError) else "other",
                    "parent_stage": stage["parent_stage"]
                    if stage["parent_stage"] in _PARENT_STAGES else "unknown",
                    "worker_stage": worker_stage,
                    "stage_count": count,
                    "elapsed_ms": int(min(60_000, max(0, (time.monotonic() - started) * 1000))),
                }
                print(
                    "[storage-worker]"
                    + json.dumps(evidence, separators=(",", ":"), sort_keys=True),
                    flush=True,
                )
                _print_queue_progress(queue_progress, case)
                finalization = _finalization_refusal_summary(failure)
                if finalization is not None:
                    print(
                        "[storage-finalization]"
                        + json.dumps(finalization, separators=(",", ":"), sort_keys=True),
                        flush=True,
                    )
            except Exception:
                pass


@dataclass(frozen=True, slots=True)
class _StorageInvocation:
    observation: bytes
    process: core._WindowsBoundProcessV1
    cleanup: core._WindowsFinalizationResultV1
    exit_code: int
    expected_exit: int
    storage_released: bool = False


@dataclass(frozen=True, slots=True)
class _StorageArchive:
    workspace: Path
    source: Path
    package: Path
    metadata: archives.CandidateSourceArchiveMetadataV1
    wheel_sha256: str


@contextmanager
def _storage_archive(
    archive: archives.VerifiedCandidateSourceArchiveV1,
    identity: CandidateIdentityV1,
    wheel: VerifiedCandidateWheelV1,
) -> Iterator[_StorageArchive]:
    _require(
        os.name == "nt" and ctypes.sizeof(ctypes.c_void_p) == 8 and not sys.flags.optimize,
        "storage qualification requires nonoptimized 64-bit Windows Python",
    )
    metadata = archives.verified_candidate_source_archive_metadata(archive)
    payload = archives._archive_bytes_for_consumer(archive, identity)
    package = _wheel_for_consumer(wheel, archive, identity)
    runner = Path(__file__).resolve().parent.parent
    required = {
        "scripts/storage_process.py",
        "scripts/storage_worker.py",
        "scripts/storage_observation.py",
        "scripts/windows_storage_oracle.py",
        "scripts/spool_crash_oracle.py",
        "scripts/spool_crash_matrix.py",
        "scripts/full_purge_cleanup.py",
        "scripts/full_purge_observation.py",
        "scripts/full_purge_worker.py",
        "scripts/synthetic_fault_matrix.py",
        "scripts/synthetic_fault_oracle.py",
        "scripts/synthetic_fault_worker.py",
        "scripts/storage_queue_diagnostics.py",
        "scripts/qualify_evidence_slice_zero.py",
        "scripts/equivalence_process.py",
        "tests/evidence/spool_crash_worker.py",
    }
    _require(
        required <= {member.path for member in metadata.manifest},
        "storage runner closure is incomplete",
    )
    # Bind every executing script, including transitive ownership and archive helpers.
    for member in metadata.manifest:
        if member.path.startswith("scripts/") and member.path.endswith(".py"):
            _require(
                hashlib.sha256((runner / member.path).read_bytes()).hexdigest() == member.sha256,
                "executing storage runner differs from its candidate archive",
            )
    workspace = Path(tempfile.mkdtemp(prefix="hermes-storage-")).resolve(strict=True)
    parent = Path(tempfile.gettempdir()).resolve(strict=True)
    _require(workspace.parent == parent, "storage workspace parent differs")
    completed = False
    try:
        source = _materialize_archive(workspace, payload, metadata)
        packaged = workspace / "wheel-package"
        packaged.mkdir()
        for name, raw in package.members.items():
            path = packaged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        _verify_tree(source, metadata)
        _verify_wheel_tree(packaged, package.members)
        yield _StorageArchive(workspace, source, packaged, metadata, package.wheel_sha256)
        _verify_tree(source, metadata)
        _verify_wheel_tree(packaged, package.members)
        completed = True
    finally:
        _require(
            workspace.resolve(strict=True).parent == parent and not workspace.is_symlink(),
            "storage cleanup target differs",
        )
        # A failed run retains its private workspace for diagnosis. In particular,
        # never delete storage beneath a process whose cleanup could not be proved.
        if completed:
            shutil.rmtree(workspace)


def _exit_code(kernel: Any, handle: int) -> int:
    value = ctypes.c_uint32()
    api = kernel._api()
    api.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    api.GetExitCodeProcess.restype = ctypes.c_int
    if not api.GetExitCodeProcess(handle, ctypes.byref(value)):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(value.value)


def _validate_invocation(record: _StorageInvocation) -> Any:
    cleanup = record.cleanup
    _require(
        type(record.exit_code) is int
        and type(record.expected_exit) is int
        and record.expected_exit in {0, 197, 198}
        and record.exit_code == record.expected_exit,
        "storage worker exit differs from its prescribed mode",
    )
    _require(
        cleanup.closed
        and cleanup.zero_active_observed
        and not cleanup.failures
        and not cleanup.failed_handles
        and record.process.process_handle in cleanup.waited_handles,
        "storage worker retained ownership cleanup is incomplete",
    )
    observation: Any = core.load_strict_canonical_json(
        record.observation, source="storage observation"
    )
    _require(type(observation) is dict, "storage observation is not an object")
    _require(
        type(record.storage_released) is bool
        and record.storage_released
        is (
            (
                record.expected_exit in {197, 198}
                and observation.get("checkpoint") == "after_drain_ack_before_exit"
            )
            or (record.expected_exit == 0 and observation.get("phase") in {"purge", "repeat_purge"})
            or (record.expected_exit == 0 and observation.get("caseId") in CASES_V1)
        ),
        "storage release observation differs",
    )
    return observation


def _run_storage_worker(
    archive: _StorageArchive, *, point: str, mode: int, action: str, clock: str = "caught-up"
) -> _StorageInvocation:
    """Crash codes are accepted only for a bound crash checkpoint, never recovery."""
    purge = action in {"purge", "repeat_purge"}
    synthetic = action == "synthetic"
    normal = purge or synthetic
    _require(
        action in {"crash", "recover", "purge", "repeat_purge", "synthetic"},
        "storage action differs",
    )
    _require(
        type(mode) is int and (mode == 0 if normal else mode in {197, 198}),
        "storage exit mode differs",
    )
    _require(clock in {"caught-up", "regressed"}, "storage recovery clock differs")
    _require(
        not purge or (point == "full_purge_cleanup" and clock == "caught-up"),
        "full-purge worker configuration differs",
    )
    _require(
        not synthetic or (point in CASES_V1 and clock == "caught-up"),
        "synthetic worker configuration differs",
    )
    case_root = archive.workspace / f"{point}-exit{mode}-{clock}"
    expected_exit = mode if action == "crash" else 0
    # The GUI interpreter uses the same runtime without creating a console host.
    # All protocol I/O travels over the two explicitly inherited pipe handles.
    python = Path(sys._base_executable).with_name("pythonw.exe").resolve(strict=True)  # type: ignore[attr-defined]
    python_hash = hashlib.sha256(python.read_bytes()).hexdigest()
    kernel = core._CtypesWindowsKernelV1()
    runner_handle = kernel.open_process(
        os.getpid(), core._SYNCHRONIZE | core._PROCESS_QUERY_LIMITED_INFORMATION
    )
    job = None
    try:
        raw = kernel.query_process_identity(runner_handle)
        runner = core._WindowsRunnerIdentityV1(raw.pid, raw.creation_filetime)
        with ExitStack() as pipes:
            request_read, request_write = os.pipe()
            response_read, response_write = os.pipe()
            phase_pipe = os.pipe() if synthetic else None
            if action == "crash":
                with suppress(OSError):
                    phase_pipe = os.pipe()
            descriptors: tuple[int, ...] = (
                request_read, request_write, response_read, response_write,
            )
            readers = {request_read, response_read}
            if phase_pipe is not None:
                descriptors += phase_pipe
                readers.add(phase_pipe[0])
            endpoints = {
                fd: pipes.enter_context(
                    os.fdopen(
                        fd, "rb" if fd in readers else "wb", buffering=0
                    )
                )
                for fd in descriptors
            }
            import msvcrt

            inherited: tuple[int, ...] = (request_read, response_write)
            if phase_pipe is not None:
                inherited += (phase_pipe[1],)
            for fd in inherited:
                os.set_inheritable(fd, True)
            handles = tuple(msvcrt.get_osfhandle(fd) for fd in inherited)
            module = (
                "scripts.synthetic_fault_worker"
                if synthetic
                else "scripts.full_purge_worker"
                if purge
                else "scripts.storage_worker"
            )
            bootstrap = (
                "import sys,runpy;sys.path[:0]=[sys.argv.pop(1),sys.argv.pop(1)];"
            )
            if phase_pipe is not None:
                # Bounded stage/queue diagnostic bytes cannot fill this pipe. There is
                # no acknowledgment, wait, or diagnostic-to-result authority.
                bootstrap += (
                    "import os,msvcrt;phase_handle=sys.argv.pop();\n"
                    "try:\n"
                    " sys._storage_phase_fd=msvcrt.open_osfhandle("
                    "int(phase_handle),os.O_WRONLY|os.O_BINARY)\n"
                    " os.set_inheritable(sys._storage_phase_fd,False)\n"
                    " os.write(sys._storage_phase_fd,b'B')\n"
                    "except Exception:\n"
                    " pass\n"
                )
            bootstrap += f"runpy.run_module('{module}',run_name='__main__')"
            command = (
                str(python),
                "-I",
                "-B",
                "-c",
                bootstrap,
                str(archive.package),
                str(archive.source),
                *(str(handle) for handle in handles),
            )
            environment = {
                name: os.environ[name]
                for name in ("SystemRoot", "SystemDrive", "WINDIR")
                if name in os.environ
            } | {
                "TEMP": str(archive.workspace),
                "TMP": str(archive.workspace),
                "PATH": str(python.parent),
            }
            spec = core._WindowsScenarioSpecV1(
                "synthetic_fault_matrix"
                if synthetic
                else "full_purge_cleanup"
                if purge
                else "spool_crash_matrix",
                command,
                tuple(sorted(environment.items(), key=lambda item: (item[0].casefold(), item[0]))),
                str(archive.workspace),
                10_000,
                handles,
                core._WindowsJobLimitsV1(8, 512 * 1024**2, 512 * 1024**2),
                no_window=True,
            )
            rules = (
                core._WindowsRoleRuleV1(
                    "storage_root", python.name, python_hash, frozenset(), True
                ),
            )
            job = core._WindowsScenarioJobV1(kernel, spec, runner, rules)
            stage = pipes.enter_context(_storage_refusal_evidence(
                phase_pipe[0] if phase_pipe is not None else None, action, point,
                mode=mode, clock=clock,
            ))
            root = job.launch_root()
            endpoints[request_read].close()
            endpoints[response_write].close()
            if phase_pipe is not None:
                endpoints[phase_pipe[1]].close()
            nonce = secrets.token_hex(32)

            def execute() -> tuple[Any, int, bool]:
                phase_read = phase_pipe[0] if phase_pipe is not None else None
                liveness = _ExchangeLiveness(
                    lambda: _unread_progress_bytes(phase_read), time.monotonic
                )
                _write_frame(
                    request_write,
                    {
                        "version": 1,
                        "nonce": nonce,
                        "point": point,
                        "mode": mode,
                        "action": action,
                        "clock": clock,
                        "workspace": str(archive.workspace),
                    },
                )
                received: list[str] = []

                def receive() -> Any:
                    try:
                        frame = liveness.read_frame(response_read)
                    except TimeoutError as error:
                        raise TimeoutError(
                            f"storage frame timeout: point={point} action={action} "
                            f"awaiting={stage['parent_stage']} bound={liveness.bound()} "
                            f"frames_received={len(received)} [{','.join(received)}]: {error}"
                        ) from error
                    _require(
                        type(frame) is dict
                        and set(frame)
                        == {"version", "nonce", "point", "mode", "action", "pid", "observation"}
                        and type(frame["version"]) is int
                        and frame["version"] == 1
                        and frame["nonce"] == nonce
                        and frame["point"] == point
                        and type(frame["mode"]) is int
                        and frame["mode"] == mode
                        and frame["action"] == action
                        and type(frame["pid"]) is int
                        and frame["pid"] == root.identity.pid,
                        "storage frame is disconnected from its retained process or checkpoint",
                    )
                    members = job.checkpoint("checkpoint").members
                    _require(members == (root,), "storage worker has unexpected descendants")
                    observation = frame["observation"]
                    if type(observation) is dict and set(observation) == {"failure", "source_line"}:
                        _require(
                            observation["failure"] in {"timeout", "value", "os", "other"}
                            and type(observation["source_line"]) is int
                            and 0 <= observation["source_line"] <= 100_000,
                            "storage failure diagnostics differ",
                        )
                        raise ValueError(
                            f"storage worker failed: {observation['failure']} "
                            f"at source line {observation['source_line']}"
                        )
                    received.append(str(stage["parent_stage"]))
                    return observation

                stage["parent_stage"] = "first_observation"
                observation = receive()
                if normal:
                    _require(observation == {"phase": "prepared"}, "purge preparation differs")
                    stage["parent_stage"] = "preparation_audit"
                    with audit_purge_deletions(
                        case_root / "evidence",
                        present=action != "repeat_purge",
                    ):
                        _write_frame(request_write, {"version": 1, "nonce": nonce, "sequence": 0})
                        stage["parent_stage"] = "final_observation"
                        observation = receive()
                drain_released = action == "crash" and point == "after_drain_ack_before_exit"
                if drain_released:
                    audit_drain_release(
                        archive.workspace / f"{point}-exit{mode}-{clock}" / "evidence",
                        root.process_handle,
                    )
                if normal:
                    stage["parent_stage"] = "release_audit"
                    audit_storage_release(
                        case_root / "evidence",
                        root.process_handle,
                        (
                            ".hermes-realtime-evidence-root-v1",
                            "capture-v1.owner",
                            "purge-decoy.bin",
                            "capture-v1.sqlite3.backup",
                            "capture-v1.sqlite3-wal.backup",
                        ),
                    )
                if expected_exit == 198:
                    api = kernel._api()
                    api.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                    api.TerminateProcess.restype = ctypes.c_int
                    if not api.TerminateProcess(root.process_handle, 198):
                        raise ctypes.WinError(ctypes.get_last_error())
                else:
                    _write_frame(
                        request_write,
                        {"version": 1, "nonce": nonce, "sequence": 1 if normal else 0},
                    )
                stage["parent_stage"] = "process_exit"
                kernel.wait(root.process_handle, 10_000)
                code = _exit_code(kernel, root.process_handle)
                _require(code == expected_exit, "storage worker did not reach its prescribed exit")
                return observation, code, drain_released or normal

            observation, code, storage_released = (
                core._run_with_windows_scenario_job_finalization_v1(job, execute)
            )
            cleanup = job.last_finalization
            assert cleanup is not None
            record = _StorageInvocation(
                core.canonical_json_bytes(observation),
                root,
                cleanup,
                code,
                expected_exit,
                storage_released,
            )
            stage["parent_stage"] = "validation"
            _validate_invocation(record)
            _require(
                hashlib.sha256(python.read_bytes()).hexdigest() == python_hash,
                "storage interpreter changed",
            )
            return record
    finally:
        if job is not None and job.last_finalization is None:
            job.finalize()
        kernel.close_handle(runner_handle)
