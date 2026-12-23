"""Private archived-source child; no public CLI and no persistent raw trace."""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import hmac
import os
import socket
import subprocess
import sys
import time
from collections.abc import Mapping
from contextlib import ExitStack, suppress
from pathlib import Path
from types import FunctionType
from typing import Any, cast

from scripts.deterministic_equivalence import ARMS_V1
from scripts.equivalence_process import (
    _DIAGNOSTIC_STAGES,
    _MAX_WRITER_WAITS,
    _WRITER_WAIT_EXPIRED,
    _bound_owned_close_diagnostic,
    _ProgressTimeout,
    _read_frame,
    _require,
    _require_ack,
    _write_frame,
)
from scripts.qualify_evidence_slice_zero import canonical_json_bytes


def _server_environment(source: Mapping[str, str]) -> dict[str, str]:
    allowed = {"SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "PATH"}
    environment = {name: value for name, value in source.items() if name.upper() in allowed}
    environment["LIVEKIT_KEYS"] = "dev" + "key: local" + "-" + "x" * 32 + "\n"
    return environment


def _redirect_diagnostics() -> None:
    with open(os.devnull, "wb", buffering=0) as null:
        os.dup2(null.fileno(), 1)
        os.dup2(null.fileno(), 2)
    # WindowsConsoleIO keeps its original console handle across dup2. Replace
    # Python's streams as well, so interpreter shutdown flushes a valid sink.
    # The child process owns this stream until interpreter finalization.
    sys.stdout = sys.stderr = os.fdopen(os.dup(1), "w", encoding="utf-8")


def _expired_writer_waits(error: BaseException) -> list[str]:
    """The evidence runtime's notes on its expired writer waits, oldest first.

    A refused close is retried, so the first refusal is often only the context of the
    last, and a close with several failures raises them as a group.
    """
    seen: list[BaseException] = []
    waits: list[str] = []

    def visit(item: BaseException | None) -> None:
        if item is None or len(seen) >= 32 or any(item is known for known in seen):
            return
        seen.append(item)
        visit(item.__context__)
        for member in item.exceptions if isinstance(item, BaseExceptionGroup) else ():
            visit(member)
        notes = getattr(item, "__notes__", None)
        waits.extend(note for note in (notes if type(notes) is list else ())
                     if type(note) is str and _WRITER_WAIT_EXPIRED.fullmatch(note))

    visit(error)
    return waits[-_MAX_WRITER_WAITS:]


def _failure_observation(scenario: str, error: BaseException, source_line: int) -> dict[str, Any]:
    failure_kinds: dict[type[BaseException], str] = {
        AssertionError: "assertion", TimeoutError: "timeout", RuntimeError: "runtime",
        ValueError: "value", OSError: "os", _ProgressTimeout: "timeout",
    }
    observation: dict[str, Any] = {
        "failure": failure_kinds.get(type(error), "other"), "sourceLine": source_line,
    }
    diagnostic = _bound_owned_close_diagnostic(error)
    if diagnostic is not None and diagnostic["stage"] in _DIAGNOSTIC_STAGES.get(scenario, ()):
        observation["diagnostic"] = diagnostic
    # A stuck writer fails the close as well, and that error replaces the wait's own.
    cause: BaseException | None = error
    for _ in range(8):
        if type(cause) is _ProgressTimeout:
            observation["progress"] = str(cause)
            break
        cause = None if cause is None else cause.__context__
    writer_waits = _expired_writer_waits(error)
    if writer_waits:
        observation["writerWaits"] = writer_waits
    return observation


def _observation(
    name: str,
    records: tuple[object, ...],
    metadata: tuple[object, ...],
    key: bytes,
    complete: bool,
    *,
    consent_path: str,
) -> dict[str, Any]:
    from hermes_realtime.production_observation import (
        CloseStageObservationV1,
        TerminalSettledObservationV1,
    )
    from tests.support import qualification as trace

    context_type = trace._CommittedConversationContextSnapshotQualificationObservationV1
    content_fields = {
        context_type: "committed_conversation_context_snapshot",
        trace._GeneratedTextQualificationObservationV1: "generated_text",
        trace._TransportConfirmedChunkQualificationObservationV1: "confirmed_text",
    }
    result: list[dict[str, Any]] = []
    for record in records:
        kind = cast(Any, record).kind.value
        if type(record) in content_fields:
            raw = getattr(record, content_fields[type(record)])
            _require(type(raw) is bytes and bool(raw), "production content observation is absent")
            value: Any = hmac.new(
                key, kind.encode("ascii") + b"\0" + raw, hashlib.sha256
            ).hexdigest()
        elif type(record) is trace._CancellationQualificationObservationV1:
            value = cast(Any, record).reason.value
        elif type(record) is trace._ForegroundCleanupQualificationObservationV1:
            value = cast(Any, record).succeeded
        elif type(record) is trace._HostReturnQualificationObservationV1:
            value = cast(Any, record).outcome.value
        else:
            raise ValueError("production trace contains an unknown observation type")
        result.append({"kind": kind, "value": value})
    return {
        "arm": name,
        "complete": complete,
        "records": result,
        "terminals": [
            {
                "disposition": cast(Any, item).terminal_disposition.value,
                "reason": cast(Any, item).terminal_reason.value,
                "contextCommitted": cast(Any, item).context_committed,
            }
            for item in metadata
            if type(item) is TerminalSettledObservationV1
        ],
        "close": [
            {"stage": cast(Any, item).stage.value, "result": cast(Any, item).result.value}
            for item in metadata
            if type(item) is CloseStageObservationV1
        ],
        # Only what the consent driver observed; never derived from the close.
        "consent_path": consent_path,
    }


def _verify_imports(root: Path, package_root: Path | None = None) -> None:
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] not in {"hermes_realtime", "scripts", "tests"}:
            continue
        filename = getattr(module, "__file__", None)
        owner = package_root if name.split(".")[0] == "hermes_realtime" and package_root else root
        _require(
            type(filename) is str and Path(filename).resolve().is_relative_to(owner),
            "qualification imported source outside the archived candidate",
        )


async def _run_arms(workspace: Path, livekit_url: str, emit: Any) -> None:
    # These helpers create the exact production launcher and drive its public
    # HTTP/LiveKit ingress. No pytest result is used as a machine assertion.
    from tests.integration.test_qualification_full_host_ingress import (
        _run_active_response_host_shutdown_arm,
        _run_non_mutation_arm,
    )

    key = os.urandom(32)
    source_root = Path(__file__).resolve().parent.parent
    for name in ARMS_V1:
        observed: list[dict[str, Any]] = []

        def observe(
            raw: tuple[object, ...],
            metadata: tuple[object, ...],
            complete: bool,
            consent_path: str,
            *,
            arm_name: str = name,
            output: list[dict[str, Any]] = observed,
        ) -> None:
            output.append(
                _observation(arm_name, raw, metadata, key, complete, consent_path=consent_path)
            )

        if name.startswith("shutdown_"):
            await _run_active_response_host_shutdown_arm(
                tmp_path=workspace,
                capture=name != "shutdown_disabled",
                consent=name == "shutdown_consented",
                livekit_url=livekit_url,
                observe=observe,
            )
        else:
            await _run_non_mutation_arm(
                tmp_path=workspace,
                capture=name not in {"disabled", "perturbed"},
                consent=name in {"consented", "blocked", "faulted"},
                writer_fault=name == "faulted",
                writer_block=name == "blocked",
                livekit_url=livekit_url,
                typed_stimulus="deliberately different typed stimulus"
                if name == "perturbed"
                else "paired typed stimulus",
                observe=observe,
            )
        _verify_imports(source_root)
        _require(len(observed) == 1, "host observation is disconnected or duplicated")
        emit(name, observed[0])


def _mark_exit(fd: int, milestone: bytes) -> None:
    # Eight single-byte writes cannot fill the dedicated pipe. A disconnected
    # diagnostic reader must never replace the worker's cleanup or outcome.
    with suppress(OSError):
        os.write(fd, milestone)


def _observe_livekit_exit(fd: int) -> None:
    """Bracket the already-initialized SDK client's dispose method, without loading it.

    The SDK's existing exit callback resolves this method dynamically. Its registration,
    original invocation and result are unchanged; an absent observation remains unknown.
    """
    with suppress(Exception):
        module = sys.modules.get("livekit.rtc._ffi_client")
        client_type = getattr(module, "FfiClient", None)
        client = getattr(client_type, "_instance", None)
        original = getattr(client_type, "_dispose", None)
        if (client is None or type(client) is not client_type
                or not isinstance(original, FunctionType)
                or vars(client_type).get("_dispose") is not original):
            return
        observed = False

        def dispose(instance: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal observed
            if instance is not client or observed:
                return original(instance, *args, **kwargs)
            observed = True
            with suppress(BaseException):
                _mark_exit(fd, b"L")
            result = original(instance, *args, **kwargs)
            with suppress(BaseException):
                _mark_exit(fd, b"R")
            return result

        client_type._dispose = dispose


def _stop_server_and_close_protocol(
    server: subprocess.Popen[bytes], request_fd: int, response_fd: int, progress_fd: int,
) -> None:
    _mark_exit(progress_fd, b"T")
    try:
        server.terminate()
        server.wait(timeout=5)
        _mark_exit(progress_fd, b"S")
    finally:
        try:
            os.close(request_fd)
        finally:
            os.close(response_fd)
        _mark_exit(progress_fd, b"P")


def main() -> None:
    if os.name != "nt" or len(sys.argv) != 4 or sys.flags.optimize or not sys.flags.isolated:
        raise ValueError("equivalence child requires its exact isolated owned launch")
    import msvcrt

    request_handle, response_handle, progress_handle = (int(value) for value in sys.argv[1:])
    for handle in (request_handle, response_handle, progress_handle):
        os.set_handle_inheritable(handle, False)
    request_fd = msvcrt.open_osfhandle(request_handle, os.O_RDONLY | os.O_BINARY)
    response_fd = msvcrt.open_osfhandle(response_handle, os.O_WRONLY | os.O_BINARY)
    progress_fd = msvcrt.open_osfhandle(progress_handle, os.O_WRONLY | os.O_BINARY)
    # Registered before any scenario runs, so it runs after every exit callback
    # registered later, including LiveKit's native FFI dispose callback. Reaching it
    # does not prove interpreter finalization finished.
    atexit.register(_mark_exit, progress_fd, b"X")
    # Provider/library diagnostics must not persist conversation or path data.
    _redirect_diagnostics()
    config = _read_frame(request_fd, time.monotonic() + 10)
    _require(
        type(config) is dict
        and set(config)
        == {
            "version",
            "scenario",
            "nonce",
            "livekit",
            "livekitSha256",
            "workspace",
            "sourceCommit",
            "sourceTree",
        },
        "child configuration is not closed",
    )
    _require(type(config["version"]) is int and config["version"] == 1, "unsupported child version")
    _require(
        config["scenario"] in {
            "deterministic_equivalence", "revoke_race", "capacity_rollover", "over_budget_turn",
            "owned_close_faults",
        },
        "unknown archived scenario",
    )
    livekit = Path(config["livekit"])
    _require(
        hashlib.sha256(livekit.read_bytes()).hexdigest() == config["livekitSha256"],
        "LiveKit pin changed before launch",
    )
    workspace = Path(config["workspace"])
    sequence = 0

    def emit(stage: str, observation: dict[str, Any]) -> None:
        nonlocal sequence
        _write_frame(
            response_fd,
            {
                "version": 1,
                "nonce": config["nonce"],
                "sequence": sequence,
                "stage": stage,
                "observation": observation,
            },
        )
        ack = _read_frame(request_fd, time.monotonic() + 10)
        _require_ack(ack, config["nonce"], sequence)
        sequence += 1

    with ExitStack() as probes:
        ports = []
        for kind in (socket.SOCK_STREAM, socket.SOCK_STREAM, socket.SOCK_DGRAM):
            probe = probes.enter_context(socket.socket(socket.AF_INET, kind))
            probe.bind(("127.0.0.1", 0))
            ports.append(int(probe.getsockname()[1]))
    port, rtc_tcp, rtc_udp = ports
    server_config = canonical_json_bytes(
        {
            "port": port,
            "bind_addresses": ["127.0.0.1"],
            "development": True,
            "rtc": {
                "tcp_port": rtc_tcp,
                "udp_port": rtc_udp,
                "use_external_ip": False,
                "stun_servers": [],
            },
        }
    ).decode("utf-8")
    server = subprocess.Popen(
        (str(livekit), "--config-body", server_config),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=_server_environment(os.environ),
        cwd=workspace,
        close_fds=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        deadline = time.monotonic() + 20
        while True:
            _require(server.poll() is None, "owned LiveKit exited before readiness")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    break
            except OSError:
                _require(time.monotonic() < deadline, "owned LiveKit readiness timed out")
                time.sleep(0.05)
        emit("ready", {"port": port})
        if config["scenario"] == "deterministic_equivalence":
            asyncio.run(_run_arms(workspace, f"ws://127.0.0.1:{port}", emit))
        else:
            if config["scenario"] == "revoke_race":
                from scripts.revoke_race_worker import observe_revoke_race

                observe = observe_revoke_race
            elif config["scenario"] == "capacity_rollover":
                from scripts.capacity_rollover_worker import observe_capacity_rollover

                observe = observe_capacity_rollover
            elif config["scenario"] == "over_budget_turn":
                from scripts.over_budget_turn_worker import observe_over_budget_turn

                observe = observe_over_budget_turn
            else:
                from scripts.owned_close_faults_worker import observe_owned_close_faults

                observe = observe_owned_close_faults
            observation = asyncio.run(observe(workspace, f"ws://127.0.0.1:{port}"))
            _verify_imports(Path(__file__).resolve().parent.parent, workspace / "wheel-package")
            emit(config["scenario"], observation)
        emit("done", {})
        _mark_exit(progress_fd, b"D")
    except BaseException as error:
        source_line = 0
        traceback = error.__traceback__
        candidate = Path(__file__).resolve().parent.parent
        while traceback is not None:
            if traceback.tb_frame.f_code.co_name != "_require" and Path(
                traceback.tb_frame.f_code.co_filename
            ).resolve().is_relative_to(candidate):
                source_line = traceback.tb_lineno
            traceback = traceback.tb_next
        _write_frame(
            response_fd,
            {
                "version": 1,
                "nonce": config["nonce"],
                "sequence": sequence,
                "stage": "failed",
                "observation": _failure_observation(config["scenario"], error, source_line),
            },
        )
        raise
    finally:
        _observe_livekit_exit(progress_fd)
        # Register after scenario imports so this probe precedes their atexit
        # callbacks. Reaching it does not prove interpreter finalization finished.
        atexit.register(_mark_exit, progress_fd, b"A")
        _stop_server_and_close_protocol(server, request_fd, response_fd, progress_fd)
        # The process owns progress_fd through its exit callback; the parent
        # samples it without waiting for EOF, including after abnormal termination.


if __name__ == "__main__":
    main()
