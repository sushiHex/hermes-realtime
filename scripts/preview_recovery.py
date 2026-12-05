"""Inspect availability or recover a stopped preview without bypassing cleanup proof."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from scripts import preview_cutover as cutover  # noqa: E402


def _owner_running(output: Path) -> bool:
    path = output / "supervisor.pid.private.txt"
    cutover.require(path.is_file() and not path.is_symlink(), "previous_supervisor_pid_file")
    raw = cutover._read(path, 32).decode("ascii").strip()
    cutover.require(raw.isdecimal() and int(raw) > 0, "previous_supervisor_pid")
    return cutover._started_at(int(raw)) is not None


def _live_health(output: Path) -> str:
    from scripts.preview_readiness import require_host_readiness
    from scripts.rehearse_desktop_mvp import descendants, process_table

    plan, _, _ = cutover._active_plan(output / "active.private.json")
    cutover.require(
        not (output / "result-receipt.private.json").exists()
        and not (output / "stop.request").exists(),
        "recovery_owner_stopping",
    )
    receipt = cutover._read_json_file(output / "ready-receipt.private.json")
    cutover.require(
        receipt.get("category") == "ready" and receipt.get("ready") is True,
        "recovery_ready_receipt",
    )
    cutover.require(_owner_running(output), "recovery_owner_absent")
    owner = int(cutover._read(output / "supervisor.pid.private.txt", 32).decode("ascii"))
    members = descendants(process_table(), {owner})
    pids = cutover._read_json_file(output / "pids.json")
    cutover.require(set(pids) == {"gateway", "host", "livekit"}, "recovery_role_pids")
    cutover.require(
        all(type(pid) is int and pid > 0 and pid in members for pid in pids.values()),
        "recovery_role_owner",
    )
    ready = cutover._read_json_file(output / "host-ready.private.json")
    host = require_host_readiness(ready, root_pid=pids["host"], members=members)
    dev = cutover._dev_readiness(plan)
    if dev:
        ports = [plan.ports[role] for role in ("api", "companion", "livekit")]
        cutover.require(
            all(cutover._endpoint_snapshot(plan, ports).values()),
            "recovery_endpoint_not_accepting",
        )
    else:
        api_rows = cutover._listener_rows(plan.ports["api"])
        companion_rows = cutover._listener_rows(plan.ports["companion"])
        cutover.require(len(api_rows) == 1 and len(companion_rows) == 1, "endpoint_owner")
        cutover._require_owned_endpoint_rows(
            api_rows + companion_rows,
            pids["gateway"],
            members,
            2,
            role_pids=cutover._owned_role_members(pids["gateway"], members),
        )
        for port, root in (
            ("livekit", pids["livekit"]),
            ("host", host),
        ):
            cutover._require_owned_endpoint_rows(
                cutover._listener_rows(plan.ports[port]),
                root,
                members,
                1,
            )
    # http.client does not follow redirects; this probe carries no bearer or cookies.
    cutover._require_host_http_ready(plan.ports["host"])
    cutover.require(
        not (output / "result-receipt.private.json").exists()
        and not (output / "stop.request").exists(),
        "recovery_owner_stopping",
    )
    return "unavailable" if dev else "verified"


def status(output: Path) -> dict[str, Any]:
    cutover._active_plan(output / "active.private.json")
    if not _owner_running(output):
        return {"category": "owner_absent", "ready": False}
    ownership = _live_health(output)
    return {"category": "ready", "ready": True, "listener_ownership": ownership}


def _await_ready(output: Path, timeout: float = 180.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = output / "result-receipt.private.json"
        if result.exists():
            raise cutover.PreviewRefusal("recovery_owner_ended")
        ready = output / "ready-receipt.private.json"
        if ready.exists():
            receipt = cutover._read_json_file(ready)
            cutover.require(
                receipt.get("category") == "ready" and receipt.get("ready") is True,
                "recovery_ready_receipt",
            )
            ownership = _live_health(output)
            return {"category": "ready", "ready": True, "listener_ownership": ownership}
        time.sleep(0.5)
    raise cutover.PreviewRefusal("recovery_ready_timeout")


def restart(previous: Path, output: Path) -> dict[str, Any]:
    """Recover only a verified quiescent run; reuse its bound plan and saved-state root."""
    old, prepared, _ = cutover._active_plan(previous / "active.private.json")
    cutover.require(not _owner_running(previous), "recovery_owner_running")
    output = output.resolve()
    cutover.require(output != previous.resolve() and not output.exists(), "recovery_output_exists")
    cutover.require(output.parent.is_dir(), "recovery_output_parent")
    value = dict(prepared["plan"])
    value["output"] = str(output)
    # Temporary plan contains the same private paths as its source and is never printed.
    with tempfile.TemporaryDirectory(prefix=".preview-recovery-", dir=output.parent) as temporary:
        plan_path = Path(temporary) / "plan.json"
        plan_path.write_text(json.dumps(value), encoding="utf-8")
        new = cutover.load_plan(plan_path)
        cutover.require(new == replace(old, output=output), "recovery_plan_drift")
        cutover.verify_previous_stop(previous, new)
        cutover.prepare(plan_path)
        cutover.finalize(output / "prepared.private.json", previous)
        cutover.launch_preview(output / "active.private.json")
    return _await_ready(output)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("status")
    check.add_argument("--output", type=Path, required=True)
    recover = commands.add_parser("restart")
    recover.add_argument("--previous", type=Path, required=True)
    recover.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = (
            status(args.output) if args.command == "status" else restart(args.previous, args.output)
        )
        cutover.emit(result)
        return 0 if result.get("ready") is True else 1
    except Exception as error:
        cutover.emit(
            cutover._failure_status(error)
            | {"operator_action": "inspect_previous_and_new_receipts"}
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
