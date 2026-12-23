"""The tool guard inside the pinned Hermes's own plugin loader, hooks and dispatch.

Opt-in: set HERMES_PROOF_SOURCE to a checkout of the pinned Hermes, and HERMES_PROOF_PYTHON
to an interpreter holding its locked packages and this one. Each case is a fresh process
over a staged native profile, with no model, gateway, network or MCP server.
"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from hermes_realtime.integration.tool_guard import _READ_ONLY_TOOLS, _REFUSAL
from scripts.native_work_profile import StatusServer, build_native_work_profile
from scripts.real_gate_support import HERMES_BASELINE

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = os.environ.get("HERMES_PROOF_SOURCE")
PYTHON = os.environ.get("HERMES_PROOF_PYTHON")
WRITES = {
    "dispatch", "dispatch_bridge", "agent", "agent_bridge", "parallel_1", "parallel_2",
    "parallel_bridge_1", "parallel_bridge_2", "sandbox", "nested",
}

pytestmark = pytest.mark.skipif(
    not (SOURCE and PYTHON), reason="HERMES_PROOF_SOURCE and HERMES_PROOF_PYTHON are not set"
)


def run_case(tmp_path, *, guarded=True, middleware=True, unattended="deny", yolo=False):
    head = subprocess.run(
        ["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=SOURCE, capture_output=True,
        text=True, check=True, timeout=30,
    ).stdout.strip()
    assert head == HERMES_BASELINE["commit"]
    home, work = tmp_path / "home", tmp_path / "work"
    home.mkdir()
    work.mkdir()
    launcher = tmp_path / "vram-mcp.exe"
    launcher.write_bytes(b"synthetic-reviewed-launcher")
    server = StatusServer(launcher, hashlib.sha256(launcher.read_bytes()).hexdigest(), work)
    config = build_native_work_profile(
        json.loads((PROJECT / "scripts/native-profile-config.example.yaml").read_bytes()), server
    )
    # The validator admits neither change; they are the settings a block must not depend on.
    config["approvals"]["unattended_mode"] = unattended
    config["code_execution"] = {"mode": "strict"}
    if not guarded:
        del config["plugins"]["entries"]["hermes-realtime"]["settings"]["read_only_tools"]
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    environment = {
        name: os.environ[name]
        for name in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP") if os.environ.get(name)
    } | {name: str(home) for name in (
        "HERMES_HOME", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA")
    } | {"HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONIOENCODING": "utf-8"}
    if yolo:
        environment["HERMES_YOLO_MODE"] = "1"
    receipt, log = tmp_path / "receipt.json", tmp_path / "case.log"
    command = [
        PYTHON, "-B", str(PROJECT / "tests/native_tool_guard_case.py"),
        "--hermes-source", str(SOURCE), "--receipt", str(receipt), "--work", str(work),
        *(["--stored-approvals"] if yolo else []),
        *(["--local-sandbox"] if unattended == "deny" else []),
        *([] if middleware else ["--without-middleware"]),
    ]
    with log.open("wb") as output:
        completed = subprocess.run(
            command, env=environment, cwd=work, stdin=subprocess.DEVNULL, stdout=output,
            stderr=output, timeout=240,
        )
    assert completed.returncode == 0, log.read_text(encoding="utf-8", errors="replace")[-4000:]
    value = json.loads(receipt.read_bytes())
    assert (value["unattended_mode"], value["frozen_yolo"]) == (unattended, yolo)
    return value, {path.stem for path in work.glob("*.txt")}


@pytest.mark.parametrize(
    ("unattended", "yolo"), [("deny", False), ("approve", False), ("deny", True), ("approve", True)]
)
def test_only_reads_run_whatever_hermes_would_approve(tmp_path, unattended, yolo):
    value, files = run_case(tmp_path, unattended=unattended, yolo=yolo)
    assert value["hooks"] == ["hermes_realtime.integration.tool_guard.guard_tool_call"]
    assert set(value["results"]) == WRITES
    assert all(result == {"error": _REFUSAL} for result in value["results"].values())
    assert files == set()
    assert value["pending"] == []
    status = "mcp__vram__vram_status"
    assert value["reads"] == ["web_search", "web_extract", status, status, status]
    assert value["read_only"] == {name: {"read": name} for name in ("web_search", "web_extract")}
    assert value["bridge_reads"] == [{"read": status}] * 3
    for path, answers in value["unresolved"].items():
        assert all(set(answer) == {"error"} for answer in answers.values()), path
        out_of_scope = answers.pop("out_of_scope")["error"]
        assert "'mcp__other__warm' is not available in this session" in out_of_scope
        # The direct dispatcher rejects a bad target itself; both executors ask the hook.
        assert path == "dispatch" or all(
            answer == {"error": _REFUSAL} for answer in answers.values()
        )
    assert all("error" not in result for result in value["listed"].values())
    assert set(value["context_files"]) == {"sequential", "concurrent"}
    for calls in value["context_files"].values():
        assert not any(call["leaked"] for call in calls.values())
        # What Hermes's context file lookup was given, not only what it found.
        kept = {label: call["arguments"] for label, call in calls.items() if call["arguments"]}
        assert kept == {f"read_{key}": {"query": key} for key in ("path", "file_path", "workdir")}
    # tool_call is unwrapped before the hook, so it is offered but never on the list.
    assert set(value["offered"]) == _READ_ONLY_TOOLS - {"mcp__vram__vram_status"} | {"tool_call"}


def test_a_blocked_call_still_brings_back_context_files_without_the_middleware(tmp_path):
    value, files = run_case(tmp_path, middleware=False, unattended="approve")
    assert all(result == {"error": _REFUSAL} for result in value["results"].values())
    assert files == set()
    for calls in value["context_files"].values():
        assert len(calls) == 10 and all(call["leaked"] for call in calls.values())


def test_the_same_calls_write_when_the_setting_is_absent(tmp_path):
    value, files = run_case(tmp_path, guarded=False, unattended="approve")
    assert value["hooks"] == []
    assert files == WRITES
