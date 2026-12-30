"""The tool guard inside the pinned Hermes's own plugin loader, hooks and dispatch.

Opt-in: set HERMES_PROOF_SOURCE to a checkout of the pinned Hermes, and HERMES_PROOF_PYTHON
to an interpreter holding its locked packages and this one. Each case is a fresh process
over a staged native profile, with no model, gateway, network or MCP server.
"""

import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from hermes_realtime.integration.tool_guard import (
    _READ_ONLY_TOOLS,
    _REFUSAL,
    _REVIEW_TOOLS,
    _UNRESOLVED,
)
from scripts.native_work_profile import StatusServer, build_native_work_profile
from scripts.real_gate_support import HERMES_BASELINE

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = os.environ.get("HERMES_PROOF_SOURCE")
PYTHON = os.environ.get("HERMES_PROOF_PYTHON")
WRITES = {
    "dispatch", "dispatch_bridge", "agent", "agent_bridge", "parallel_1", "parallel_2",
    "parallel_bridge_1", "parallel_bridge_2", "sandbox", "nested", "unwritable",
}
LINE = '[hermes-tool-guard] {"category":"blocked","kind":"%s","version":1}'

pytestmark = pytest.mark.skipif(
    not (SOURCE and PYTHON), reason="HERMES_PROOF_SOURCE and HERMES_PROOF_PYTHON are not set"
)


def run_process(tmp_path, script, *options, guarded=True, working_folder=True,
                inline_check=True, unattended="deny", yolo=False, settings=None, **extra):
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
    base = json.loads((PROJECT / "scripts/native-profile-config.example.yaml").read_bytes())
    base["plugins"]["entries"]["hermes-realtime"]["settings"] |= settings or {}
    config = build_native_work_profile(base, server, home / "empty-working-folder")
    # The validator admits neither change; they are the settings a block must not depend on.
    config["approvals"]["unattended_mode"] = unattended
    config |= {"code_execution": {"mode": "strict"}} | extra
    if not guarded:
        del config["plugins"]["entries"]["hermes-realtime"]["settings"]["read_only_tools"]
    if not working_folder:
        del config["terminal"]
    if not inline_check:
        del config["plugins"]["hook_callback_timeout"]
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
        PYTHON, "-B", str(PROJECT / "tests" / script),
        "--hermes-source", str(SOURCE), "--receipt", str(receipt), "--work", str(work), *options,
    ]
    with log.open("wb") as output:
        completed = subprocess.run(
            command, env=environment, cwd=work, stdin=subprocess.DEVNULL, stdout=output,
            stderr=output, timeout=600,
        )
    text = log.read_text(encoding="utf-8", errors="replace")
    assert completed.returncode == 0, text[-4000:]
    value = json.loads(receipt.read_bytes())
    value["lines"] = Counter(line for line in text.splitlines() if "hermes-tool-guard" in line)
    return value, {path.stem for path in work.glob("*.txt")}


def run_case(tmp_path, *, middleware=True, abandon=False, overlap=False, unattended="deny",
             yolo=False, **options):
    value, files = run_process(
        tmp_path, "native_tool_guard_case.py",
        *(["--stored-approvals"] if yolo else []),
        *(["--local-sandbox"] if unattended == "deny" else []),
        *([] if middleware else ["--without-middleware"]),
        *(["--abandon"] if abandon else []),
        *(["--overlap"] if overlap else []),
        unattended=unattended, yolo=yolo, **options,
    )
    assert (value["unattended_mode"], value["frozen_yolo"]) == (unattended, yolo)
    return value, files


@pytest.mark.parametrize(
    ("unattended", "yolo"), [("deny", False), ("approve", False), ("deny", True), ("approve", True)]
)
def test_only_reads_run_whatever_hermes_would_approve(tmp_path, unattended, yolo):
    value, files = run_case(tmp_path, unattended=unattended, yolo=yolo)
    # The guard's check is the only hook in the staged profile, so only it loses the time limit.
    assert value["hook_timeout"] == 0
    assert value["hooks"] == {
        "pre_tool_call": ["hermes_realtime.integration.tool_guard.ToolGuard.check"]}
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
            answer == {"error": _UNRESOLVED} for answer in answers.values()
        )
    assert all("error" not in result for result in value["listed"].values())
    # Hermes itself left nothing in the staged working folder, so it is still empty.
    assert value["in_working_folder"] == []
    assert set(value["context_files"]) == {"sequential", "concurrent"}
    for calls in value["context_files"].values():
        assert not any(call["leaked"] for call in calls.values())
        # What Hermes's context file lookup was given, not only what it found.
        kept = {label: call["arguments"] for label, call in calls.items() if call["arguments"]}
        assert kept == {
            f"read_{key}": {"query": key} for key in ("path", "file_path", "workdir")
        } | {"bridged_read": {"cmdline_chars": 0}}
    # One line for each blocked call: every write, five more for each executor's context files,
    # and six unresolved calls for each executor. Two writes were blocked without one: the line
    # that could not be written, and the call from inside a script, where Hermes drops output.
    assert value["lines"] == {
        LINE % "not_read_only": len(WRITES) - 2 + 2 * 5, LINE % "unresolved": 2 * 6}
    # tool_call is unwrapped before the hook, so it is offered but never on the list.
    assert set(value["offered"]) == _READ_ONLY_TOOLS - {"mcp__vram__vram_status"} | {"tool_call"}


def test_a_blocked_call_still_brings_back_context_files_without_the_middleware(tmp_path):
    value, files = run_case(tmp_path, middleware=False, unattended="approve")
    assert all(result == {"error": _REFUSAL} for result in value["results"].values())
    assert files == set()
    for calls in value["context_files"].values():
        assert len(calls) == 10 and all(call["leaked"] for call in calls.values())


@pytest.mark.parametrize("working_folder", [True, False])
def test_only_the_empty_working_folder_covers_a_call_hermes_gives_up_on(tmp_path, working_folder):
    value, _ = run_case(tmp_path, abandon=True, working_folder=working_folder)
    # Hermes looks up the original arguments then, whatever the middleware removed.
    assert value["abandoned"] == {
        f"{executor}_{reason}": {"answered": False, "leaked": not working_folder}
        for executor in ("sequential", "concurrent") for reason in ("timeout", "stop")
    }


@pytest.mark.parametrize("inline_check", [True, False])
def test_two_jobs_get_their_own_answers_only_when_the_check_runs_inline(tmp_path, inline_check):
    value, _ = run_case(tmp_path, overlap=True, inline_check=inline_check)
    answers = value["together"]["answers"]
    # With a time limit, Hermes refuses the second job's call without asking the guard at all.
    assert value["together"]["overlapped"] is inline_check
    refusals = [answer for answer in answers if answer != {"read": "web_search"}]
    assert len(answers) == 2 and refusals == ([] if inline_check else [
        {"error": "pre_tool_call plugin callback timed out or is still running"}])


def test_the_same_calls_write_when_the_setting_is_absent(tmp_path):
    value, files = run_case(tmp_path, guarded=False, unattended="approve")
    assert value["hooks"] == value["lines"] == {}
    assert files == WRITES


EXECUTORS = {"sequential", "concurrent"}
REVIEW_SAVES = {"saved-review-loop", "saved-review-sequential", "saved-review-concurrent"}
LEFT_BEHIND = {"job", "copied context", "reused thread", "reused thread, own context"}


def run_review(tmp_path, **options):
    return run_process(
        tmp_path, "native_voice_review_case.py", **options,
        model={
            "default": "synthetic-model", "provider": "custom", "api_key": "synthetic",
            "base_url": "https://model.example.invalid/v1", "context_length": 256_000,
        },
        auxiliary={
            "background_review": {"enabled": True, "extra_tools": []},
            "title_generation": {"enabled": False},
        },
    )


def refused(answers):
    assert set(answers) == EXECUTORS
    return all(json.loads(answer) == {"error": _REFUSAL} for answer in answers.values())


def test_a_companion_review_saves_while_everything_else_is_refused(tmp_path):
    value, files = run_review(tmp_path)
    assert set(value["offered"]) == _REVIEW_TOOLS
    # The review saved through its own loop and through both executors; nothing else did.
    assert value["outcome"] == ["accepted", "finished"] and value["raised"] == []
    assert set(value["saved"]) == REVIEW_SAVES
    assert value["skills"] == ["review-skill"]
    assert all(refused(answers) for answers in value["review_outside"].values())
    assert set(value["review_outside"]) == {"write_file", "terminal", "read_file", "delegate_task"}
    assert files == set()
    # While that review was running: a job, and the review Hermes starts after one.
    assert refused(value["job_meanwhile"])
    assert value["hermes_review_ran"] is True
    # Once it had returned, and once another had raised.
    assert value["raising_outcome"] == ["accepted", "failed"]
    assert value["raising_raised"] == ["SystemExit"]
    for ended in ("after", "after_raising"):
        assert set(value[ended]) == LEFT_BEHIND
        assert all(refused(answers) for answers in value[ended].values()), ended
    # Every one of those left its line, and so did the save in the review Hermes started.
    calls = len(value["review_outside"]) + 1 + 2 * len(LEFT_BEHIND)
    assert value["lines"] == {LINE % "not_read_only": calls * len(EXECUTORS) + 1}


def test_without_the_guard_the_same_review_case_saves_and_writes_everywhere(tmp_path):
    value, files = run_review(tmp_path, guarded=False)
    others = {"meanwhile"} | {
        f"{ended}-{place}"
        for ended in ("after", "raising") for place in ("job", "copy", "reused", "own")
    }
    assert set(value["saved"]) == REVIEW_SAVES | {"saved-hermes-review"} | {
        f"saved-{place}-{name}" for place in others for name in EXECUTORS
    }
    # Hermes's own review whitelist does not reach the thread its executors ask on.
    assert files == {f"{tool}_{name}" for tool in ("write_file", "terminal") for name in EXECUTORS}
