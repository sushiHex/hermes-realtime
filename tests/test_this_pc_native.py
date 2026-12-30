"""this_pc_status inside the pinned Hermes's own plugin loader, registry and executors.

Opt-in, with the same two settings as test_tool_guard_native.py, which also explains them.
"""

import json
import sys

import pytest

from hermes_realtime.integration.tool_guard import _REFUSAL
from tests.test_tool_guard_native import LINE, PYTHON, SOURCE, run_process

pytestmark = pytest.mark.skipif(
    not (SOURCE and PYTHON) or sys.platform != "win32",
    reason="HERMES_PROOF_SOURCE and HERMES_PROOF_PYTHON are not set, or this is not Windows",
)
EXECUTORS = {"sequential", "concurrent"}


def run_case(tmp_path, *options, **settings):
    value, files = run_process(tmp_path, "native_this_pc_case.py", *options, settings=settings)
    assert files == set()
    calls = {
        label: [json.loads(answers[executor]) for executor in sorted(EXECUTORS)]
        for label, answers in value["calls"].items() if set(answers) == EXECUTORS
    }
    assert calls.pop("other") == [{"error": _REFUSAL}] * 2
    return value, calls


def test_hermes_offers_the_tool_and_runs_it_when_it_is_switched_on(tmp_path):
    value, calls = run_case(tmp_path, this_pc_status=True)
    assert "this_pc_status" in value["voice_model_sees"]
    assert value["worker_is_offered"] is True
    assert value["listed"] == "Free disk space, memory, uptime and time of this Windows PC."
    refused = {"error": "this_pc_status takes no arguments; call it again without any"}
    assert calls.pop("argument") == [refused] * 2
    assert set(calls) == {"direct", "bridge"}
    for record in (*calls["direct"], *calls["bridge"]):
        assert set(record) == {
            "fixed_drives", "memory", "windows_running_for", "windows_started", "local_time"}
        assert record["fixed_drives"] and all(
            set(drive) == {"drive", "total", "free"} for drive in record["fixed_drives"])
    # Only the two writes were blocked.
    assert value["lines"] == {LINE % "not_read_only": 2}


@pytest.mark.parametrize("settings", [{}, {"this_pc_status": False}], ids=["absent", "off"])
def test_hermes_knows_no_such_tool_when_it_is_switched_off(tmp_path, settings):
    value, _ = run_case(tmp_path, **settings)
    assert "this_pc_status" not in value["voice_model_sees"]
    assert value["worker_is_offered"] is False and value["listed"] is None


def test_the_name_alone_opens_nothing_when_it_is_switched_off(tmp_path):
    value, calls = run_case(tmp_path, "--stand-in")
    assert value["listed"] == "Stand-in"
    assert calls == dict.fromkeys(("direct", "bridge", "argument"), [{"error": _REFUSAL}] * 2)
