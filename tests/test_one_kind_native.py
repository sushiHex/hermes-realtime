"""One kind per job inside the pinned Hermes's own plugin loader, hooks and executors.

Opt-in, with the same two settings as test_tool_guard_native.py, which also explains them.
"""

import json

import pytest

from hermes_realtime.integration.tool_guard import _REFUSAL
from scripts.native_run_witness import result_object
from tests.integration.test_one_kind_per_job import NO_JOB, refusal_of
from tests.integration.test_project_reading import document, setting
from tests.test_tool_guard_native import PYTHON, SOURCE, run_process

pytestmark = pytest.mark.skipif(
    not (SOURCE and PYTHON), reason="HERMES_PROOF_SOURCE and HERMES_PROOF_PYTHON are not set"
)
PRESENTATION = {
    "provider": "custom", "base_url": "https://model.example.invalid/v1",
    "model": "synthetic-model", "api_key_env": "SYNTHETIC_KEY",
}
TOOL = {"web": "web_extract", "project": "project_search"}
REFUSED = {kind: refusal_of(tool) for kind, tool in TOOL.items()}
# With a hook timeout, Hermes asks a hook for one call at a time and blocks one that finds it busy.
BUSY = "pre_tool_call plugin callback timed out or is still running"


def run_case(tmp_path, *options, hook_timeout=0, **settings):
    return run_process(
        tmp_path, "native_one_kind_case.py", *options, hook_timeout=hook_timeout,
        settings={"web_evidence": True, "presentation": PRESENTATION} | settings,
    )[0]


@pytest.mark.parametrize("hook_timeout", [0, 30], ids=["inline", "hook thread"])
def test_one_job_uses_one_kind_and_a_refusal_brings_nothing_back(tmp_path, hook_timeout):
    snapshot = setting(tmp_path / "copy.json", document(name="hermes-realtime"))
    value = run_case(tmp_path, hook_timeout=hook_timeout, project_snapshot=snapshot)
    assert value["hooks"] == ["ToolGuard.check"]
    assert value["inline"] is (hook_timeout == 0)
    busy = {BUSY} if hook_timeout else set()

    # What the model is shown before it can choose a tool, and what ends its job.
    assert set(value["listed"]) == {"project_list", "project_read", "project_search"}
    for line in value["listed"].values():
        assert line.startswith("hermes-realtime: ") and line.endswith(", not after web use.")
    assert (value["stall_guards"], value["intent_ack"]) == (False, "off")

    # Both executors, the project tool called by name and through tool_call, in both orders.
    assert len(value["orders"]) == 8
    for label, job in value["orders"].items():
        first, second = job["order"][0], job["order"][1]
        assert job["ran"] == [TOOL[first]] * 2, label
        for kind, answer in zip(job["order"], job["answers"], strict=True):
            assert "marker-on-disk" not in answer, label
            # The run witness reads every answer, so Hermes added no remark of its own.
            read = result_object(TOOL[kind], answer)
            assert read == {"error": REFUSED[second]} if kind == second else "error" not in read
        assert (job["web_seen"], job["other_tool_seen"]) == (first == "web", True), label
        assert job["invalid"] is False, label

    # Both kinds in one message, side by side.
    assert len(value["batches"]) == 25
    for ran in value["batches"]:
        assert ran and len({name.split("_")[0] for name in ran}) == 1

    # Two jobs of different kinds at the same time.
    for own, job in value["side_by_side"].items():
        assert {name.split("_")[0] for name in job["ran"]} == {own}
        for kind, answer in job["answers"]:
            read = result_object({"web": "web_search", "project": "project_search"}[kind], answer)
            assert read.get("error") in ({None} if kind == own else {REFUSED[kind]}) | busy

    # No decision, and a job that has ended.
    assert value["undecided"] == dict.fromkeys(("web_search", "project_read"), {"error": NO_JOB})
    assert value["undecided_ran"] == []
    assert result_object("web_search", value["late"]) == {"error": NO_JOB}
    assert value["late_ran"] == ["project_read"]


def test_without_a_copy_a_project_tool_name_means_nothing(tmp_path):
    value = run_case(tmp_path, "--stand-in")
    assert all(json.loads(answer) == {"error": _REFUSAL} for answer in value["stand_in"].values())
    assert value["ran"] == ["web_search"] * 2
