"""One kind per job inside the pinned Hermes's own plugin loader, hooks and executors.

Opt-in, with the same two settings as test_tool_guard_native.py, which also explains them.
"""

import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hermes_realtime.integration.tool_guard import _REFUSAL
from scripts.native_run_witness import result_object
from tests.integration.test_one_kind_per_job import NO_JOB, refusal_of
from tests.integration.test_project_reading import document, setting
from tests.test_tool_guard_native import LINE, PYTHON, SOURCE, run_process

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


def run_case(tmp_path, *options, inline_check=True, **settings):
    return run_process(
        tmp_path, "native_one_kind_case.py", *options, inline_check=inline_check,
        settings={"web_evidence": True, "presentation": PRESENTATION} | settings,
    )[0]


@pytest.mark.parametrize("inline_check", [True, False], ids=["inline", "hook thread"])
def test_one_job_uses_one_kind_and_a_refusal_brings_nothing_back(tmp_path, inline_check):
    snapshot = setting(tmp_path / "copy.json", document(name="hermes-realtime"))
    value = run_case(tmp_path, inline_check=inline_check, project_snapshot=snapshot)
    assert value["hooks"] == ["ToolGuard.check"]
    assert value["inline"] is inline_check
    busy = set() if inline_check else {BUSY}

    # What the model is shown before it can choose a tool, and what ends its job.
    assert set(value["listed"]) == {"project_list", "project_read", "project_search"}
    for line in value["listed"].values():
        assert line.startswith("hermes-realtime: ") and line.endswith(", not after web use.")
    assert value["goes_on_after_an_answer"] == [False, False]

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

    # One line for each refusal: two undecided calls and the late one; four in each order, two
    # in each batch, and one a round from each of the two jobs side by side.
    projects = sum(ran[0].startswith("project") for ran in value["batches"])
    lines = {
        LINE % "untied": 3, LINE % "web_after_project": 4 * 4 + 2 * projects + 25,
        LINE % "project_after_web": 4 * 4 + 2 * (25 - projects) + 25,
    }
    # Hermes answers for a busy hook itself, so then the guard has fewer calls to refuse.
    assert value["lines"] == lines if inline_check else set(value["lines"]) == set(lines)


@contextlib.contextmanager
def model_on_loopback(path, answer):
    """Serve ``answer(request)``, a media type and a text, at ``path``; yields the port."""

    class Model(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_error(404)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path != path:
                return self.send_error(404)
            media_type, text = answer(json.loads(body))
            self.send_response(200)
            self.send_header("Content-Type", media_type)
            self.end_headers()
            self.wfile.write(text.encode())

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield server.server_port
        finally:
            server.shutdown()


def responses_stream(item, status="completed"):
    """The events of one Responses reply that holds one output item."""
    response = {"id": "resp_1", "object": "response", "created_at": 1, "status": status,
                "model": "synthetic-model", "output": [item], "tools": [], "tool_choice": "auto",
                "parallel_tool_calls": True}
    events = [
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": f"response.{status}", "response": response},
    ]
    return "text/event-stream", "".join(
        f"event: {event['type']}\ndata: {json.dumps(event | {'sequence_number': number})}\n\n"
        for number, event in enumerate(events))


def responses_message(text):
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


@contextlib.contextmanager
def stand_in_model():
    """A Responses model on loopback that answers every request; yields its port and requests."""
    requests = []

    def answer(request):
        requests.append(request)
        return responses_stream(responses_message("Synthetic answer."))

    with model_on_loopback("/v1/responses", answer) as port:
        yield port, requests


@pytest.mark.parametrize("project_copy", [True, False])
def test_only_a_project_copy_keeps_the_provider_from_searching(tmp_path, project_copy):
    settings = {"web_evidence": True}
    if project_copy:
        settings["project_snapshot"] = setting(
            tmp_path / "copy.json", document(name="hermes-realtime"))
    with stand_in_model() as (port, requests):
        settings["presentation"] = {
            "provider": "xai", "base_url": f"http://127.0.0.1:{port}/v1",
            "model": "synthetic-model", "api_mode": "codex_responses",
            "api_key_env": "SYNTHETIC_KEY",
        }
        value, _ = run_process(
            tmp_path, "native_provider_search_case.py", "--port", str(port), settings=settings,
            web={"backend": "xai"})
    # An admitted job, then a turn that belongs to none, like Hermes's own review after a job.
    assert set(value["answers"].values()) == {"Synthetic answer."} and len(requests) == 2
    assert (value["rows"], value["disposition"], value["invalid"]) == (1, "no_web", False)
    for request in requests:
        offered = [tool.get("name", tool["type"]) for tool in request["tools"]]
        assert "web_extract" in offered
        # Hermes declares the provider's own search here in place of its web_search.
        assert ({"type": "web_search"} in request["tools"]) is not project_copy
        assert ("web_search" in offered) is not project_copy
        assert ("project_read" in str(request["tools"])) is project_copy


def test_without_a_copy_a_project_tool_name_means_nothing(tmp_path):
    value = run_case(tmp_path, "--stand-in")
    assert all(json.loads(answer) == {"error": _REFUSAL} for answer in value["stand_in"].values())
    assert value["ran"] == ["web_search"] * 2
