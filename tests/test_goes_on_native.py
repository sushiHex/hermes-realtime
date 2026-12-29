"""A reply that Hermes goes on from, through whole turns of the pinned Hermes's own loop (#701).

Opt-in, with the same two settings as test_tool_guard_native.py, which also explains them.
Hermes decides by itself whether a job goes on; the script only says what the model answers.
"""

import json
import re

import pytest

from tests.integration.test_one_kind_per_job import NO_JOB
from tests.integration.test_project_reading import document, setting
from tests.integration.test_web_evidence_contract import _host_terminal
from tests.test_one_kind_native import model_on_loopback, responses_message, responses_stream
from tests.test_tool_guard_native import PYTHON, SOURCE, run_process

pytestmark = pytest.mark.skipif(
    not (SOURCE and PYTHON), reason="HERMES_PROOF_SOURCE and HERMES_PROOF_PYTHON are not set"
)
SEARCH = ("web_search", {"query": "synthetic report"})
READ = ("web_extract", {"urls": ["https://example.com/report"]})
STATUS = ("tool_call", {"name": "mcp__vram__vram_status", "arguments": {}})
PAGE = "Only the page says forty-two."
CUT = {"cut": "This answer stops in the mid"}
# Two short replies that only Hermes can tell from an answer, each for one of its detectors.
ANNOUNCED = "I found the page. Let me now read it."
ACKNOWLEDGED = "I'll look at the files in the repository first."
REFUSAL = '{"error": "policy_refused"}'
COMMENTARY = {"commentary": "I found something and will check it."}
REASONING = {"reasoning": "The answer still needs a final message."}
THINKING = "<think>Read the page before giving a final answer.</think>"
LEAKED_CALL = 'assistant to=functions.web_extract {"urls":["https://example.com/report"]}'
NATIVE_INCOMPLETE = "Codex response remained incomplete after 3 continuation attempts"
# What the model answers in each job, one entry for each request: a call or a final text.
SCRIPTS = {
    "page": [SEARCH, ANNOUNCED, READ, "The page has it."],
    "status": ["I'll check that. Let me now run it.", STATUS, "The card is idle."],
    "acknowledged": [ACKNOWLEDGED, STATUS, "The files are fine."],
    "twice": [SEARCH, ANNOUNCED, ANNOUNCED, READ, "The page has it."],
    "third": [SEARCH, ANNOUNCED, ANNOUNCED, ANNOUNCED],
    "cut": ["I'll check that. Let me now run it.", CUT],
    "cut-web": [SEARCH, ANNOUNCED, CUT],
    "tidied": ["\nThe page explains the <think> tag.\n"],
    "ended": ["Nothing to look up."],
    "ended-review": ["Nothing to look up."],
    "review": [SEARCH, "Reviewed."],
    "commentary": [COMMENTARY, "The answer is ready."],
    "commentary-exhausted": [COMMENTARY] * 3,
    "commentary-web": [SEARCH, COMMENTARY, READ, "The page has it."],
    "reasoning": [REASONING, "The answer is ready."],
    "reasoning-exhausted": [REASONING] * 3,
    "thinking-web": [SEARCH, THINKING, READ, "The page has it."],
    "leaked-call-web": [SEARCH, LEAKED_CALL, READ, "The page has it."],
}


def chat_reply(request, reply):
    """One chat completion, whole or as a stream, whichever the request asks for."""
    text, calls, reason = reply, None, "stop"
    if type(reply) is dict:
        text, reason = reply["cut"], "length"
    elif type(reply) is tuple:
        text, reason = None, "tool_calls"
        calls = [{"index": 0, "id": "call_1", "type": "function", "function": {
            "name": reply[0], "arguments": json.dumps(reply[1])}}]
    message = {"role": "assistant", "content": text} | ({"tool_calls": calls} if calls else {})
    head = {"id": "chat_1", "created": 1, "model": "synthetic-model"}
    if request.get("stream") is not True:
        return "application/json", json.dumps(head | {"object": "chat.completion", "choices": [
            {"index": 0, "finish_reason": reason, "message": message}]})
    chunks = [
        head | {"object": "chat.completion.chunk", "choices": [
            {"index": 0, "finish_reason": end, "delta": delta}]}
        for delta, end in ((message, None), ({}, reason))
    ]
    return "text/event-stream", "".join(
        f"data: {data}\n\n" for data in [*map(json.dumps, chunks), "[DONE]"])


def responses_reply(_request, reply):
    if type(reply) is dict:
        if "commentary" in reply:
            return responses_stream(responses_message(reply["commentary"]) | {
                "phase": "commentary"})
        if "reasoning" in reply:
            return responses_stream({
                "type": "reasoning", "id": "rs_1", "summary": [
                    {"type": "summary_text", "text": reply["reasoning"]}]})
        return responses_stream(responses_message(reply["cut"]), "incomplete")
    if type(reply) is tuple:
        return responses_stream({
            "type": "function_call", "id": "fc_1", "call_id": "call_1", "status": "completed",
            "name": reply[0], "arguments": json.dumps(reply[1])})
    return responses_stream(responses_message(reply))


class Model:
    """Answers each job's requests from its script, and each presenter call from its input."""

    def __init__(self, reply):
        self.reply, self.given, self.presented = reply, dict.fromkeys(SCRIPTS, 0), {}

    def __call__(self, request):
        text = json.dumps(request)
        # The latest job named: a review's request may also hold the job it looks at.
        job = re.findall(r"job:([a-z-]+)", text)[-1]
        if "voice_detail" in text:
            self.presented.setdefault(job, []).append(PAGE in text)
            support = PAGE if PAGE in text else "There is only a search snippet."
            return self.reply(request, json.dumps({
                "answer": {"lead": "The report was found.", "support": support},
                "source_ids": [0]}))
        script, number = SCRIPTS[job], self.given[job]
        self.given[job] += 1
        # Past the script the turn should have ended; say so instead of failing the request.
        return self.reply(request, script[number] if number < len(script) else "Out of script.")


ROUTES = {
    "chat_completions": ("custom", "/v1/chat/completions", chat_reply),
    "codex_responses": ("xai", "/v1/responses", responses_reply),
}


def run_jobs(tmp_path, api_mode, *jobs, **settings):
    provider, path, reply = ROUTES[api_mode]
    model = Model(reply)
    with model_on_loopback(path, model) as port:
        value, _ = run_process(
            tmp_path, "native_goes_on_case.py", "--port", str(port), "--provider", provider,
            "--jobs", *jobs, settings=settings | {"web_evidence": True, "presentation": {
                "provider": provider, "base_url": f"http://127.0.0.1:{port}/v1",
                "model": "synthetic-model", "api_mode": api_mode, "api_key_env": "SYNTHETIC_KEY",
            }})
    assert value["api_mode"] == api_mode
    return value, model


@pytest.mark.parametrize("api_mode", ROUTES)
def test_a_job_that_hermes_goes_on_with_delivers_its_real_answer(tmp_path, api_mode):
    names = [
        "page", "status", "acknowledged", "twice", "third", "cut", "cut-web", "tidied", "ended"]
    value, model = run_jobs(tmp_path, api_mode, *names)
    # The profile leaves both of Hermes's detectors as they come.
    assert value["goes_on"] == [True, "auto"]
    jobs = value["jobs"]
    status = "mcp__vram__vram_status"

    # Search, short reply, page read, final answer: one presenter call, and it had the page.
    for name in ("page", "twice"):
        assert jobs[name]["outcome"] == ["presented", None], name
        assert PAGE in jobs[name]["output"] and "The page has it." not in jobs[name]["output"]
        assert jobs[name]["ran"] == ["web_search", "web_extract"]
        assert model.presented[name] == [True]
    # Hermes takes a third announcement as the end, so it is presented like any other.
    assert jobs["third"]["outcome"] == ["presented", None]
    assert jobs["third"]["output"].startswith("<voice>") and model.presented["third"] == [False]

    # Without web use, the last reply is delivered as the model wrote it.
    assert (jobs["status"]["output"], jobs["status"]["outcome"], jobs["status"]["ran"]) == (
        "The card is idle.", ["no_web", None], [status])
    # The second detector belongs to the Responses route; on chat that reply is the answer.
    went_on = api_mode == "codex_responses"
    assert (jobs["acknowledged"]["output"], jobs["acknowledged"]["ran"]) == (
        ("The files are fine.", [status]) if went_on else (ACKNOWLEDGED, []))
    assert jobs["acknowledged"]["outcome"] == ["no_web", None]
    # Hermes takes the tag and the outer line breaks out, and that text is the attested one.
    assert (jobs["tidied"]["output"], jobs["tidied"]["outcome"]) == (
        "The page explains the tag.", ["no_web", None])

    # A cut-off reply is refused, also after the job went on.
    for name in ("cut", "cut-web"):
        assert (jobs[name]["output"], jobs[name]["outcome"]) == (
            REFUSAL, ["refused", "final_response"]), name
    # A web call after the end makes the job refused.
    assert jobs["ended"]["outcome"] == ["refused", "closed"]
    # Hermes itself asked exactly as often as each script says.
    expected = {name: len(SCRIPTS[name]) for name in names} | (
        {} if went_on else {"acknowledged": 1})
    assert {name: model.given[name] for name in names} == expected
    assert set(model.presented) == {"page", "twice", "third"}


def test_with_a_project_copy_no_call_runs_after_the_answer(tmp_path):
    snapshot = setting(tmp_path / "copy.json", document(name="hermes-realtime"))
    value, model = run_jobs(
        tmp_path, "chat_completions", "ended", "ended-review", project_snapshot=snapshot)
    assert value["goes_on"] == [False, False]
    for name, job in value["jobs"].items():
        assert NO_JOB in job["late"]["answer"], name
        # Not the late call, and not the search that a later turn under the same key asked for.
        assert (job["ran"], job["late"]["ran"]) == ([], []), name
    assert value["jobs"]["ended-review"]["late"]["review"] == REFUSAL
    assert model.given["review"] == 0  # Refused before reaching the provider.


@pytest.mark.asyncio
async def test_codex_can_continue_without_a_final_message(tmp_path):
    names = (
        "commentary", "reasoning", "commentary-exhausted", "reasoning-exhausted",
        "commentary-web", "leaked-call-web",
    )
    value, model = run_jobs(tmp_path, "codex_responses", *names)
    jobs = value["jobs"]
    for name in ("commentary", "reasoning"):
        assert (jobs[name]["output"], jobs[name]["outcome"]) == (
            "The answer is ready.", ["no_web", None]), name
    for name in ("commentary-exhausted", "reasoning-exhausted"):
        # The gateway records this text as completed. The host must withhold it.
        job = jobs[name]
        assert (job["output"], job["outcome"]) == (
            NATIVE_INCOMPLETE, ["refused", "final_response"]), name
        terminal = await _host_terminal(job["report"], {
            "object": "hermes.run", "run_id": job["run_id"], "status": "completed",
            "output": job["output"],
        }, job["run_id"], value["generation"])
        assert terminal["event"] == "run.failed"
        assert "output" not in terminal and NATIVE_INCOMPLETE not in terminal["error"]
    for name in ("commentary-web", "leaked-call-web"):
        assert jobs[name]["outcome"] == ["presented", None], name
        assert PAGE in jobs[name]["output"]
        assert "The page has it." not in jobs[name]["output"] and "to=functions" not in (
            jobs[name]["output"])
        assert jobs[name]["ran"] == ["web_search", "web_extract"]
    assert model.presented == {"commentary-web": [True], "leaked-call-web": [True]}
    assert {name: model.given[name] for name in names} == {
        name: len(SCRIPTS[name]) for name in names}


def test_chat_can_continue_after_thinking_only_while_reading_a_page(tmp_path):
    value, model = run_jobs(tmp_path, "chat_completions", "thinking-web")
    job = value["jobs"]["thinking-web"]
    assert job["outcome"] == ["presented", None]
    assert job["ran"] == ["web_search", "web_extract"]
    assert PAGE in job["output"] and "The page has it." not in job["output"]
    assert model.presented == {"thinking-web": [True]}
    assert model.given["thinking-web"] == len(SCRIPTS["thinking-web"])
