"""A reply that Hermes goes on from does not decide its run (#701).

Hermes can answer a short reply by asking the model again in the same turn. A decision without
a source claim is then withdrawn. A web-only reply is passed on before it is decided, because
the presenter would replace the words that make Hermes go on. The same rules run through whole
turns of the pinned Hermes in test_goes_on_native.py; the detector here is a stand-in.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
import types
from types import SimpleNamespace
from typing import Any

import pytest

from hermes_realtime.integration import native_web_evidence
from hermes_realtime.integration.native_web_evidence import NativeWebEvidence, _RequestBinding
from hermes_realtime.integration.web_evidence_contract import (
    CONTRACT,
    attestation_outcome,
    attestation_valid,
)
from tests.test_native_web_evidence import (
    GENERATION,
    RUN_ID,
    _bind_run,
    _final_response,
    _install_fake_openai_models,
    _observer,
    _Presentation,
    _terminal_status,
    _tool_call_response,
    _web_turn,
)

FIRST = "I will look at that."
ANNOUNCED = "I found the page. Let me now read it."
ANSWER = "The report supports it."
REFUSAL = '{"error": "policy_refused"}'
MODES = ["chat_completions", "codex_responses"]


def _hermes(monkeypatch: Any, *, config: Any = None, **helpers: Any) -> list[str]:
    """Stand in for the two Hermes modules; returns the names of the calls made to them."""
    calls: list[str] = []

    def strip_think_blocks(agent: object, text: str) -> str:
        assert agent is None
        return text.removesuffix("<think>Fine.</think>")

    def load_config_readonly() -> Any:
        calls.append("config")
        if isinstance(config, Exception):
            raise config
        return {"agent": {}} if config is None else config

    functions = {
        "strip_think_blocks": strip_think_blocks,
        "trailing_continue_intent": lambda text: text.endswith("Let me now read it."),
    } | helpers
    for name, contents in {
        "agent": {}, "agent.agent_runtime_helpers": functions,
        "hermes_cli": {}, "hermes_cli.config": {"load_config_readonly": load_config_readonly},
    }.items():
        module = types.ModuleType(name)
        module.__dict__.update({key: value for key, value in contents.items() if value})
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def _job(presentation: _Presentation | None = None) -> NativeWebEvidence:
    observer = _observer(presentation)
    task = asyncio.current_task()
    assert task is not None
    _bind_run(observer, task)
    return observer


async def _reply(
    observer: NativeWebEvidence, response: Any, *, turn: object = "turn-1",
    api_mode: str = "chat_completions", requests: list[object] | None = None,
) -> Any:
    """One model request of ``turn`` that brings back ``response`` (a text is a final reply)."""
    if type(response) is str:
        response = _final_response(response)

    def reply(request: object) -> Any:
        if requests is not None:
            requests.append(request)
        return response

    return await asyncio.to_thread(
        observer.llm_execution, request={"model": "test"}, provider="test",
        base_url="https://example.com", model="test", api_mode=api_mode, turn_id=turn,
        next_call=reply,
    )


def _text(response: Any) -> str:
    text = response.choices[0].message.content
    assert type(text) is str
    return text


def _other_turn(observer: NativeWebEvidence) -> None:
    observer.tool_execution(tool_name="terminal", args={}, next_call=lambda _args: "tool output")


def _outcome(observer: NativeWebEvidence, output: str) -> Any:
    """What the host makes of the run after its terminal status read."""
    return attestation_outcome(
        observer._finish_report(RUN_ID, "completed", output), GENERATION, RUN_ID, output)


# --- the attested text is the one Hermes publishes --------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [False, True], ids=["no web", "mixed"])
async def test_a_reply_that_hermes_tidies_is_attested_as_published(
    monkeypatch: Any, mixed: bool,
) -> None:
    _hermes(monkeypatch)
    observer = _job()
    if mixed:
        _web_turn(observer)
    _other_turn(observer)
    written = f"\n{ANSWER}\n<think>Fine.</think>"
    response = _final_response(written)
    assert await _reply(observer, response) is response and _text(response) == written
    assert _outcome(observer, ANSWER) == ("mixed_ungrounded" if mixed else "no_web", None)
    # Only that text: not the one the model wrote.
    assert not attestation_valid(observer.reports[RUN_ID], GENERATION, RUN_ID, written)


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [False, True], ids=["no web", "mixed"])
async def test_a_reply_that_hermes_would_empty_is_never_attested_as_empty(
    monkeypatch: Any, mixed: bool,
) -> None:
    _hermes(monkeypatch)
    observer = _job()
    if mixed:
        _web_turn(observer)
        _other_turn(observer)
    reasoning = "<think>Fine.</think>"
    assert _text(await _reply(observer, reasoning)) == reasoning
    assert RUN_ID not in observer.reports
    assert _outcome(observer, reasoning) == ("refused", "final_response")
    assert not attestation_valid(observer.reports[RUN_ID], GENERATION, RUN_ID, "")


# --- a decision without a source claim is withdrawn -------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [False, True], ids=["no web", "mixed"])
async def test_the_last_reply_of_the_turn_is_the_one_attested(mixed: bool) -> None:
    observer = _job()
    if mixed:
        _web_turn(observer)
    _other_turn(observer)
    first = _final_response(FIRST)
    assert await _reply(observer, first) is first
    assert attestation_valid(observer.reports[RUN_ID], GENERATION, RUN_ID, FIRST)
    assert observer.rows[RUN_ID]["closed"] is True

    call = _tool_call_response()
    assert await _reply(observer, call) is call
    # Nothing is decided now, and nothing that was decided is left to be read.
    assert RUN_ID not in observer.reports
    assert observer.rows[RUN_ID]["closed"] is False
    _other_turn(observer)
    assert _text(await _reply(observer, ANSWER)) == ANSWER

    report = observer.reports[RUN_ID]
    assert attestation_outcome(report, GENERATION, RUN_ID, ANSWER) == (
        "mixed_ungrounded" if mixed else "no_web", None)
    assert not attestation_valid(report, GENERATION, RUN_ID, FIRST)
    assert observer.presentation.calls == 0  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_a_search_after_a_first_reply_still_ends_at_the_presenter() -> None:
    presentation = _Presentation()
    observer = _job(presentation)
    await _reply(observer, FIRST)
    await _reply(observer, _tool_call_response())
    _web_turn(observer)
    published = _text(await _reply(observer, ANSWER))
    # The presenter itself checks that its input still holds the objective.
    assert presentation.calls == 1 and published.startswith("<voice>")
    assert _outcome(observer, published) == ("presented", None)


@pytest.mark.asyncio
async def test_a_search_whose_answer_was_not_observed_is_refused_after_a_first_reply() -> None:
    observer = _job()
    await _reply(observer, FIRST)
    await _reply(observer, _tool_call_response())
    _web_turn(observer)
    assert _outcome(observer, FIRST) == ("refused", "unobserved")


@pytest.mark.asyncio
@pytest.mark.parametrize("turn", ["turn-2", None, 1, "missing"])
async def test_only_a_request_of_the_same_turn_takes_a_decision_back(
    turn: object, monkeypatch: Any,
) -> None:
    _install_fake_openai_models(monkeypatch)
    observer = _job()
    await _reply(observer, FIRST, turn=None if turn == "missing" else "turn-1")
    before = observer.reports[RUN_ID]
    # Such as Hermes's own review of the job, which runs under the same key.
    await _reply(observer, _tool_call_response(), turn=None if turn == "missing" else turn)
    assert observer.reports[RUN_ID] == before
    assert observer.rows[RUN_ID]["closed"] is True
    assert _outcome(observer, FIRST) == ("no_web", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["completed", "failed", "cancelled", "interrupted"])
async def test_nothing_is_taken_back_after_the_host_has_read_the_end(status: str) -> None:
    observer = _job()
    await _reply(observer, FIRST)
    raw = await _terminal_status(observer, {"status": status, "output": FIRST})
    assert attestation_valid(raw, GENERATION, RUN_ID, FIRST)
    observer._get_session_key = lambda: RUN_ID
    observer.adapter = SimpleNamespace(_active_run_tasks={RUN_ID: asyncio.current_task()})
    await _reply(observer, _tool_call_response())
    assert observer.reports[RUN_ID] == raw
    assert observer.rows[RUN_ID]["closed"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["stop", "close"])
async def test_a_stop_after_a_decision_is_final(end: str) -> None:
    observer = _job()
    await _reply(observer, FIRST)
    if end == "stop":
        observer.stop(RUN_ID)
    else:
        observer.close()
    await _reply(observer, _tool_call_response())
    assert observer.rows[RUN_ID]["closed"] is True
    assert _outcome(observer, FIRST) == ("refused", "closed")


@pytest.mark.asyncio
async def test_a_retirement_cannot_fall_between_finding_a_run_and_taking_it_back() -> None:
    """Another run's admission retires a finished one; its answer must then still be found."""
    observer = _observer()
    finish = asyncio.Event()
    task = asyncio.create_task(finish.wait())
    _bind_run(observer, task)
    await _reply(observer, FIRST)
    scope, loop, retired = observer.scope, asyncio.get_running_loop(), []

    async def end_the_run() -> None:
        finish.set()
        await task

    def retire() -> None:
        with observer.lock:
            observer._retire_locked()

    def scope_then_the_run_ends() -> Any:
        found = scope()
        asyncio.run_coroutine_threadsafe(end_the_run(), loop).result(20)
        thread = threading.Thread(target=retire)
        thread.start()
        thread.join(0.5)  # It can finish only if the caller does not hold the lock.
        retired.append(thread)
        return found

    observer.scope = scope_then_the_run_ends  # type: ignore[method-assign]
    await _reply(observer, _tool_call_response())
    await asyncio.to_thread(retired[0].join, 20)
    assert RUN_ID not in observer.rows
    assert _outcome(observer, FIRST) == ("ungrounded", "unobserved")


@pytest.mark.asyncio
@pytest.mark.parametrize("replayed", [False, True])
@pytest.mark.parametrize("mixed", [False, True], ids=["no web", "mixed"])
async def test_a_repeated_post_still_finds_a_run_that_went_on(mixed: bool, replayed: bool) -> None:
    observer = _job()
    if mixed:
        _web_turn(observer)
    _other_turn(observer)
    await _reply(observer, FIRST)
    await _reply(observer, _tool_call_response())
    row = observer.rows[RUN_ID]
    binding = _RequestBinding(
        CONTRACT, GENERATION, "Summarize the report.", time.monotonic() + 120)
    assert observer._accepted_row(binding, RUN_ID, replayed) is row
    assert row["disposition"] is None and row["invalid"] is False


# --- a web-only reply that Hermes will not accept as the end ----------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [ANNOUNCED, ANNOUNCED + "<think>Fine.</think>"])
async def test_a_web_only_reply_that_hermes_goes_on_from_is_passed_on(
    monkeypatch: Any, capsys: Any, text: str,
) -> None:
    _hermes(monkeypatch)
    presentation = _Presentation()
    observer = _job(presentation)
    _web_turn(observer)
    reply = _final_response(text)
    assert await _reply(observer, reply) is reply
    row = observer.rows[RUN_ID]
    assert (row["closed"], row["disposition"], row["output_sha256"]) == (False, None, None)
    assert presentation.calls == 0 and RUN_ID not in observer.reports
    assert capsys.readouterr().out == ""

    published = _text(await _reply(observer, ANSWER))
    assert presentation.calls == 1 and published.startswith("<voice>")
    assert _outcome(observer, published) == ("presented", None)


@pytest.mark.asyncio
async def test_a_search_that_found_nothing_usable_still_goes_on(monkeypatch: Any) -> None:
    _hermes(monkeypatch)
    presentation = _Presentation()
    observer = _job(presentation)
    _web_turn(observer, json.dumps({"success": True, "data": {"web": []}}))
    # Passed on before the sources are judged: Hermes can still search again.
    reply = _final_response(ANNOUNCED)
    assert await _reply(observer, reply) is reply
    await _reply(observer, _tool_call_response())
    _web_turn(observer)
    published = _text(await _reply(observer, ANSWER))
    assert presentation.calls == 1
    assert _outcome(observer, published) == ("presented", None)


@pytest.mark.asyncio
async def test_a_passed_on_reply_that_was_the_last_one_never_reaches_the_user(
    monkeypatch: Any,
) -> None:
    _hermes(monkeypatch)
    observer = _job()
    _web_turn(observer)
    await _reply(observer, ANNOUNCED)
    raw = await _terminal_status(observer, {"status": "completed", "output": ANNOUNCED})
    assert not attestation_valid(raw, GENERATION, RUN_ID, ANNOUNCED)
    assert attestation_outcome(raw, GENERATION, RUN_ID, ANNOUNCED) == ("refused", "unobserved")


@pytest.mark.asyncio
@pytest.mark.parametrize("taken_back", [0, 1, 2])
async def test_hermes_goes_on_at_most_twice_in_one_turn_whatever_the_reason(
    monkeypatch: Any, taken_back: int,
) -> None:
    _hermes(monkeypatch)
    presentation = _Presentation()
    observer = _job(presentation)
    for _ in range(taken_back):
        await _reply(observer, FIRST)
    if taken_back:
        await _reply(observer, _tool_call_response())
    _web_turn(observer)
    for _ in range(2 - taken_back):
        assert _text(await _reply(observer, ANNOUNCED)) == ANNOUNCED
    assert presentation.calls == 0
    # Hermes takes this one as the end, so it goes to the presenter as today.
    published = _text(await _reply(observer, ANNOUNCED))
    assert presentation.calls == 1
    assert _outcome(observer, published) == ("presented", None)


@pytest.mark.asyncio
async def test_a_reply_is_not_passed_on_once_the_presenter_is_out_of_time(monkeypatch: Any) -> None:
    _install_fake_openai_models(monkeypatch)
    _hermes(monkeypatch)
    observer = _job()
    _web_turn(observer)
    observer.rows[RUN_ID]["deadline"] = 0.0
    published = _text(await _reply(observer, ANNOUNCED))
    assert published == REFUSAL
    assert _outcome(observer, published) == ("refused", "deadline")


def _raising(*_args: Any) -> Any:
    raise RuntimeError("synthetic")


_UNCLEAR: dict[str, dict[str, Any]] = {
    "no detector": {"trailing_continue_intent": None},
    "no think stripper": {"strip_think_blocks": None},
    "raising detector": {"trailing_continue_intent": _raising},
    "raising think stripper": {"strip_think_blocks": _raising},
    "detector gives 1": {"trailing_continue_intent": lambda _text: 1},
    "raising config": {"config": RuntimeError("synthetic")},
    "config is a list": {"config": []},
    "no agent section": {"config": {}},
    "agent section is null": {"config": {"agent": None}},
    "agent section is a list": {"config": {"agent": ["stall_guards"]}},
    "guard off": {"config": {"agent": {"stall_guards": False}}},
    "guard is null": {"config": {"agent": {"stall_guards": None}}},
    "guard is a text": {"config": {"agent": {"stall_guards": "true"}}},
    "agent.agent_runtime_helpers": {},
    "hermes_cli.config": {},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("unclear", list(_UNCLEAR))
async def test_without_a_clear_yes_from_hermes_the_presenter_gets_the_reply(
    monkeypatch: Any, unclear: str,
) -> None:
    _hermes(monkeypatch, **_UNCLEAR[unclear])
    if unclear in sys.modules:
        monkeypatch.setitem(sys.modules, unclear, None)  # Importing it now fails.
    assert native_web_evidence._hermes_goes_on(ANNOUNCED) is False
    presentation = _Presentation()
    observer = _job(presentation)
    _web_turn(observer)
    published = _text(await _reply(observer, ANNOUNCED))
    assert presentation.calls == 1
    assert _outcome(observer, published) == ("presented", None)


def test_hermes_is_asked_for_its_setting_only_when_it_could_matter(monkeypatch: Any) -> None:
    calls = _hermes(monkeypatch, config={"agent": {"stall_guards": True}})
    assert native_web_evidence._hermes_goes_on(ANSWER) is False
    assert calls == []
    assert native_web_evidence._hermes_goes_on(ANNOUNCED) is True
    assert calls == ["config"]


# --- a reply that was cut off -----------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("api_mode", MODES)
@pytest.mark.parametrize("web_only", [False, True], ids=["taken back", "passed on"])
async def test_a_cut_off_reply_is_refused_also_after_a_job_went_on(
    monkeypatch: Any, api_mode: str, web_only: bool,
) -> None:
    _install_fake_openai_models(monkeypatch)
    _hermes(monkeypatch)
    observer = _job()
    if web_only:
        _web_turn(observer)
    await _reply(observer, ANNOUNCED)
    if api_mode == "codex_responses":
        cut: Any = SimpleNamespace(status="incomplete", output=[])
        published = (await _reply(observer, cut, api_mode=api_mode)).output_text
    else:
        cut = _final_response(ANSWER)
        cut.choices[0].finish_reason = "length"
        published = _text(await _reply(observer, cut))
    assert published == REFUSAL
    assert observer.rows[RUN_ID]["closed"] is True
    assert json.loads(observer.reports[RUN_ID])["reason"] == "final_response"
    # A refusal is never taken back.
    await _reply(observer, ANSWER)
    assert _outcome(observer, published) == ("refused", "final_response")


def _commentary_response() -> Any:
    return SimpleNamespace(status="completed", output=[SimpleNamespace(
        type="message", role="assistant", status="completed", phase="commentary",
        content=[SimpleNamespace(type="output_text", text="Working on it.")],
    )])


@pytest.mark.asyncio
async def test_an_incomplete_reply_requires_a_native_turn_id() -> None:
    observer = _job()
    published = await _reply(
        observer, _commentary_response(), api_mode="codex_responses", turn=None)
    assert published.output_text == REFUSAL
    assert _outcome(observer, REFUSAL) == ("refused", "binding")


@pytest.mark.asyncio
async def test_a_pending_turn_cannot_publish_an_unobserved_terminal_reply(capsys: Any) -> None:
    observer = _job()
    interim = _commentary_response()
    assert await _reply(observer, interim, api_mode="codex_responses") is interim
    assert _outcome(observer, ANSWER) == ("refused", "final_response")
    assert _outcome(observer, ANSWER) == ("refused", "final_response")
    [line] = capsys.readouterr().out.splitlines()
    prefix, body = line.split(" ", 1)
    assert prefix == "[web-evidence]"
    assert json.loads(body) == {
        "category": "refused", "cause": "none", "count": 1, "error_class": "none",
        "phase": "status", "reason": "final_response", "rendered_detail_length": None,
        "selected_source_count": None, "stage": "none",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("turn", [None, "another-turn"])
async def test_only_the_pending_turn_can_supply_its_final_reply(turn: object) -> None:
    observer = _job()
    interim = _commentary_response()
    assert await _reply(observer, interim, api_mode="codex_responses") is interim
    final = _commentary_response()
    final.output[0].phase = "final_answer"
    final.output[0].content[0].text = ANSWER
    requests: list[object] = []
    published = await _reply(
        observer, final, api_mode="codex_responses", turn=turn, requests=requests)
    assert requests == []
    assert published.output_text == REFUSAL
    assert await _reply(observer, final, api_mode="codex_responses") is final
    assert _outcome(observer, ANSWER) == ("no_web", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["final", "tool", "malformed"])
async def test_only_the_pending_turn_can_finish_an_already_admitted_reply(kind: str) -> None:
    observer = _job()

    async def reply(_request: object) -> Any:
        if kind == "tool":
            return SimpleNamespace(status="completed", output=[SimpleNamespace(
                type="function_call", status="completed", call_id="call_1", name="web_search",
                arguments='{"query": "late"}',
            )])
        if kind == "malformed":
            return SimpleNamespace(status="completed", output=[])
        final = _commentary_response()
        final.output[0].phase = "final_answer"
        return final

    # A competing request was admitted before the incomplete reply arrived.
    late = observer.llm_execution(
        request={"model": "test"}, provider="test", base_url="https://example.com",
        model="test", api_mode="codex_responses", turn_id="another-turn", next_call=reply,
    )
    interim = _commentary_response()
    assert await _reply(observer, interim, api_mode="codex_responses") is interim
    published = await late
    assert published.output_text == REFUSAL
    final = _commentary_response()
    final.output[0].phase = "final_answer"
    final.output[0].content[0].text = ANSWER
    assert await _reply(observer, final, api_mode="codex_responses") is final
    assert _outcome(observer, ANSWER) == ("no_web", None)


@pytest.mark.asyncio
async def test_a_pending_turn_cannot_be_taken_over_while_presentation_runs(
    monkeypatch: Any,
) -> None:
    _hermes(monkeypatch)
    _install_fake_openai_models(monkeypatch)
    presentation = _Presentation()
    presentation.started = threading.Event()
    presentation.release = threading.Event()
    observer = _job(presentation)
    _web_turn(observer)
    # Before another turn establishes ownership, an earlier reply starts a presenter call.
    late = asyncio.create_task(_reply(observer, FIRST, turn="another-turn"))
    try:
        assert await asyncio.to_thread(presentation.started.wait, 5)
        interim = _final_response("<think>Fine.</think>")
        assert await _reply(observer, interim) is interim
    finally:
        presentation.release.set()
        published = await late
    assert _text(published) == REFUSAL
    assert RUN_ID not in observer.reports
    published = await _reply(observer, ANSWER)
    assert _outcome(observer, _text(published)) == ("presented", None)


@pytest.mark.asyncio
async def test_an_incomplete_web_reply_cannot_go_past_the_deadline() -> None:
    observer = _job()
    _web_turn(observer)
    observer.rows[RUN_ID]["deadline"] = 0.0
    published = await _reply(observer, _commentary_response(), api_mode="codex_responses")
    assert published.output_text == REFUSAL
    assert _outcome(observer, REFUSAL) == ("refused", "deadline")


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["wrong role", "empty output", "unknown type", "ambiguous phase"])
async def test_malformed_commentary_is_not_passed_through(shape: str) -> None:
    observer = _job()
    malformed = _commentary_response()
    if shape == "wrong role":
        malformed.output[0].role = "user"
    elif shape == "empty output":
        malformed.output = []
    elif shape == "unknown type":
        malformed.output[0].type = "unknown"
    else:
        final = _commentary_response().output[0]
        final.phase = None
        malformed.output.append(final)
    published = await _reply(observer, malformed, api_mode="codex_responses")
    assert published.output_text == REFUSAL
    assert _outcome(observer, REFUSAL) == ("refused", "internal")

@pytest.mark.asyncio
async def test_tool_call_ends_pending_reply_before_hermes_summary() -> None:
    observer = _job()
    await _reply(observer, _commentary_response(), api_mode="codex_responses")
    call = _tool_call_response()
    assert await _reply(observer, call) is call
    assert _outcome(observer, ANSWER) == ("ungrounded", "unobserved")


@pytest.mark.asyncio
async def test_review_cannot_replace_presented_answer(monkeypatch: Any) -> None:
    _install_fake_openai_models(monkeypatch)
    observer = _job(_Presentation())
    await _reply(observer, _commentary_response(), api_mode="codex_responses")
    _web_turn(observer)
    published = _text(await _reply(observer, ANSWER))
    requests: list[object] = []
    await _reply(observer, FIRST, turn="review", requests=requests)
    assert _outcome(observer, published) == ("presented", None)
    assert requests == []

@pytest.mark.asyncio
async def test_review_already_in_flight_cannot_replace_answer(monkeypatch: Any) -> None:
    _install_fake_openai_models(monkeypatch)
    observer = _job(_Presentation())
    _web_turn(observer)
    late = observer.llm_execution(
        request={"model": "test"}, provider="test", base_url="https://example.com",
        model="test", api_mode="chat_completions", turn_id="review",
        next_call=lambda _: _final_response(FIRST),
    )
    published = _text(await _reply(observer, ANSWER))
    assert _text(await late) == REFUSAL
    assert _outcome(observer, published) == ("presented", None)
