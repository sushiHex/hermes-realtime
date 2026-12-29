"""With a project copy configured, one job may use the copy or the web, never both.

Web evidence fixes a job's kind before its first such call runs, and the tool guard's hook
gives the answer. ``Hermes`` below runs a call the way the pinned executors do
(agent/tool_executor.py:582-800, hermes_cli/middleware.py:299-314): middleware first, the
hook inside its ``next_call``, and middleware that raises is passed over. Every test runs
twice, because Hermes asks a hook inline when ``plugins.hook_callback_timeout`` is 0, and
otherwise on another thread with a copy of the context (hermes_cli/plugins.py:5614-5680).
"""

import asyncio
import contextlib
import contextvars
import copy
import itertools
import json
import threading
import time
from types import SimpleNamespace

import pytest

from hermes_realtime.integration import native_web_evidence, project_reading, tool_guard
from hermes_realtime.integration.native_web_evidence import NativeWebEvidence, _RequestBinding
from hermes_realtime.integration.tool_catalog import PROJECT_TOOLS, THIS_PC_TOOL, WEB_TOOLS
from hermes_realtime.integration.tool_guard import ToolGuard
from hermes_realtime.integration.web_evidence_contract import CONTRACT
from scripts import native_run_witness
from tests.test_native_web_evidence import (
    GENERATION,
    _final_response,
    _final_turn,
    _install_fake_openai_models,
    _Presentation,
    _search_result,
    _tool_call_response,
)

RUN, OTHER_RUN = "run_" + "a" * 32, "run_" + "b" * 32
NEUTRAL = {"mcp__vram__vram_status", "this_pc_status", "tool_describe", "tool_search"}
TOOLS = sorted(WEB_TOOLS | PROJECT_TOOLS)
WEB_REFUSED = (
    "Not done: this web call did not run, because this job started with project files. One job "
    "may use project files or the web, never both, so that project text cannot leave in a web "
    "address. That holds until this job ends. The user can ask for this part as a separate job."
)
PROJECT_REFUSED = (
    "Not done: no project file was read, because this job started with the web. One job "
    "may use project files or the web, never both, so that project text cannot leave in a web "
    "address. That holds until this job ends. The user can ask for this part as a separate job."
)
NO_JOB = (
    "Not done: this call could not be tied to one running job, so it may use neither project "
    "files nor the web. The user can ask again as a new job."
)
LINE = '[hermes-tool-guard] {"category":"blocked","kind":"%s","version":1}'
session = contextvars.ContextVar("session", default="")


def refusal_of(tool):
    return WEB_REFUSED if tool in WEB_TOOLS else PROJECT_REFUSED


def guard_lines(capsys):
    return [line for line in capsys.readouterr().out.splitlines() if "tool-guard" in line]


def in_thread(context, function):
    """Run ``function`` on its own thread in ``context`` and give back what it returned."""
    answer = []
    thread = threading.Thread(target=lambda: answer.append(context.run(function)))
    thread.start()
    thread.join(20)
    return answer[0]


class Hermes:
    """One gateway: an observer, a guard, its live runs and the tool bodies that ran."""

    inline = False

    def __init__(self, *, one_kind=True):
        self.observer = NativeWebEvidence(_Presentation(), generation=GENERATION, one_kind=one_kind)
        self.guard = ToolGuard(lambda: False, project_copy=True, this_pc=True)
        self.observer.adapter = SimpleNamespace(_active_run_tasks={})
        self.observer._get_session_key = session.get
        self.ran, self.asked, self.ids = [], [], itertools.count()

    def start(self, run=RUN):
        task = asyncio.create_task(asyncio.sleep(60))
        self.observer.adapter._active_run_tasks[run] = task
        binding = _RequestBinding(
            CONTRACT, GENERATION, "Summarize the report.", time.monotonic() + 120)
        row = self.observer._accepted_row(binding, run, False)
        assert row is not None
        return row

    def call(self, tool, *, run=RUN, args=None, body=lambda _: _search_result(), **identity):
        call = {
            "task_id": run, "session_id": run, "turn_id": "turn", "api_request_id": "request",
            "tool_call_id": f"call_{next(self.ids)}",
        } | identity
        began = []

        def next_call(given):
            began.append(tool)

            def ask():
                return self.guard.check(tool_name=tool, args=given, **call)

            block = ask() if self.inline else in_thread(contextvars.copy_context(), ask)
            self.asked.append(tool)
            if block is not None:
                assert set(block) == {"action", "message"} and block["action"] == "block"
                return json.dumps({"error": block["message"]})
            self.ran.append((run, tool))
            return body(given)

        def execute():
            session.set(run)
            try:
                return self.observer.tool_execution(
                    tool_name=tool, args=args or {}, next_call=next_call, **call)
            except Exception:
                if began:
                    raise
                return next_call(args or {})

        return contextvars.copy_context().run(execute)

    def answer(self, tool, **options):
        """The refusal a call came back with, or None when its body ran."""
        ran, asked = len(self.ran), len(self.asked)
        value = json.loads(self.call(tool, **options))
        # A refusal comes from the hook too. When middleware answers by itself, Hermes keeps the
        # arguments the guard cleaned and adds files it finds beside them to that answer.
        assert len(self.asked) == asked + 1
        if len(self.ran) > ran:
            return None
        assert set(value) == {"error"}
        return value["error"]

    async def reply(self, response, *, turn="turn"):
        """One model request of ``turn`` that brings back ``response``."""
        def request():
            session.set(RUN)
            return self.observer.llm_execution(
                request={"model": "test"}, api_mode="chat_completions", turn_id=turn,
                next_call=lambda _: response)

        return await asyncio.to_thread(contextvars.copy_context().run, request)


@pytest.fixture(autouse=True, params=[True, False], ids=["inline", "hook thread"])
def how_hermes_asks_its_hook(request, monkeypatch):
    monkeypatch.setattr(Hermes, "inline", request.param)


@pytest.mark.asyncio
@pytest.mark.parametrize("second", TOOLS)
@pytest.mark.parametrize("first", TOOLS)
async def test_the_first_kind_holds_for_the_rest_of_the_job(first, second):
    hermes = Hermes()
    row = hermes.start()
    same = (first in WEB_TOOLS) is (second in WEB_TOOLS)
    assert row["kind"] is None
    assert hermes.answer(first) is None
    for _ in range(3):
        assert hermes.answer(second) == (None if same else refusal_of(second))
        assert hermes.answer(first) is None
    assert {tool for _, tool in hermes.ran} == ({first, second} if same else {first})


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["web_search", "project_read"])
async def test_the_kind_is_fixed_before_the_call_and_stays_when_it_fails(first):
    hermes = Hermes()
    row = hermes.start()
    seen = []

    def body(_):
        seen.append(row["kind"])
        raise OSError("synthetic tool failure")

    with pytest.raises(OSError, match="synthetic tool failure"):
        hermes.call(first, body=body)
    assert seen == ["web" if first in WEB_TOOLS else "project"]
    other = "project_read" if first == "web_search" else "web_search"
    assert hermes.answer(other) == refusal_of(other)


class SlowRow(dict):
    """Widen the gap between reading a job's kind and fixing it."""

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if key == "kind":
            time.sleep(0.02)
        return value


@pytest.mark.asyncio
@pytest.mark.parametrize("order", [
    ("web_search", "project_read"), ("project_read", "web_search"),
    ("web_search", "web_extract", "project_list", "project_read"),
    ("project_read", "project_search", "web_extract", "web_search"),
])
async def test_opposite_first_calls_at_the_same_time_run_only_one_kind(order):
    hermes = Hermes()
    hermes.start()
    hermes.observer.rows[RUN] = SlowRow(hermes.observer.rows[RUN])
    ready, answers = threading.Barrier(len(order)), {}

    def call(tool):
        ready.wait(20)
        answers[tool] = json.loads(hermes.call(tool))

    threads = [threading.Thread(target=call, args=(tool,)) for tool in order]
    for thread in threads:
        thread.start()
    for thread in threads:
        await asyncio.to_thread(thread.join, 20)
    ran = {tool for _, tool in hermes.ran}
    kind = WEB_TOOLS if ran & WEB_TOOLS else PROJECT_TOOLS
    assert ran == set(order) & kind
    for tool in set(order) - kind:
        assert answers[tool] == {"error": refusal_of(tool)}


@pytest.mark.asyncio
async def test_two_jobs_at_the_same_time_each_keep_their_own_kind():
    hermes = Hermes()
    rows = {RUN: hermes.start(RUN), OTHER_RUN: hermes.start(OTHER_RUN)}
    plan = {RUN: ("project_read", "web_search"), OTHER_RUN: ("web_search", "project_read")}
    both_inside, answers = threading.Barrier(2), {RUN: [], OTHER_RUN: []}

    def body(_):
        both_inside.wait(20)
        return _search_result()

    def job(run):
        own, other = plan[run]
        for _ in range(5):
            answers[run].append(hermes.call(own, run=run, body=body))
            answers[run].append(json.loads(hermes.call(other, run=run)))

    await asyncio.gather(*(asyncio.to_thread(job, run) for run in plan))
    for run, (own, other) in plan.items():
        assert answers[run] == [_search_result(), {"error": refusal_of(other)}] * 5
        assert {tool for ran, tool in hermes.ran if ran == run} == {own}
    assert [rows[run]["kind"] for run in plan] == ["project", "web"]
    assert not any(row["invalid"] for row in rows.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("lost", [
    "no row", "malformed row", "no session key", "raising key", "not a run", "task gone",
    "task done", "other task", "stopped", "closed row", "closed observer",
])
async def test_a_call_that_is_not_tied_to_one_running_job_does_not_run(tool, lost):
    hermes = Hermes()
    row = hermes.start()
    observer, tasks = hermes.observer, hermes.observer.adapter._active_run_tasks
    if lost == "no row":
        observer.rows.clear()
    elif lost == "malformed row":
        observer.rows[RUN] = {"native_task": row["native_task"], "cancelled": 0, "closed": 0}
    elif lost == "no session key":
        observer._get_session_key = None
    elif lost == "raising key":
        observer._get_session_key = lambda: 1 // 0
    elif lost == "not a run":
        observer._get_session_key = lambda: "agent:main"
    elif lost == "task gone":
        tasks.clear()
    elif lost == "task done":
        row["native_task"].cancel()
        await asyncio.gather(row["native_task"], return_exceptions=True)
    elif lost == "other task":
        tasks[RUN] = asyncio.create_task(asyncio.sleep(60))
    elif lost in ("stopped", "closed row"):
        row["cancelled" if lost == "stopped" else "closed"] = True
    else:
        observer.close()
    assert hermes.answer(tool) == NO_JOB
    assert hermes.ran == []


@pytest.mark.asyncio
async def test_a_thread_that_outlives_its_project_job_cannot_reach_the_web():
    hermes = Hermes()
    row = hermes.start()
    assert hermes.answer("project_read") is None
    left_over = contextvars.copy_context()
    row["native_task"].cancel()
    await asyncio.gather(row["native_task"], return_exceptions=True)
    assert in_thread(left_over, lambda: hermes.answer("web_search")) == NO_JOB
    assert hermes.ran == [(RUN, "project_read")]


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["web_search", "project_read"])
async def test_a_neutral_tool_never_decides_the_kind(first):
    hermes = Hermes()
    row = hermes.start()
    for tool in sorted(NEUTRAL):
        assert hermes.answer(tool) is None
    assert row["kind"] is None
    assert hermes.answer(first) is None
    for tool in sorted(NEUTRAL):
        assert hermes.answer(tool) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("order", "outcome"), [
    (("project_read", "web_search"), "no_web"),
    (("web_search", "project_read"), "mixed_ungrounded"),
])
async def test_the_worker_answers_in_its_own_words_after_a_refusal(order, outcome):
    hermes = Hermes()
    row = hermes.start()
    assert [hermes.answer(tool) for tool in order] == [None, refusal_of(order[1])]
    assert (row["web_seen"], row["invalid"]) == (outcome == "mixed_ungrounded", False)
    native = SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="stop",
        message=SimpleNamespace(content="Half done.", refusal=None, tool_calls=None),
    )])

    def finish():
        session.set(RUN)
        return _final_turn(hermes.observer, native)

    assert await asyncio.to_thread(contextvars.copy_context().run, finish) is native
    assert hermes.observer.presentation.calls == 0
    report = json.loads(hermes.observer.reports[RUN])
    assert (report["disposition"], report["reason"]) == (outcome, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("asked", ["nobody", "another turn", "no turn", "after the end"])
async def test_a_call_after_the_answer_does_not_run_unless_its_own_turn_went_on(
    tool, asked, monkeypatch,
):
    _install_fake_openai_models(monkeypatch)
    hermes = Hermes()
    hermes.start()
    await hermes.reply(_final_response("Done."))
    if asked == "after the end":
        # The native task is still live when the host reads the end.
        assert hermes.observer._finish_report(RUN, "completed", "Done.") is not None
    if asked != "nobody":
        turn = {"another turn": "review", "no turn": None}.get(asked, "turn")
        await hermes.reply(_tool_call_response(), turn=turn)
    assert hermes.answer(tool) == NO_JOB
    assert hermes.ran == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "second"), [
    ("project_read", "web_search"), ("web_search", "project_read"),
])
async def test_a_job_that_went_on_keeps_its_kind(first, second):
    hermes = Hermes()
    row = hermes.start()
    assert hermes.answer(first) is None
    assert hermes.answer("this_pc_status") is None
    await hermes.reply(_final_response("I will look further."))
    await hermes.reply(_tool_call_response())
    assert [hermes.answer(tool) for tool in (first, second)] == [None, refusal_of(second)]
    assert row["invalid"] is False


@pytest.mark.asyncio
async def test_without_a_copy_both_kinds_run_and_need_no_job():
    hermes = Hermes(one_kind=False)
    hermes.guard = ToolGuard(lambda: False)
    hermes.start()
    assert hermes.answer("web_search") is None
    assert hermes.answer("web_extract", run="agent:main") is None
    row = hermes.observer.rows[RUN]
    assert row["kind"] is None and row["web_seen"] is True


@pytest.mark.asyncio
async def test_middleware_that_fails_before_the_call_leaves_no_decision_to_run_on(monkeypatch):
    hermes = Hermes()
    hermes.start()
    monkeypatch.setattr(hermes.observer, "_kind_refusal", lambda _: 1 // 0)
    for tool in TOOLS:
        assert hermes.answer(tool) == NO_JOB
    assert hermes.ran == []


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", TOOLS)
async def test_a_lost_job_is_refused_also_when_nothing_can_be_printed(monkeypatch, tool):
    hermes = Hermes()
    hermes.start()["cancelled"] = True
    monkeypatch.setattr(
        native_web_evidence, "print", lambda *_, **__: 1 // 0, raising=False)
    assert hermes.answer(tool) == NO_JOB
    assert hermes.ran == []


SEARCH, FUNCTION = {"type": "web_search"}, {"type": "function", "name": "web_extract"}


def sent(observer, request, run=RUN):
    """What the model is sent. Hermes sends the original when middleware fails before the call."""
    requests = []
    message = SimpleNamespace(content="Answer.", refusal=None, tool_calls=None)
    answer = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])

    def turn():
        session.set(run)
        try:
            observer.llm_execution(
                request=request, api_mode="chat_completions",
                next_call=lambda given: requests.append(given) or answer)
        except Exception:
            if not requests:
                requests.append(request)
        return requests

    [given] = in_thread(contextvars.copy_context(), turn)
    return given


@pytest.mark.asyncio
@pytest.mark.parametrize("printing", [True, False], ids=["", "cannot print"])
@pytest.mark.parametrize("state", [
    "no session", "no job", "running", "lost", "other route", "another turn",
])
async def test_the_model_is_never_offered_a_tool_its_provider_runs(monkeypatch, state, printing):
    hermes = Hermes()
    if state not in {"no session", "no job"}:
        hermes.start()
    if state == "another turn":
        await hermes.reply(_final_response("Done."))
        monkeypatch.setattr(hermes.observer, "_refusal_response", lambda _: 1 // 0)
    if state == "lost":
        _install_fake_openai_models(monkeypatch)
        hermes.observer.adapter._active_run_tasks.clear()
    if state == "other route":
        monkeypatch.setattr(hermes.observer.presentation, "validate_route", lambda _: 1 // 0)
    if not printing:
        monkeypatch.setattr(
            native_web_evidence, "print", lambda *_, **__: 1 // 0, raising=False)
    request = {"model": "test", "tools": [SEARCH, FUNCTION, {"type": "code_interpreter"}]}
    before = copy.deepcopy(request)
    given = sent(hermes.observer, request, "" if state == "no session" else RUN)
    assert given == {"model": "test", "tools": [FUNCTION]}
    assert request == before


def test_tools_that_cannot_be_read_are_not_offered_at_all():
    observer = Hermes().observer
    for tools in ((SEARCH, FUNCTION), SEARCH, "web_search", None, [], [SEARCH], [
            None, "function", ["function"], {}, {"type": None}, {"type": Unequal("function")}]):
        assert sent(observer, {"model": "test", "tools": tools}) == {"model": "test"}
    assert sent(observer, {"model": "test"}) == {"model": "test"}
    assert sent(observer, ["tools", SEARCH]) == {}


def test_without_a_copy_the_request_is_left_alone():
    request = {"model": "test", "tools": [SEARCH, FUNCTION]}
    assert sent(Hermes(one_kind=False).observer, request) is request


IDENTITY = {
    "task_id": RUN, "session_id": RUN, "turn_id": "turn", "api_request_id": "request",
    "tool_call_id": "call_1",
}


def hook(tool, **call):
    block = ToolGuard(lambda: False, project_copy=True).check(tool_name=tool, args={}, **call)
    return None if block is None else block["message"]


@pytest.mark.parametrize("tool", TOOLS)
def test_a_decision_answers_only_the_call_it_was_made_for(tool):
    call = IDENTITY | {"tool_name": tool}
    assert hook(tool, **IDENTITY) == NO_JOB
    with tool_guard.decided(call, None):
        assert hook(tool, **IDENTITY) is None
        for name in IDENTITY:
            assert hook(tool, **IDENTITY | {name: "another"}) == NO_JOB
            assert hook(tool, **{key: IDENTITY[key] for key in IDENTITY if key != name}) == NO_JOB
        for other in set(TOOLS) - {tool}:
            assert hook(other, **IDENTITY) == NO_JOB
    # Nothing is left for a later call, not even one that names itself the same.
    assert hook(tool, **IDENTITY) == NO_JOB
    with pytest.raises(OSError), tool_guard.decided(call, None):
        raise OSError
    assert hook(tool, **IDENTITY) == NO_JOB


@pytest.mark.parametrize("error", [None, OSError], ids=["returned", "raised"])
@pytest.mark.parametrize(("refusal", "answer"), [
    (None, None), ("web_after_project", WEB_REFUSED),
], ids=["allowed", "refused"])
def test_a_decision_ends_with_its_call_in_every_copy_of_the_context(refusal, answer, error):
    def ask():
        return in_thread(copied, lambda: hook("web_search", **IDENTITY))

    call = IDENTITY | {"tool_name": "web_search"}
    with contextlib.suppress(OSError), tool_guard.decided(call, refusal):
        copied = contextvars.copy_context()
        assert ask() == answer
        if error is not None:
            raise error
    assert ask() == NO_JOB


@pytest.mark.parametrize("tool", TOOLS)
def test_a_call_without_a_running_job_leaves_one_line_with_only_its_kind(capsys, tool):
    with tool_guard.decided(IDENTITY | {"tool_name": tool}, None):
        assert hook(tool, **IDENTITY) is None
    assert guard_lines(capsys) == []
    assert hook(tool, **IDENTITY) == NO_JOB
    assert guard_lines(capsys) == [LINE % "untied"]


def test_a_refusal_of_an_unknown_kind_still_blocks_and_is_not_repeated(capsys):
    # Hermes runs the call when a hook raises.
    with tool_guard.decided(IDENTITY | {"tool_name": "web_search"}, "synthetic-private"):
        assert hook("web_search", **IDENTITY) == NO_JOB
    assert guard_lines(capsys) == [LINE % "untied"]


def test_a_refusal_stands_when_its_line_cannot_be_written():
    # Hermes runs the call when a hook raises.
    broken = SimpleNamespace(write=lambda _: 1 // 0, flush=lambda: 1 // 0)
    call = IDENTITY | {"tool_name": "web_search"}
    with contextlib.redirect_stdout(broken):
        with tool_guard.decided(call, "web_after_project"):
            refused = hook("web_search", **IDENTITY)
        untied = hook("web_search", **IDENTITY)
    assert (refused, untied) == (WEB_REFUSED, NO_JOB)


class Unequal(str):
    def __eq__(self, _):
        raise RuntimeError("only an exact str may be compared")

    __hash__ = str.__hash__


@pytest.mark.parametrize("identity", ["", None, 1, ["call_1"], Unequal("call_1")])
def test_a_call_without_a_usable_identity_is_refused(identity):
    # Hermes runs the call when a hook raises, so the hook may not raise here either.
    call = IDENTITY | {"tool_call_id": identity}
    with tool_guard.decided(call | {"tool_name": "web_search"}, None):
        assert hook("web_search", **call) == NO_JOB
    with tool_guard.decided(IDENTITY | {"tool_name": "web_search"}, None):
        assert hook("web_search", **call) == NO_JOB


@pytest.mark.asyncio
async def test_a_call_made_inside_a_running_call_needs_its_own_decision():
    hermes = Hermes()
    hermes.start()
    inner = []

    def body(_):
        inner.append(hook("project_read", **IDENTITY | {"tool_call_id": "call_inner"}))
        inner.append(hook("project_read", **IDENTITY | {"tool_call_id": ""}))
        return "{}"

    assert hermes.answer("project_read", body=body) is None
    assert inner == [NO_JOB, NO_JOB]


@pytest.mark.asyncio
@pytest.mark.parametrize(("order", "kind"), [
    (("project_read", "web_extract"), "web_after_project"),
    (("web_search", "project_read"), "project_after_web"),
])
async def test_a_refusal_carries_nothing_from_the_request_the_project_or_the_disk(
    capsys, order, kind, tmp_path
):
    (tmp_path / "AGENTS.md").write_text("private-disk", encoding="utf-8")
    given = {
        "urls": ["https://example.invalid/private-request"], "file": "private-request",
        "path": str(tmp_path / "notes.md"),
    }
    hermes = Hermes()
    hermes.start()
    assert hermes.answer(order[0], body=lambda _: '{"text": "private-project"}') is None
    raw = hermes.call(order[1], args=given)
    assert json.loads(raw) == {"error": refusal_of(order[1])}
    assert "private" not in raw and tmp_path.name not in raw
    assert guard_lines(capsys) == [LINE % kind]


@pytest.mark.parametrize("text", [WEB_REFUSED, PROJECT_REFUSED, NO_JOB])
def test_every_refusal_says_what_was_not_done_and_what_the_user_can_ask(text):
    assert text.startswith("Not done: ") and "The user can ask" in text


def test_every_allowed_tool_has_a_kind_and_the_run_witness_knows_it():
    names = WEB_TOOLS | PROJECT_TOOLS | NEUTRAL
    guards = {on: ToolGuard(lambda: False, project_copy=on, this_pc=on) for on in (False, True)}
    # The hook refuses an undecided web or project call, so ask what keeps its arguments.
    kept = {
        on: {name for name in names | {"write_file"}
             if guard.strip(tool_name=name, args={"x": 1}) == {"args": {"x": 1}}}
        for on, guard in guards.items()
    }
    assert kept == {True: names, False: names - PROJECT_TOOLS - {THIS_PC_TOOL}}
    assert names == native_run_witness.KNOWN
    assert {name for name, *_ in project_reading._TOOLS} == PROJECT_TOOLS


@pytest.mark.parametrize(("settings", "configured"), [
    ({}, False), ({"project_snapshot": None}, True), ({"project_snapshot": False}, True),
    ({"project_snapshot": {}}, True),
])
def test_any_project_setting_turns_the_rule_on_in_both_places(monkeypatch, settings, configured):
    observers, guards = [], []
    presentation = SimpleNamespace(config={})
    monkeypatch.setattr(native_web_evidence, "Presentation", lambda _: presentation)
    monkeypatch.setattr(NativeWebEvidence, "register", lambda self, _: observers.append(self))
    settings = settings | {"web_evidence": True, "presentation": {}, "read_only_tools": True}
    context = SimpleNamespace(
        get_config=lambda key, default=None: settings.get(key, default),
        on_unload=lambda _: None,
        register_hook=lambda _, check: guards.append(check.__self__),
        register_middleware=lambda _, strip: guards.append(strip.__self__),
    )
    native_web_evidence.register_web_evidence(context)
    tool_guard.register_tool_guard(context, lambda: False)
    assert [observer.one_kind for observer in observers] == [configured]
    assert [guard.project_copy for guard in guards] == [configured] * 2
