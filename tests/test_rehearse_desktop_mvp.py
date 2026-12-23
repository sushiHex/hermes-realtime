from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_realtime.providers.moonshine import _NativeMoonshineBackend
from tests.support.ollama_metadata import supported_ollama_metadata

pytestmark = pytest.mark.usefixtures("deny_uninjected_ollama_metadata")

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "rehearse_desktop_mvp.py"
sys.path.insert(0, str(_PATH.parent))
rehearsal = importlib.import_module("rehearse_desktop_mvp")

_TERMINAL = [{"type": "function", "function": {"name": "terminal", "parameters": {}}}]
_MEMORY = [{"type": "function", "function": {"name": "memory", "parameters": {}}}]


def _body(objective: object, *, tools: object = _TERMINAL, after: list[object] | None = None):
    return {
        "messages": [
            {"role": "system", "content": "about 99 seconds, until you are stopped"},
            {"role": "user", "content": objective},
            *(after or []),
        ],
        "tools": tools,
    }


@pytest.mark.parametrize(
    ("objective", "expected"),
    [
        ("Reply with one sentence confirming the rehearsal delegation.", ("text", "")),
        ("Wait about 60 seconds, then reply with one sentence.", ("timed", "60")),
        (
            "Keep working on the rehearsal restart task until you are stopped.",
            ("endless", "restart"),
        ),
        (
            "Without using tools, think carefully for several minutes before replying.",
            ("endless", "other"),
        ),
        (
            "run exactly this command: chmod 777 C:/tmp/hermes-approval-probe-ab12. If ...",
            ("tool", "chmod 777 C:/tmp/hermes-approval-probe-ab12"),
        ),
    ],
)
def test_the_stand_in_routes_dispatched_work_by_its_objective(objective, expected) -> None:
    assert rehearsal.route(_body(objective)) == expected


def test_the_stand_in_reads_text_parts_of_the_last_user_turn() -> None:
    parts = [{"type": "text", "text": "Wait about 7 seconds"}, {"type": "image_url"}]
    assert rehearsal.route(_body(parts)) == ("timed", "7")


def test_work_without_the_terminal_tool_is_never_held() -> None:
    # A review or summary quotes the conversation, task commands included; it must end at
    # once, or a running review would keep a deletion pending for ever.
    body = _body("rehearsal restart task until you are stopped", tools=_MEMORY)
    assert rehearsal.route(body) == ("text", "")
    assert rehearsal.route(_body("about 60 seconds", tools=None)) == ("text", "")


def test_a_tool_result_ends_the_run() -> None:
    tool_turn = [
        {"role": "assistant", "content": None, "tool_calls": []},
        {"role": "tool", "content": "denied"},
    ]
    assert rehearsal.route(_body("chmod 777 /x", after=tool_turn)) == ("text", "")


def test_a_malformed_request_gets_a_sentence() -> None:
    for body in (None, {}, {"messages": []}, {"messages": "x"}, {"messages": [{"role": "x"}]}):
        assert rehearsal.route(body) == ("text", "")


def test_markers_are_kept_by_name_and_rendered_from_their_values() -> None:
    lines = [
        '[voice-tail] {"version": 1, "restored": 3}',
        "plain output",
        '[voice-tail] not json {',
        '[voice-tail] {not json}',
        '[Bad-Name] {"x":1}',
        '[some-upstream-tool] {"x":1}',
        '[hermes-restart-settlement] {"stopped":1}',
        '[voice-archive-send] {"path":"C:/Users/user/home"}',
        '[voice-archive-send] {"note":"two words"}',
        '[voice-archive-send] {"Bad Key":1}',
        "[voice-review] {" + '"x":"' + "a" * 600 + '"}',
        # Every value a category, but past the line bound: still dropped.
        "[voice-tail] {" + ",".join(f'"k{index}":{index}' for index in range(80)) + "}",
        '  [voice-tail] {"x":1}',
        '[real-hermes-gate] {"category":"health","components":{"hermes-identity":'
        '{"refusal":"modified"}},"log":{"aiohttp.client":{"WARNING":1}},"version":1}',
    ]

    found, dropped = rehearsal.markers(lines)

    assert found == [
        '[voice-tail] {"restored":3,"version":1}',
        '[hermes-restart-settlement] {"stopped":1}',
        '[real-hermes-gate] {"category":"health","components":{"hermes-identity":'
        '{"refusal":"modified"}},"log":{"aiohttp.client":{"WARNING":1}},"version":1}',
    ]
    # Unknown names, text-bearing values and malformed bodies are counted, never recorded.
    assert dropped == 7
    assert "Users" not in json.dumps(found)


def test_the_interrupt_step_keeps_the_speech_stop_marker() -> None:
    found, dropped = rehearsal.markers(
        ['[speech-stop] {"faded":true,"mode":"word","outcome":"gap","tail_ms":130}']
    )

    assert found == ['[speech-stop] {"faded":true,"mode":"word","outcome":"gap","tail_ms":130}']
    assert dropped == 0


def test_a_binding_speech_settlement_failure_is_kept() -> None:
    line = '[binding-speech] {"cause":"resisted","version":1}'
    found, dropped = rehearsal.markers([line])

    assert found == [line]
    assert dropped == 0


def test_both_sides_of_a_refused_bridge_hello_are_kept() -> None:
    # The companion marks a refused hello; the host marks a refused welcome.
    lines = [
        '[hermes-bridge-hello] {"refusal":"proof","version":1}',
        '[hermes-bridge-welcome] {"refusal":"acceptance","version":1}',
    ]
    found, dropped = rehearsal.markers(lines)

    assert found == lines
    assert dropped == 0


def test_the_context_checks_keep_the_ollama_prompt_marker() -> None:
    line = (
        '[ollama-prompt] {"messages":9,"num_ctx":16384,"prompt_bytes":812,'
        '"prompt_chars":800,"prompt_eval_count":231,"version":1}'
    )
    found, dropped = rehearsal.markers([line])

    assert found == [line]
    assert dropped == 0


def test_rehearsal_keeps_the_bounded_output_style_acknowledgment() -> None:
    marker = '[output-style] {"accepted":true,"version":1}'
    assert rehearsal.markers([marker]) == ([marker], 0)


def test_rehearsal_records_actual_reference_kinds_without_prompt_text() -> None:
    from hermes_realtime.conversation.context import ActiveTaskSummary, ConversationMessage
    from hermes_realtime.conversation.streaming import (
        ConversationInferenceRequest,
        ConversationPromptUpdate,
    )
    from hermes_realtime.conversation.turn import ForegroundTurn
    from hermes_realtime.memory import BuiltinMemorySnapshot
    from hermes_realtime.providers.ollama import OllamaStreamingInference

    request = ConversationInferenceRequest(
        revision=1, messages=(ConversationMessage("user", "Synthetic question."),),
        active_tasks=(ActiveTaskSummary("task_1", "Synthetic objective."),),
        memory=BuiltinMemorySnapshot(memory="Synthetic memory.", user="Synthetic user."),
        updates=(ConversationPromptUpdate(sequence=1, task_id="task_2", status="completed",
                                          text="Synthetic result."),),
    )
    messages = OllamaStreamingInference._messages(
        ForegroundTurn(request), output_style="learning",
    )
    observed = rehearsal.prompt_observation(messages, "hoopoe")
    assert observed["reference_kinds"] == ["memory", "updates"]
    assert observed["output_style"] == "learning"
    assert "Synthetic" not in json.dumps(observed)
    sections = json.loads(messages[0]["content"].split("\n\nReference data:\n", 1)[1])
    del sections["updates"]
    header = messages[0]["content"].split("\n\nReference data:\n", 1)[0]
    messages[0]["content"] = header + "\n\nReference data:\n" + json.dumps(sections)
    assert rehearsal.prompt_observation(messages, "hoopoe")["reference_kinds"] == [
        "memory",
    ]
    marker = "[rehearsal-prompt] " + json.dumps(observed, separators=(",", ":"), sort_keys=True)
    assert rehearsal.markers([marker]) == ([marker], 0)


def test_the_prompt_observation_counts_only_user_rows_that_state_the_fact() -> None:
    messages = [
        {"role": "system", "content": "memory mentions the Hoopoe"},
        {"role": "user", "content": "My favorite bird is the HOOPOE."},
        {"role": "assistant", "content": "Hoopoe, noted."},
        {"role": "user", "content": "What is my favorite bird?"},
    ]

    observed = rehearsal.prompt_observation(messages, "hoopoe")

    assert observed == {
        "output_style": "unavailable", "reference_kinds": [],
        "chars": sum(len(message["content"]) for message in messages),
        "fact_rows": 1,
        "messages": 4,
        "rows": 3,
        "version": 1,
    }
    assert rehearsal.prompt_observation(messages[2:], "hoopoe")["fact_rows"] == 0
    found, dropped = rehearsal.markers(
        ["[rehearsal-prompt] " + json.dumps(observed, separators=(",", ":"), sort_keys=True)]
    )
    assert (len(found), dropped) == (1, 0)


def test_recall_trials_count_replies_that_name_the_fact_and_errors_apart() -> None:
    replies = iter(["The Hoopoe.", "A robin.", "hoopoe"])
    sent: list[object] = []

    def send(messages: list[dict[str, str]]) -> str:
        sent.append(messages)
        reply = next(replies, None)
        if reply is None:
            raise OSError("refused")
        return reply

    prompt = [{"role": "user", "content": "What is my favorite bird?"}]
    result = rehearsal.recall_trials(prompt, "hoopoe", 4, send)

    assert result == {"errors": 1, "hits": 2, "trials": 4, "version": 1}
    assert sent == [prompt] * 4
    found, dropped = rehearsal.markers(
        ["[rehearsal-recall] " + json.dumps(result, separators=(",", ":"), sort_keys=True)]
    )
    assert (len(found), dropped) == (1, 0)


def test_the_host_child_observes_exactly_the_prompt_the_adapter_sends(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import asyncio
    from collections import deque
    from urllib.request import Request

    from hermes_realtime.conversation import ConversationContextSnapshot, ConversationMessage
    from hermes_realtime.providers.ollama import OllamaStreamingInference

    # Restored by monkeypatch however the test ends.
    monkeypatch.setattr(OllamaStreamingInference, "_messages", OllamaStreamingInference._messages)
    monkeypatch.setattr(OllamaStreamingInference, "stream", OllamaStreamingInference.stream)
    monkeypatch.setenv("HERMES_REHEARSAL_PHRASE", "hoopoe")
    monkeypatch.setenv("HERMES_REHEARSAL_RECALL_TRIALS", "0")
    rehearsal._observe_prompts()

    class Response:
        def __init__(self) -> None:
            payloads = [{"message": {"content": "Hoopoe. More."}, "done": True}]
            self.lines = deque(json.dumps(payload).encode() + b"\n" for payload in payloads)
            self.closed = False

        def readline(self, limit: int = -1, /) -> bytes:
            return self.lines.popleft() if self.lines else b""

        def close(self) -> None:
            self.closed = True

    responses: list[Response] = []
    bodies: list[dict[str, object]] = []

    def open_request(request: Request, timeout: float) -> Response:
        bodies.append(json.loads(request.data))  # type: ignore[arg-type]
        responses.append(Response())
        return responses[-1]

    adapter = OllamaStreamingInference(metadata_client=supported_ollama_metadata("m"),
        base_url="http://127.0.0.1:11434", model="m", open_request=open_request
    )
    snapshot = ConversationContextSnapshot(
        revision=1,
        messages=(
            ConversationMessage("user", "My favorite bird is the hoopoe."),
            ConversationMessage("user", rehearsal._BIRD_QUESTION),
        ),
        active_tasks=(),
    )

    async def first_segment_then_close() -> str:
        stream = adapter.stream(snapshot, turn_id="turn_1")
        segment = await anext(stream)
        await stream.aclose()  # type: ignore[attr-defined]
        # Closing the observed stream closes the adapter's response at once, as without the
        # wrapper; not later, when the event loop finalizes abandoned generators.
        assert responses[0].closed
        return segment

    assert asyncio.run(first_segment_then_close()) == "Hoopoe."
    observed = [
        json.loads(line.removeprefix("[rehearsal-prompt] "))
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[rehearsal-prompt] ")
    ]
    assert observed == [
        rehearsal.prompt_observation(bodies[0]["messages"], "hoopoe")  # type: ignore[arg-type]
    ]
    assert observed[0]["fact_rows"] == 1


@pytest.mark.parametrize("available", [False, True])
def test_prompt_observer_preserves_renderer_options(
    available, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Mutation: drop or override capability/style while observing the renderer."""
    from hermes_realtime.conversation.context import ConversationMessage
    from hermes_realtime.conversation.streaming import ConversationInferenceRequest
    from hermes_realtime.conversation.turn import ForegroundTurn
    from hermes_realtime.providers.ollama import OllamaStreamingInference

    snapshot = ForegroundTurn(ConversationInferenceRequest(
        revision=1, active_tasks=(),
        messages=(ConversationMessage("user", "My favorite bird is the hoopoe."),),
    ))
    options = {"output_style": "learning", "task_status_available": available}
    expected = OllamaStreamingInference._messages(snapshot, **options)
    monkeypatch.setattr(OllamaStreamingInference, "_messages", OllamaStreamingInference._messages)
    monkeypatch.setattr(OllamaStreamingInference, "stream", OllamaStreamingInference.stream)
    monkeypatch.setenv("HERMES_REHEARSAL_PHRASE", "hoopoe")
    monkeypatch.setenv("HERMES_REHEARSAL_RECALL_TRIALS", "0")
    rehearsal._observe_prompts()

    assert OllamaStreamingInference._messages(snapshot, **options) == expected
    observed = [json.loads(line.removeprefix("[rehearsal-prompt] "))
                for line in capsys.readouterr().out.splitlines()
                if line.startswith("[rehearsal-prompt] ")]
    assert observed == [rehearsal.prompt_observation(expected, "hoopoe")]


def test_prompt_observer_preserves_renderer_argument_refusal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Mutation: coerce a non-boolean capability instead of forwarding it unchanged."""
    from hermes_realtime.conversation.context import ConversationContextSnapshot
    from hermes_realtime.conversation.turn import ForegroundTurn
    from hermes_realtime.providers.ollama import OllamaStreamingInference

    monkeypatch.setattr(OllamaStreamingInference, "_messages", OllamaStreamingInference._messages)
    monkeypatch.setattr(OllamaStreamingInference, "stream", OllamaStreamingInference.stream)
    monkeypatch.setenv("HERMES_REHEARSAL_PHRASE", "hoopoe")
    rehearsal._observe_prompts()

    with pytest.raises(TypeError, match="exact boolean"):
        OllamaStreamingInference._messages(
            ForegroundTurn(
                ConversationContextSnapshot(revision=1, messages=(), active_tasks=()),
            ),
            task_status_available=1,
        )
    assert capsys.readouterr().out == (
        '[status-policy-refusal] {"count":1,"category":"invalid_availability"}\n'
    )


def test_recall_trials_resend_only_the_questions_exact_prompt_after_its_reply(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import asyncio
    import io
    from collections import deque
    from urllib.request import Request

    from hermes_realtime.conversation import ConversationContextSnapshot, ConversationMessage
    from hermes_realtime.providers.ollama import OllamaStreamingInference

    monkeypatch.setattr(OllamaStreamingInference, "_messages", OllamaStreamingInference._messages)
    monkeypatch.setattr(OllamaStreamingInference, "stream", OllamaStreamingInference.stream)
    monkeypatch.setenv("HERMES_REHEARSAL_PHRASE", "hoopoe")
    monkeypatch.setenv("HERMES_REHEARSAL_RECALL_TRIALS", "3")
    monkeypatch.setenv("HERMES_REHEARSAL_MODEL", "stand-in")
    resent: list[dict[str, object]] = []

    class Opener:
        def open(self, request: Request, timeout: float) -> io.BytesIO:
            resent.append(json.loads(request.data))  # type: ignore[arg-type]
            reply = "Hoopoe." if len(resent) < 3 else "Robin."
            return io.BytesIO(json.dumps({"message": {"content": reply}}).encode())

    monkeypatch.setattr(rehearsal.urllib.request, "build_opener", lambda *_: Opener())
    rehearsal._observe_prompts()

    class Response:
        def __init__(self) -> None:
            payload = {"message": {"content": "Hoopoe."}, "done": True}
            self.lines = deque([json.dumps(payload).encode() + b"\n"])

        def readline(self, limit: int = -1, /) -> bytes:
            return self.lines.popleft() if self.lines else b""

        def close(self) -> None:
            pass

    bodies: list[dict[str, object]] = []

    def open_request(request: Request, timeout: float) -> Response:
        bodies.append(json.loads(request.data))  # type: ignore[arg-type]
        return Response()

    adapter = OllamaStreamingInference(metadata_client=supported_ollama_metadata("stand-in"),
        base_url="http://127.0.0.1:11434", model="stand-in", open_request=open_request
    )

    from hermes_realtime.conversation import ActiveTaskSummary

    def snapshot(last: str) -> ConversationContextSnapshot:
        # Active work renders in the leading policy/reference message.
        return ConversationContextSnapshot(
            revision=1,
            messages=(
                ConversationMessage("user", "My favorite bird is the hoopoe."),
                ConversationMessage("user", last),
            ),
            active_tasks=(ActiveTaskSummary(task_id="task_rehearsal", objective="Keep going"),),
        )

    async def consume(last: str) -> None:
        async for _ in adapter.stream(snapshot(last), turn_id="turn_1"):
            pass

    asyncio.run(consume("Something else?"))
    asyncio.run(consume(rehearsal._BIRD_QUESTION))
    import threading

    for thread in threading.enumerate():
        if thread.name == "rehearsal-recall":
            thread.join(timeout=5)

    assert len(bodies) == 2
    assert bodies[1]["messages"][-1]["role"] == "user"  # type: ignore[index]
    assert resent == [{**bodies[1], "stream": False}] * 3
    recalls = [
        json.loads(line.removeprefix("[rehearsal-recall] "))
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[rehearsal-recall] ")
    ]
    assert recalls == [{"errors": 0, "hits": 2, "trials": 3, "version": 1}]


def test_markers_are_capped_and_the_rest_counted() -> None:
    lines = [f'[voice-archive-send] {{"n":{index}}}' for index in range(40)]

    found, dropped = rehearsal.markers(lines)

    assert found == lines[:32]
    assert dropped == 8


def test_tracebacks_are_classified_by_allowlist_and_unknown_ones_named_by_type() -> None:
    lines = [
        "Exception ignored in: <function FfiHandle.__del__ at 0x0>",
        "Traceback (most recent call last):",
        '  File "C:\\x\\livekit\\rtc\\_ffi_client.py", line 99, in dispose',
        "    assert dropped",
        "AssertionError: ",
        "Traceback (most recent call last):",
        '  File "C:\\x\\gateway\\shutdown_watchdog.py", line 572, in loop',
        "    tick_server = await asyncio.start_unix_server(",
        "AttributeError: module 'asyncio' has no attribute 'start_unix_server'",
        "Traceback (most recent call last):",
        '  File "C:\\Users\\user\\private.py", line 1, in f',
        "RuntimeError: secret detail C:\\Users\\user",
        "Traceback (most recent call last):",
        '  File "C:\\x\\_ffi_client.py", line 1, in f',
        "ValueError: not the known one",
        "Exception ignored in: <function FfiHandle.__del__ at 0x0>",
        "Traceback (most recent call last):",
        '  File "C:\\x\\livekit\\rtc\\_ffi_client.py", line 99, in dispose',
        "TypeError: the known place, another failure",
    ]

    known, unexpected = rehearsal.tracebacks(lines)

    assert known == {"livekit_ffi_handle_dispose": 1, "hermes_watchdog_unix_server": 1}
    assert unexpected == {"RuntimeError": 1, "ValueError": 1, "TypeError": 1}


def test_a_step_applies_each_finding_at_its_level() -> None:
    step = rehearsal.Step("6", "cancel_task", [])
    step.apply([("differ", "state_sequence")])
    assert (step.outcome, step.category) == ("different", "state_sequence")
    step.apply([("fail", "work_left_running")])
    assert (step.outcome, step.category) == ("failed", "work_left_running")
    assert step.findings == ["state_sequence", "work_left_running"]


class _Page:
    def __init__(self, rows: list[str]) -> None:
        self.rows = rows

    async def evaluate(self, script: str, *arguments: object) -> object:
        del script, arguments
        return self.rows


@pytest.mark.asyncio
async def test_a_reply_says_the_phrase_if_any_of_its_rows_does() -> None:
    probe = object.__new__(rehearsal.Rehearsal)
    probe.phrase = "hoopoe"
    # One row per sentence: the phrase is in the first, not the last.
    probe.page = _Page(["Your favorite bird is the Hoopoe.", "It has a crest."])
    assert await probe.turn_has_phrase()
    probe.page = _Page(["I do not know.", "Tell me more."])
    assert not await probe.turn_has_phrase()


def test_a_step_with_an_unexpected_traceback_is_different(tmp_path: Path) -> None:
    log = tmp_path / "host.log"
    log.write_text("", encoding="utf-8")
    tail = rehearsal.LogTail("host", log)
    step = rehearsal.Step("2", "start_host_open_browser_talk", [tail])
    log.write_text(
        "Traceback (most recent call last):\n  File \"x.py\", line 1\nKeyError: 'k'\n",
        encoding="utf-8",
    )

    record = step.record()

    assert record["outcome"] == "different"
    assert record["category"] == "unexpected_traceback"
    assert record["tracebacks"] == {"known": {}, "unexpected": {"host:KeyError": 1}}


def test_a_known_traceback_alone_keeps_the_step_as_expected(tmp_path: Path) -> None:
    log = tmp_path / "host.log"
    log.write_text("", encoding="utf-8")
    tail = rehearsal.LogTail("host", log)
    step = rehearsal.Step("9", "cleanup", [tail])
    log.write_text(
        "Exception ignored in: <function FfiHandle.__del__ at 0x0>\n"
        "Traceback (most recent call last):\n"
        '  File "_ffi_client.py", line 99, in dispose\n'
        "AssertionError: \n",
        encoding="utf-8",
    )

    assert step.record()["outcome"] == "as_expected"


def test_the_transcript_must_say_what_was_spoken() -> None:
    expected = "What is the capital of France?"
    assert rehearsal.transcript_matches(expected, "What is the capital of France?")
    assert rehearsal.transcript_matches(expected, "what's... what is the capital of france")
    assert not rehearsal.transcript_matches(expected, "What is the capital of Spain?")
    assert not rehearsal.transcript_matches(expected, "")


_SEEDED = {"page": 1, "voice_tail": 2, "hermes_database": 3, "sessions": 0, "memories": 0}
_GONE = {"page": 0, "voice_tail": 0, "hermes_database": 0, "sessions": 0, "memories": 0}


def test_deletion_passes_only_when_a_seeded_phrase_is_gone_everywhere() -> None:
    assert rehearsal.deletion_verdict(_SEEDED, _GONE, _GONE, False) == []
    assert rehearsal.deletion_verdict(_SEEDED, _GONE | {"sessions": 1}, _GONE, False) == [
        ("fail", "phrase_retained")
    ]
    assert rehearsal.deletion_verdict(_SEEDED, _GONE, _GONE | {"voice_tail": 1}, False) == [
        ("fail", "phrase_returned")
    ]
    assert rehearsal.deletion_verdict(_SEEDED, _GONE, _GONE, True) == [
        ("fail", "phrase_in_next_reply")
    ]
    # A phrase never seen before deletion proves nothing about deletion.
    for source in ("voice_tail", "hermes_database"):
        assert ("fail", "phrase_not_seeded") in rehearsal.deletion_verdict(
            _SEEDED | {source: 0}, _GONE, _GONE, False
        )
    # Built-in memory keeps what was learned: the documented limit, not a failure.
    assert rehearsal.deletion_verdict(_SEEDED, _GONE | {"memories": 1}, _GONE, False) == [
        ("differ", "memory_retains_phrase")
    ]


def test_context_and_work_verdicts() -> None:
    # Losing the fact is a finding; a model not using a fact its prompt carries is not.
    assert rehearsal.context_verdict(True, True) == []
    assert rehearsal.context_verdict(False, True) == [("differ", "context_lost")]
    assert rehearsal.context_verdict(False, None) == [("differ", "context_lost")]
    assert rehearsal.context_verdict(True, False) == [("differ", "context_not_in_prompt")]
    assert rehearsal.context_verdict(True, None) == [("differ", "no_prompt_observation")]
    assert rehearsal.cancel_work_verdict(0) == []
    assert rehearsal.cancel_work_verdict(1) == [("fail", "work_left_running")]
    assert rehearsal.restart_work_verdict(1, 1, 0) == []
    assert rehearsal.restart_work_verdict(0, 0, 0) == [("differ", "no_work_left_by_crash")]
    assert rehearsal.restart_work_verdict(1, 0, 0) == [("differ", "no_work_left_by_crash")]
    assert rehearsal.restart_work_verdict(1, 1, 1) == [("fail", "work_left_running")]


def test_any_listener_beyond_loopback_fails() -> None:
    verdict = rehearsal.listener_verdict
    assert verdict("livekit_signaling", ["127.0.0.1"]) == []
    assert verdict("api", ["127.0.0.1", "[::1]"]) == []
    for addresses in (["0.0.0.0"], ["127.0.0.1", "192.0.2.1"], ["[::]"], []):
        assert verdict("livekit_signaling", addresses) == [
            ("fail", "livekit_signaling_not_loopback")
        ]


def _tail(*rows: tuple[str, str]) -> bytes:
    return json.dumps(
        {"messages": [{"role": r, "text": t, "interrupted": False} for r, t in rows]}
    ).encode()


def test_carried_context_is_the_user_stating_it_not_the_model_echoing_it() -> None:
    stated = rehearsal.tail_rows(_tail(("user", "My bird is the Heron."), ("assistant", "ok")))
    echoed = rehearsal.tail_rows(_tail(("user", "What is my bird?"), ("assistant", "Heron")))
    assert stated is not None and echoed is not None
    assert rehearsal.stated_by_user(stated, "heron")
    assert not rehearsal.stated_by_user(echoed, "heron")
    for raw in (b"", b"{not json", b'{"messages": {}}', b'{"messages": [{"role": 1}]}', b"[]"):
        assert rehearsal.tail_rows(raw) is None


def test_a_restarted_host_must_have_loaded_every_row_it_read() -> None:
    loaded = rehearsal.tail_rows(_tail(("user", "My bird is the heron."), ("assistant", "ok")))
    assert rehearsal.restored_fact(loaded, 2, "heron")
    # A partial restore, a refused one, or no file at all is not the fact carried.
    assert not rehearsal.restored_fact(loaded, 1, "heron")
    assert not rehearsal.restored_fact(loaded, None, "heron")
    assert not rehearsal.restored_fact(None, 2, "heron")
    assert not rehearsal.restored_fact(loaded, 2, "wren")


def test_a_page_input_needs_both_the_wire_status_and_its_effect() -> None:
    verdict = rehearsal.page_input_verdict
    assert verdict("typed_after_reload", 200, True) == []
    assert verdict("typed_after_reload", 503, True) == [("fail", "typed_after_reload_refused")]
    assert verdict("typed_after_reload", 409, False) == [("fail", "typed_after_reload_refused")]
    assert verdict("typed_after_reload", None, True) == [("fail", "typed_after_reload_refused")]
    assert verdict("approval_after_reload", 204, False) == [
        ("fail", "approval_after_reload_without_effect")
    ]


def test_the_stand_in_reads_the_hermes_verdict_on_its_tool_call() -> None:
    def answered(content: str) -> dict[str, object]:
        return _body("task: run chmod 777 x", after=[{"role": "tool", "content": content}])

    outcome = rehearsal.tool_outcome
    # The wording the pinned Hermes stores for a decision rejected on the API approval path.
    api_denial = (
        '{"output": "", "exit_code": -1, "error": "BLOCKED: Command denied by user. The user'
        ' has NOT consented to this action."}'
    )
    assert outcome(answered(api_denial)) == "denied"
    assert outcome(answered('{"error": "BLOCKED: User denied this command."}')) == "denied"
    assert outcome(answered("BLOCKED: this command matches a deny rule")) == "blocked"
    assert outcome(answered('{"output": "", "exit_code": 0}')) == "ran"
    assert outcome(_body("task: run chmod 777 x")) is None
    # Only a result after the last user turn answers this request.
    stale = _body("again", after=[])
    stale["messages"].insert(1, {"role": "tool", "content": "BLOCKED: User denied"})
    assert outcome(stale) is None
    assert outcome("not a request") is None


def _frames(start: float, seconds: float, energy: float) -> list[tuple[float, float]]:
    return [(start + 50 * index, energy) for index in range(int(seconds * 20))]


def test_only_the_identified_readiness_cue_is_excused() -> None:
    quiet = _frames(0, 7, 0.0)
    cue = _frames(1000, 1.0, 5e-4)
    late = _frames(5000, 1.0, 5e-4)
    timeline = sorted(quiet + cue)

    assert rehearsal.audio_without_speech(timeline, 900.0, 0)[0] == []
    # The page learns of the confirmation at its next poll, after the cue may have started.
    assert rehearsal.audio_without_speech(timeline, 2500.0, 0)[0] == []
    # Without an identified cue, the same burst is stale.
    assert rehearsal.audio_without_speech(timeline, None, 0)[0] == [("differ", "stale_audio")]
    # A burst away from the confirmation is stale.
    assert rehearsal.audio_without_speech(sorted(quiet + cue + late), 900.0, 0)[0] == [
        ("differ", "stale_audio")
    ]
    # A cue that stalls once mid-word, as observed at a reconnect, is still the one cue.
    stalled = _frames(1000, 0.3, 5e-4) + _frames(1650, 0.3, 5e-4)
    findings, notes = rehearsal.audio_without_speech(sorted(quiet + stalled), 900.0, 0)
    assert findings == []
    assert notes["cue_max_gap_ms"] == 400
    # A cue-sized burst far from the confirmation is not the cue.
    far = _frames(8000, 1.0, 5e-4)
    assert rehearsal.audio_without_speech(sorted(_frames(0, 10, 0.0) + far), 900.0, 0)[0] == [
        ("differ", "stale_audio")
    ]
    # Two bursts are not one cue, however short together.
    split = _frames(1000, 0.25, 5e-4) + _frames(1800, 0.25, 5e-4)
    assert rehearsal.audio_without_speech(sorted(quiet + split), 900.0, 0)[0] == [
        ("differ", "stale_audio")
    ]
    # A burst longer than one cue is stale, even inside the window around the confirmation.
    long = _frames(1000, 2.5, 5e-4)
    assert rehearsal.audio_without_speech(sorted(quiet + long), 900.0, 0)[0] == [
        ("differ", "stale_audio")
    ]
    # Speech rendered as an assistant row is stale too: nothing was asked.
    assert rehearsal.audio_without_speech(quiet, None, 1)[0] == [("differ", "stale_audio")]


def test_the_database_scan_reads_every_table_and_full_text_index(tmp_path: Path) -> None:
    database = tmp_path / "state.db"
    with contextlib.closing(sqlite3.connect(database)) as db:
        db.execute("CREATE TABLE messages (id INTEGER, content TEXT)")
        db.execute("CREATE TABLE sessions (id INTEGER, title TEXT, extra BLOB)")
        db.execute("CREATE VIRTUAL TABLE search USING fts5(body, content='')")
        db.execute("INSERT INTO messages VALUES (1, 'nothing here')")
        db.commit()
    assert rehearsal.phrase_in_database(database, "hoopoe") == 0

    with contextlib.closing(sqlite3.connect(database)) as db:
        db.execute("INSERT INTO sessions VALUES (1, 'about a Hoopoe', NULL)")
        db.commit()
    assert rehearsal.phrase_in_database(database, "hoopoe") == 1

    with contextlib.closing(sqlite3.connect(database)) as db:
        db.execute("DELETE FROM sessions")
        # A contentless index holds no readable text: only MATCH finds it.
        db.execute("INSERT INTO search(rowid, body) VALUES (1, 'the hoopoe again')")
        db.commit()
    assert rehearsal.phrase_in_database(database, "hoopoe") == 1

    with pytest.raises(FileNotFoundError):
        rehearsal.phrase_in_database(tmp_path / "missing.db", "hoopoe")


def test_database_scan_refuses_an_unreadable_table_instead_of_reporting_zero(tmp_path, monkeypatch):
    database = tmp_path / "state.db"
    database.touch()
    class Query:
        def fetchall(self):
            return [("messages", "CREATE TABLE messages (body TEXT)")]
    class Connection:
        def execute(self, query, *args):
            if query.startswith("SELECT name"):
                return Query()
            if query.startswith("PRAGMA"):
                return type("Columns", (), {"fetchall": lambda self: [(0, "body")]})()
            raise sqlite3.DatabaseError("synthetic unreadable table")
        def close(self):
            pass
    monkeypatch.setattr(rehearsal.sqlite3, "connect", lambda *args, **kwargs: Connection())
    with pytest.raises(sqlite3.DatabaseError):
        rehearsal.phrase_in_database(database, "fixture")


def test_the_file_scan_reads_every_file_and_refuses_a_missing_directory(tmp_path: Path) -> None:
    (tmp_path / "sessions" / "nested").mkdir(parents=True)
    (tmp_path / "sessions" / "a.json").write_text('{"t":"x"}', encoding="utf-8")
    assert rehearsal.phrase_in_files(tmp_path / "sessions", "hoopoe") == 0
    (tmp_path / "sessions" / "nested" / "b.jsonl").write_text("HOOPOE", encoding="utf-8")
    assert rehearsal.phrase_in_files(tmp_path / "sessions", "hoopoe") == 1
    with pytest.raises(FileNotFoundError):
        rehearsal.phrase_in_files(tmp_path / "memories", "hoopoe")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows rehearsal Git process/path policy")
def test_the_harness_matches_head_only_when_tracked_and_unchanged(tmp_path: Path) -> None:
    import subprocess

    def git(*arguments: str) -> None:
        subprocess.run(
            ("git", "-c", "user.name=t", "-c", "user.email=t@t", *arguments),
            cwd=tmp_path,
            check=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
        )

    git("init", "-q")
    (tmp_path / "harness.py").write_text("one\n", encoding="utf-8")
    assert not rehearsal.harness_matches_head(tmp_path, "harness.py")  # no HEAD yet
    git("add", "harness.py")
    git("commit", "-q", "-m", "c")
    assert rehearsal.harness_matches_head(tmp_path, "harness.py")
    (tmp_path / "harness.py").write_text("two\n", encoding="utf-8")
    assert not rehearsal.harness_matches_head(tmp_path, "harness.py")
    (tmp_path / "copy.py").write_text("untracked\n", encoding="utf-8")
    assert not rehearsal.harness_matches_head(tmp_path, "copy.py")


def test_every_verdict_is_applied_where_it_is_observed() -> None:
    source = {
        name: inspect.getsource(getattr(rehearsal.Rehearsal, name))
        for name in (
            "start_and_talk",
            "delegate",
            "cancel",
            "reconnect",
            "_after_reconnect",
            "_context_check",
            "restart",
            "delete",
            "reload_inputs",
            "cleanup",
            "quiet",
            "_ask_phrase",
            "_start_livekit",
        )
    }
    gateway = inspect.getsource(rehearsal.Rehearsal._start_gateway)
    assert gateway.count("listener_verdict(") == 2
    assert '"api", listeners(self.api_port, deadline=deadline)' in gateway
    assert '"companion", listeners(self.companion_port, deadline=deadline)' in gateway
    assert 'listener_verdict("livekit_signaling"' in source["_start_livekit"]
    assert "step.apply(exposed)" in gateway
    assert "step.apply(exposed)" in source["_start_livekit"]
    assert "if not await self._start_livekit(step):" in source["start_and_talk"]
    assert "self.quiet(step" in source["start_and_talk"]
    assert "transcript_matches(" in source["start_and_talk"]
    assert 'step.differ("result_not_reported")' in source["delegate"]
    assert "step.apply(cancel_work_verdict(" in source["cancel"]
    assert "self.quiet(step" in source["_after_reconnect"]
    assert source["reconnect"].count("self._after_reconnect(") == 2
    assert "stated_by_user(rows, self.phrase)" in source["reconnect"]
    # The page's counters are spent before the reload and used again after it, in a step of
    # their own, so their turns cannot push the step-3 fact out of the bounded tail.
    inputs = source["reload_inputs"]
    reload_at = inputs.index("await self.page.reload()")
    for round_call in (
        'self._typed_round(step, "typed_before_reload")',
        'self._approval_round(step, "approval_before_reload")',
    ):
        assert inputs.index(round_call) < reload_at
    for round_call in (
        'self._typed_round(step, "typed_after_reload")',
        'self._approval_round(step, "approval_after_reload")',
    ):
        assert reload_at < inputs.index(round_call)
    for name in ("reconnect", "restart"):
        assert "_round(" not in source[name]
    order = inspect.getsource(rehearsal._rehearse)
    assert order.index("rehearsal.delete,") < order.index("rehearsal.reload_inputs,")
    for name in ("_typed_round", "_approval_round"):
        method = inspect.getsource(getattr(rehearsal.Rehearsal, name))
        assert "step.apply(page_input_verdict(" in method
    assert "step.apply(context_verdict(" in source["_context_check"]
    assert "restart_work_verdict(" in source["restart"]
    # The restarted host's context is judged from the file it read, before it could write.
    restart = source["restart"]
    assert restart.index("loaded = tail_rows(self._tail_bytes())") < restart.index(
        "await self.start_host()"
    )
    assert "restored_fact(loaded, restored, self.phrase)" in restart
    for name in ("reconnect", "restart", "_context_check"):
        assert "_tail_count" not in source[name]
    assert "step.apply(deletion_verdict(" in source["delete"]
    assert "step.apply(retained_verdict(" in source["cleanup"]
    assert "step.apply(findings)" in source["quiet"]
    assert "self.turn_has_phrase()" in source["_ask_phrase"]
    # Nothing restates the fact a context check depends on.
    assert not hasattr(rehearsal.Rehearsal, "_restate")
    assert "favorite bird is" not in source["reconnect"] + source["restart"]


@pytest.mark.skipif(sys.platform != "win32", reason="Job Objects are Windows containment")
def test_a_hard_killed_rehearsal_leaves_no_orphan(tmp_path: Path) -> None:
    import subprocess

    probe = tmp_path / "contained.py"
    probe.write_text(
        "import os, subprocess, sys\n"
        f"sys.path.insert(0, {str(_PATH.parent)!r})\n"
        "import rehearse_desktop_mvp as r\n"
        "containment = r.Containment()\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'],\n"
        "                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "print(child.pid, len(containment.members() - {os.getpid()}), flush=True)\n"
        "os._exit(9)\n",
        encoding="utf-8",
    )
    # The base interpreter: a venv launcher would contain its child in a job of its own.
    base = getattr(sys, "_base_executable", sys.executable)
    completed = subprocess.run(
        (base, str(probe)), capture_output=True, text=True, timeout=60, check=False
    )
    pid, members = (int(value) for value in completed.stdout.split())

    assert completed.returncode == 9
    assert members == 1
    deadline = time.monotonic() + 10
    while rehearsal.started_at(pid) is not None and time.monotonic() < deadline:
        time.sleep(0.1)
    assert rehearsal.started_at(pid) is None


def test_notice_reads_only_the_counts() -> None:
    line = (
        "NOTICE: a previous session left Hermes background work behind: 2 run(s) were "
        "stopped or had already ended, and 1 dispatch(es) have an unknown outcome. "
        "Tasks are not resumed."
    )
    assert rehearsal.notice(["x", line]) == {"stopped": 2, "unknown": 1}
    assert rehearsal.notice(["NOTICE: something else"]) is None


def test_latencies_take_the_latest_named_value_and_refuse_other_shapes() -> None:
    entries = [
        "transcript_to_first_token: 41.2 ms",
        "first_token_to_audio: 300 ms",
        "transcript_to_first_token: 39.0 ms",
        "typed_input_admitted: server monotonic 1234.5 ms",
        "heard words here: 3.0 ms",
    ]
    assert rehearsal.latencies(entries) == {
        "transcript_to_first_token": 39.0,
        "first_token_to_audio": 300.0,
    }


def test_descendants_follow_the_whole_tree_from_live_roots_only() -> None:
    table = {
        10: (1, "uv.exe"),
        11: (10, "python.exe"),
        12: (11, "python.exe"),
        20: (1, "other.exe"),
        21: (99, "orphan.exe"),
    }
    assert rehearsal.descendants(table, {10, 30}) == {10, 11, 12}


def test_page_categories_carry_no_text_the_page_holds() -> None:
    snapshot = {
        "state": "connected",
        "label": "heard: my secret words",
        "toggle": "Stop session",
        "typed": True,
        "users": 2,
        "assistants": 3,
        "live": 0,
        "tasks": [["task_private_1", "completed"], ["task_private_2", "active"]],
        "markers": [
            "first_token_to_audio: 812.4 ms",
            "typed_input_admitted: server monotonic 1234.5 ms",
            "heard my secret words: 3.0 ms",
            "room browser-acceptance-0a1b: x ms",
        ],
    }

    categories = rehearsal._page_categories(snapshot)

    assert categories == {
        "connection": "connected",
        "label": "other",
        "toggle": "Stop session",
        "typed_enabled": True,
        "users": 2,
        "assistants": 3,
        "live": 0,
        "tasks": ["active", "completed"],
        "marker_names": ["first_token_to_audio", "typed_input_admitted"],
    }
    assert "secret" not in json.dumps(categories)
    assert "task_private" not in json.dumps(categories)


@pytest.mark.skipif(sys.platform != "win32", reason="process start times are read on Windows")
def test_a_process_that_exited_is_not_counted_as_left_running() -> None:
    import subprocess

    child = subprocess.Popen((sys.executable, "--version"), stdout=subprocess.DEVNULL)
    running = rehearsal.started_at(child.pid)
    child.wait()

    assert type(rehearsal.started_at(os.getpid())) is int
    # The handle Popen still holds keeps the exited process object alive; it is not running.
    assert rehearsal.started_at(child.pid) is None
    assert running is None or type(running) is int


def test_a_step_record_keeps_the_first_finding_as_its_category() -> None:
    step = rehearsal.Step("4", "delegate_task", [])
    step.differ("state_sequence")
    step.differ("result_not_reported")
    assert step.record()["outcome"] == "different"
    assert step.record()["category"] == "state_sequence"

    step.fail("private_id_visible")
    record = step.record()
    assert record["outcome"] == "failed"
    assert record["category"] == "private_id_visible"
    assert record["findings"] == ["state_sequence", "result_not_reported", "private_id_visible"]


def test_a_step_records_only_markers_that_appeared_during_it(tmp_path: Path) -> None:
    log = tmp_path / "host.log"
    log.write_text('[voice-tail] {"restored":1}\n', encoding="utf-8")
    tail = rehearsal.LogTail("host", log)
    tail.poll()
    step = rehearsal.Step("8", "restart_host", [tail])
    with log.open("a", encoding="utf-8") as stream:
        stream.write('[hermes-restart-settlement] {"stopped":1}\r\nTraceback (most recent call')
    first = step.record()
    with log.open("a", encoding="utf-8") as stream:
        stream.write(" last):\n")

    record = step.record()

    assert first["markers"] == ['host: [hermes-restart-settlement] {"stopped":1}']
    assert "tracebacks" not in first  # A partial line is not yet a line.
    assert record["markers"] == first["markers"]
    assert record["tracebacks"] == {"known": {}, "unexpected": {"host:unparsed": 1}}
    assert json.loads(json.dumps(record)) == record


# --- #215: long run directories, overlapping runs, opaque setup failures ------------------


def _git(*arguments: str, cwd: Path, stdin: str | None = None) -> str:
    import subprocess

    return subprocess.run(
        ["git", *arguments], cwd=cwd, input=stdin, capture_output=True, text=True, check=True
    ).stdout.strip()


def _pinned_source(root: Path, paths: tuple[str, ...]) -> str:
    """A repository whose one commit holds ``paths``, written without touching the disk,
    so a path longer than Windows allows needs no file of that length."""

    source = root / "source"
    source.mkdir()
    _git("init", "-q", cwd=source)
    blob = _git("hash-object", "-w", "--stdin", cwd=source, stdin="pinned\n")
    for path in paths:
        _git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", cwd=source)
    _git(
        "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "pinned",
        cwd=source,
    )  # fmt: skip
    return _git("rev-parse", "HEAD", cwd=source)


@pytest.mark.parametrize(("spare", "refused"), [(0, True), (1, False)])
@pytest.mark.skipif(sys.platform != "win32", reason="Windows rehearsal Git process/path policy")
def test_a_run_directory_too_long_for_the_pinned_checkout_is_refused_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spare: int, refused: bool
) -> None:
    longest = "hermes/" + "n" * 40 + ".py"
    # The installer layout leaves the website out, so its longer paths never count.
    commit = _pinned_source(tmp_path, (longest, "short.py", "website/" + "w" * 120))
    monkeypatch.setattr(rehearsal, "PINNED_HERMES", tmp_path)
    monkeypatch.setattr(rehearsal, "HERMES_BASELINE", {"commit": commit})
    run = rehearsal.Rehearsal(tmp_path / "run", "m")
    checkout = run.home / "hermes-agent"
    # A path at the limit is refused; one character shorter checks out.
    monkeypatch.setattr(rehearsal, "_MAX_PATH", len(str(checkout)) + 1 + len(longest) + spare)

    if refused:
        with pytest.raises(rehearsal.SetupFailure) as raised:
            run._clone(checkout)
        assert raised.value.category == "run_dir_too_long"
        assert raised.value.notes == {"path_chars": len(str(checkout)) + 1 + len(longest)}
        assert not (checkout / "short.py").exists()
    else:
        run._clone(checkout)
        assert (checkout / "short.py").read_text(encoding="utf-8") == "pinned\n"
        assert not (checkout / "website").exists()


def test_the_path_limit_is_windows_max_path() -> None:
    assert rehearsal._MAX_PATH == 260


def _completed(returncode: int, stderr: str = "") -> object:
    import subprocess

    return subprocess.CompletedProcess([], returncode, "", stderr)


def test_a_failed_setup_command_keeps_its_stderr_tail_and_names_its_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = rehearsal.Rehearsal(tmp_path / "run", "m")
    stderr = "early context\n" + "e" * (rehearsal._MAX_KEPT_STDERR + 10) + "\nfinal cause\n"
    monkeypatch.setattr(rehearsal, "_run", lambda argv, **_: _completed(7, stderr))

    with pytest.raises(rehearsal.SetupFailure) as raised:
        run._required("host_requirements", ["uv", "pip", "install"])

    kept = (run.logs_dir / "setup-host_requirements.stderr").read_bytes()
    assert kept == stderr.encode("utf-8")[-rehearsal._MAX_KEPT_STDERR:]
    assert kept.endswith(b"final cause\n")
    assert raised.value.category == "host_requirements"
    assert raised.value.notes == {"exit_code": 7, "stderr_bytes": rehearsal._MAX_KEPT_STDERR}


def test_a_successful_setup_command_keeps_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = rehearsal.Rehearsal(tmp_path / "run", "m")
    monkeypatch.setattr(rehearsal, "_run", lambda argv, **_: _completed(0, "warning only"))

    assert run._required("host_venv", ["uv", "venv"]).returncode == 0
    assert not run.logs_dir.exists() or not list(run.logs_dir.iterdir())


def test_the_candidate_install_failure_is_recorded_with_its_category_and_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    run = rehearsal.Rehearsal(tmp_path / "run", "m")

    def fake_run(argv: list[str], **_: object) -> object:
        if argv[:2] == ["git", "rev-parse"]:
            return subprocess_result(0, "a" * 40)
        if argv[:2] == ["uv", "build"]:
            dist = run.run_dir / "dist"
            dist.mkdir(parents=True, exist_ok=True)
            (dist / "hermes_realtime-0-py3-none-any.whl").write_bytes(b"")
        if argv[:3] == ["uv", "pip", "install"] and "-r" in argv:
            return _completed(2, "error: could not resolve\n")
        return _completed(0)

    def subprocess_result(code: int, stdout: str) -> object:
        import subprocess

        return subprocess.CompletedProcess([], code, stdout, "")

    monkeypatch.setattr(rehearsal, "_run", fake_run)

    async def setup_step() -> dict[str, object]:
        async with run.step("setup", "setup") as step:
            step.notes["candidate"] = run._candidate()
        return run.records[-1]

    record = asyncio.run(setup_step())

    assert (record["outcome"], record["category"]) == ("failed", "host_requirements")
    assert record["notes"] == {"exit_code": 2, "failed_at": "start", "stderr_bytes": 25}
    assert (run.logs_dir / "setup-host_requirements.stderr").read_text(encoding="utf-8") == (
        "error: could not resolve\n"
    )


def test_one_rehearsal_holds_the_lock_and_a_second_refuses_as_busy(tmp_path: Path) -> None:
    import subprocess

    environment = os.environ | {"LOCALAPPDATA": str(tmp_path / "local")}
    holder = tmp_path / "hold.py"
    holder.write_text(
        "import importlib.util, sys\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "spec = importlib.util.spec_from_file_location('rehearsal', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "print(module.take_rehearsal_lock() or 'held', flush=True)\n"
        "sys.stdin.read()\n",
        encoding="utf-8",
    )
    first = subprocess.Popen(
        [sys.executable, str(holder), str(_PATH), str(_PATH.parent)],
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    def second() -> tuple[int, list[dict[str, object]]]:
        completed = subprocess.run(
            [sys.executable, str(_PATH), "--ollama-model", "none"],
            env=environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
        records = [
            json.loads(line.removeprefix(rehearsal._PREFIX))
            for line in completed.stdout.splitlines()
            if line.startswith(rehearsal._PREFIX)
        ]
        return completed.returncode, records

    try:
        assert first.stdout is not None and first.stdout.readline().strip() == "held"
        returncode, records = second()
        assert returncode == 1
        assert records == [
            {
                "category": "rehearsal_busy",
                "name": "preflight",
                "notes": {},
                "outcome": "failed",
                "step": "preflight",
                "version": 1,
            }
        ]
    finally:
        assert first.stdin is not None
        first.stdin.close()
        first.wait(timeout=30)

    # Released when its holder exits: the next run gets past the lock.
    _, records = second()
    assert [record.get("category") for record in records] != ["rehearsal_busy"]
    assert records and records[0]["step"] == "preflight"


# --- #219 review: one bounded runner for every setup subprocess ---------------------------


def test_provisioning_runs_every_command_through_the_bounded_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    import real_gate_support as support

    monkeypatch.setattr(support, "PINNED_HERMES", tmp_path)
    commit = support.HERMES_BASELINE["commit"]
    calls: list[tuple[str, list[str], float]] = []

    def run(
        category: str, argv: list[str], *, cwd: Path, timeout: float, env: object = None
    ) -> subprocess.CompletedProcess[str]:
        calls.append((category, argv[:2], timeout))
        stdout = ""
        if argv[:2] == ["git", "status"]:
            checked_out = any(call[1] == ["git", "checkout"] for call in calls)
            stdout = f"# branch.oid {commit if checked_out else '(initial)'}\n"
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    python = support.provision_pinned_hermes(run)

    assert python.parent.parent == tmp_path / "venv"
    assert [argv for _, argv, _ in calls] == [
        ["git", "init"],
        ["git", "remote"],
        ["git", "sparse-checkout"],
        ["git", "status"],
        ["git", "fetch"],
        ["git", "checkout"],
        ["git", "status"],
        ["uv", "sync"],
    ]
    assert {category for category, _, _ in calls} == {"hermes_cache", "hermes_cache_sync"}
    assert all(0 < timeout <= 1800 for _, _, timeout in calls)


def test_the_rehearsal_provisions_through_its_own_setup_runner() -> None:
    assert "provision_pinned_hermes, self._required" in inspect.getsource(
        rehearsal.Rehearsal.setup
    )


def test_the_default_provisioning_runner_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    import real_gate_support as support

    seen: dict[str, object] = {}

    def fake_run(argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        seen.update(options)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(support.subprocess, "run", fake_run)
    support._checked_run("hermes_cache", ["git", "status"], cwd=Path("."), timeout=60)

    assert (seen["timeout"], seen["check"]) == (60, True)


def test_the_cached_head_reads_an_empty_and_a_checked_out_repository(tmp_path: Path) -> None:
    import real_gate_support as support

    source = tmp_path / "source"
    source.mkdir()
    _git("init", "-q", cwd=source)
    assert support._cached_head(support._checked_run, source) == "(initial)"
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x",
         cwd=source)  # fmt: skip
    assert support._cached_head(support._checked_run, source) == _git(
        "rev-parse", "HEAD", cwd=source
    )


@pytest.mark.skipif(sys.platform != "win32", reason="ends the process tree with taskkill")
def test_a_timed_out_command_keeps_what_it_wrote_to_stderr() -> None:
    import subprocess

    script = "import sys, time; sys.stderr.write('started\\n'); sys.stderr.flush(); time.sleep(60)"
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        rehearsal._run([sys.executable, "-c", script], timeout=3)

    assert raised.value.stderr == "started\n"


def test_a_timed_out_setup_command_is_named_with_its_kept_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    run = rehearsal.Rehearsal(tmp_path / "run", "m")

    def timed_out(argv: list[str], **_: object) -> object:
        raise subprocess.TimeoutExpired(argv, 1800, output="", stderr="resolving...\n")

    monkeypatch.setattr(rehearsal, "_run", timed_out)

    with pytest.raises(rehearsal.SetupFailure) as raised:
        run._required("hermes_cache_sync", ["uv", "sync"], timeout=1800)

    assert raised.value.category == "hermes_cache_sync"
    assert raised.value.notes == {"timed_out": True, "stderr_bytes": 13}
    assert (run.logs_dir / "setup-hermes_cache_sync.stderr").read_text(encoding="utf-8") == (
        "resolving...\n"
    )


def test_the_kept_stderr_tail_starts_on_a_whole_character(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = rehearsal.Rehearsal(tmp_path / "run", "m")
    # Two-byte characters at even offsets, then one odd byte: the byte cut lands mid-character.
    stderr = "é" * 40_000 + "a"
    monkeypatch.setattr(rehearsal, "_run", lambda argv, **_: _completed(1, stderr))

    with pytest.raises(rehearsal.SetupFailure):
        run._required("host_venv", ["uv", "venv"])

    kept = (run.logs_dir / "setup-host_venv.stderr").read_bytes()
    assert stderr.endswith(kept.decode("utf-8"))  # strict decode: no partial character
    assert len(kept) == rehearsal._MAX_KEPT_STDERR - 1


def test_a_lock_directory_that_cannot_be_made_is_refused_with_its_own_category(
    tmp_path: Path,
) -> None:
    import subprocess

    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    environment = {"LOCALAPPDATA": str(blocker)}

    assert rehearsal.take_rehearsal_lock(environment) == "rehearsal_lock_unavailable"
    completed = subprocess.run(
        [sys.executable, str(_PATH), "--ollama-model", "none"],
        env=os.environ | environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 1
    assert "Traceback" not in completed.stderr
    assert [
        json.loads(line.removeprefix(rehearsal._PREFIX))["category"]
        for line in completed.stdout.splitlines()
        if line.startswith(rehearsal._PREFIX)
    ] == ["rehearsal_lock_unavailable"]


@pytest.mark.parametrize(("spare", "refused"), [(0, True), (1, False)])
@pytest.mark.skipif(sys.platform != "win32", reason="Windows rehearsal Git process/path policy")
def test_a_long_directory_needs_room_for_a_short_name_inside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spare: int, refused: bool
) -> None:
    directory = "d" * 40
    commit = _pinned_source(tmp_path, (f"{directory}/a.py", "short.py"))
    monkeypatch.setattr(rehearsal, "PINNED_HERMES", tmp_path)
    monkeypatch.setattr(rehearsal, "HERMES_BASELINE", {"commit": commit})
    run = rehearsal.Rehearsal(tmp_path / "run", "m")
    checkout = run.home / "hermes-agent"
    # The directory, not its 4-character file, sets the limit: 40 + 12 reserved units.
    limit = len(str(checkout)) + 1 + len(directory) + 12
    monkeypatch.setattr(rehearsal, "_MAX_PATH", limit + spare)

    if refused:
        with pytest.raises(rehearsal.SetupFailure) as raised:
            run._clone(checkout)
        assert raised.value.notes == {"path_chars": limit}
    else:
        run._clone(checkout)
        assert (checkout / directory / "a.py").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows rehearsal Git process/path policy")
def test_path_lengths_count_utf16_units_as_windows_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One character outside the BMP is two units; counting characters would fit it.
    name = "x" * 40 + "\U0001f426.py"
    commit = _pinned_source(tmp_path, (name,))
    monkeypatch.setattr(rehearsal, "PINNED_HERMES", tmp_path)
    monkeypatch.setattr(rehearsal, "HERMES_BASELINE", {"commit": commit})
    run = rehearsal.Rehearsal(tmp_path / "run", "m")
    checkout = run.home / "hermes-agent"
    units = len(str(checkout)) + 1 + len(name) + 1
    monkeypatch.setattr(rehearsal, "_MAX_PATH", units)

    with pytest.raises(rehearsal.SetupFailure) as raised:
        run._clone(checkout)
    assert raised.value.notes == {"path_chars": units}


def test_the_host_import_check_fails_setup_with_its_category(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    run = rehearsal.Rehearsal(tmp_path / "run", "m")

    def fake_run(argv: list[str], **_: object) -> object:
        if argv[:2] == ["git", "rev-parse"]:
            return subprocess.CompletedProcess(argv, 0, "a" * 40, "")
        if argv[:2] == ["uv", "build"]:
            dist = run.run_dir / "dist"
            dist.mkdir(parents=True, exist_ok=True)
            (dist / "hermes_realtime-0-py3-none-any.whl").write_bytes(b"")
        if argv[1:3] == ["-I", "-c"]:
            return _completed(1, "ModuleNotFoundError: No module named 'hermes_realtime'\n")
        return _completed(0)

    monkeypatch.setattr(rehearsal, "_run", fake_run)

    with pytest.raises(rehearsal.SetupFailure) as raised:
        run._candidate()
    assert raised.value.category == "host_import"
    assert raised.value.notes["exit_code"] == 1
@pytest.mark.parametrize(
    ("name", "category"),
    [
        ("speech-consumer-cleanup", "retained"),
        ("speech-cleanup-refusal", "pending"),
        ("evidence-writer-wait", "stalled"),
    ],
)
def test_cleanup_markers_retain_bounded_refusal_evidence(name: str, category: str) -> None:
    payload = {"version": 1, "category": category, "pending": 1}
    line = f"[{name}] " + json.dumps(payload, separators=(",", ":"))
    found, dropped = rehearsal.markers([line])
    assert found == [f"[{name}] " + json.dumps(payload, separators=(",", ":"), sort_keys=True)]
    assert dropped == 0


def test_moonshine_finalization_refusal_is_retained_from_native_adapter(
    capsys: pytest.CaptureFixture[str],
) -> None:
    backend = _NativeMoonshineBackend.__new__(_NativeMoonshineBackend)
    backend._stream = SimpleNamespace(stop=lambda: None, close=lambda: None)
    backend._lines = {1: (0.0, "Synthetic prefix")}
    backend._dirty = False
    backend._stream_error = False

    with pytest.raises(RuntimeError, match="^Moonshine finalization failed$"):
        backend.finish()

    found, dropped = rehearsal.markers(capsys.readouterr().out.splitlines())
    payload = {"version": 1, "category": "native_finalization_failed", "count": 1}
    expected = "[moonshine-finalization-refusal] " + json.dumps(
        payload, separators=(",", ":"), sort_keys=True
    )
    assert found == [expected]
    assert dropped == 0
