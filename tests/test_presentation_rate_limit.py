"""A rate limit gives the presenter's one call exactly one more attempt (#728).

The stand-in service answers each request from a script, behind the parts of the model SDK that
the transport uses. Its errors carry what the SDK's own carry: a 429 is ``RateLimitError`` with
the answered headers and the body's ``error`` object, and a failure inside a stream is the plain
``APIError``, whatever its body says. No test waits for real seconds: the wait is recorded and
cut to nothing, except where a stop has to end it.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
import types
from collections.abc import Awaitable, Callable
from email.utils import formatdate
from types import SimpleNamespace
from typing import Any

import pytest

from hermes_realtime.integration import evidence_presentation as presenter
from hermes_realtime.integration import presentation_transport
from hermes_realtime.integration.native_web_evidence import NativeWebEvidence
from hermes_realtime.integration.presentation_transport import Presentation
from tests.test_native_web_evidence import (
    GENERATION,
    RUN_ID,
    _bind_run,
    _final_response,
    _final_turn,
    _install_fake_openai_models,
    _web_turn,
)
from tests.test_presentation_fits import _Owner, _passages
from tests.test_web_evidence_refusal_names import (
    LEAD,
    _answer,
    _codex_final,
    _codex_message,
    _codex_turn,
    _markers,
)

CHAT, CODEX = "chat_completions", "codex_responses"
KEY = "PRESENTATION_RATE_LIMIT_TEST_KEY"
REFUSED = '{"error": "policy_refused"}'
ANSWER = _answer(LEAD, "The retrieved report supports this result.", [0])

both_modes = pytest.mark.parametrize("mode", [CHAT, CODEX])


class APIError(Exception):
    def __init__(self, *, headers: dict[str, str] | None = None, body: object = None) -> None:
        super().__init__("private service text")
        self.body = body
        self.response = SimpleNamespace(headers=headers or {})


class RateLimitError(APIError):
    pass


class InternalServerError(APIError):
    pass


class APIConnectionError(APIError):
    pass


def _limited(retry_after: str | None = None, body: object = None) -> RateLimitError:
    return RateLimitError(
        headers={} if retry_after is None else {"retry-after": retry_after}, body=body)


class _Stream:
    """The events of one answered stream; an error among them is raised in its place."""

    def __init__(self, events: list[Any]) -> None:
        self.events = events

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> Any:
        if not self.events:
            raise StopAsyncIteration
        event = self.events.pop(0)
        if isinstance(event, Exception):
            raise event
        return event

    async def close(self) -> None:
        return None


def _answered(mode: str) -> Any:
    if mode == CHAT:
        return SimpleNamespace(choices=_final_response(ANSWER).choices, usage=None)
    terminal = SimpleNamespace(status="completed", usage=None, output=[_codex_message(ANSWER)])
    return _Stream([SimpleNamespace(type="response.completed", response=terminal)])


class _Service:
    """One scripted answer per request; more requests than answers fail the test."""

    def __init__(self, monkeypatch: Any, mode: str, *answers: Any) -> None:
        self.answers = list(answers)
        self.requests: list[dict[str, Any]] = []
        self.keys: list[str] = []
        self.waits: list[float] = []
        self.on_wait: Callable[[float], Awaitable[None]] | None = None
        self.on_request: Callable[[], None] = lambda: None
        self.presentation = Presentation({
            "provider": "test", "base_url": "https://example.com", "model": "test",
            "api_key_env": KEY, "api_mode": mode,
        })
        self.real_sleep = asyncio.sleep
        self._install(monkeypatch)

    def _install(self, monkeypatch: Any) -> None:
        service = self

        class Http:
            def __init__(self, **kwargs: Any) -> None:
                self.hooks = kwargs["event_hooks"]["request"]

            async def __aenter__(self) -> Any:
                return self

            async def __aexit__(self, *_args: Any) -> bool:
                return False

        class Client:
            def __init__(self, *, http_client: Any, api_key: str, **kwargs: Any) -> None:
                assert kwargs["max_retries"] == 0
                self.http, self.key = http_client, api_key
                self.chat = SimpleNamespace(completions=self)
                self.responses = self

            async def __aenter__(self) -> Any:
                return self

            async def __aexit__(self, *_args: Any) -> bool:
                return False

            async def create(self, **body: Any) -> Any:
                for hook in self.http.hooks:
                    await hook(SimpleNamespace(content=json.dumps(body).encode()))
                service.requests.append(body)
                service.keys.append(self.key)
                service.on_request()
                answer = service.answers.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                return answer

        async def sleep(seconds: float) -> None:
            service.waits.append(seconds)
            await (service.on_wait or service._no_wait)(seconds)

        monkeypatch.setenv(KEY, "first-key")
        monkeypatch.setattr(asyncio, "sleep", sleep)
        _install_fake_openai_models(monkeypatch)
        openai = sys.modules["openai"]
        for name, value in {"AsyncOpenAI": Client, "RateLimitError": RateLimitError}.items():
            monkeypatch.setattr(openai, name, value, raising=False)
        httpx, agent, headers = (
            types.ModuleType(name) for name in ("httpx", "agent", "agent.codex_headers"))
        httpx.AsyncClient = Http  # type: ignore[attr-defined]
        agent.__path__ = []  # type: ignore[attr-defined]
        headers.codex_cloudflare_headers = lambda *_a, **_k: {}  # type: ignore[attr-defined]
        for module in (httpx, agent, headers):
            monkeypatch.setitem(sys.modules, module.__name__, module)

    async def _no_wait(self, _seconds: float) -> None:
        await self.real_sleep(0)

    def observer(self) -> NativeWebEvidence:
        """A bound run that has searched the web and is about to present its answer."""
        observer = NativeWebEvidence(self.presentation, generation=GENERATION)
        task = asyncio.current_task()
        assert task is not None
        _bind_run(observer, task)
        _web_turn(observer)
        return observer

    async def complete(self, evidence: dict[str, Any], *, seconds: float = 60.0) -> Any:
        """The transport alone, with ``seconds`` left of the run's time."""
        owner = _Owner()
        deadline = owner.row["deadline"] = time.monotonic() + seconds
        catalog = ("https://example.com/a",)
        source_input = presenter.presentation_input("objective", catalog, _passages(catalog))
        try:
            return await self.presentation.complete(
                owner, "run", owner.row, source_input, evidence)
        finally:
            assert owner.row["presentation_active"] is None
            # Neither the wait nor the second attempt buys the run more time.
            assert owner.row["deadline"] == deadline


def _present(observer: NativeWebEvidence, mode: str) -> str:
    """The text Hermes would publish for the run's final answer."""
    if mode == CHAT:
        return str(_final_turn(observer, _final_response()).choices[0].message.content)
    native = _codex_final(_codex_message("Native draft."))
    return str(_codex_turn(observer, native).output[0].content[0].text)


def _report(observer: NativeWebEvidence) -> tuple[str, str | None]:
    report = json.loads(observer.reports[RUN_ID])
    return report["disposition"], report["reason"]


# -- one more attempt, and no third -------------------------------------------------------


@pytest.mark.asyncio
@both_modes
async def test_one_rate_limit_then_an_answer_delivers_exactly_one_answer(
    mode: str, monkeypatch: Any, capsys: Any,
) -> None:
    service = _Service(monkeypatch, mode, _limited(), _answered(mode))
    observer = service.observer()
    text = await asyncio.to_thread(_present, observer, mode)

    assert text.count(f"<voice>{LEAD}</voice>") == 1
    assert _report(observer) == ("presented", None)
    assert len(service.requests) == 2 and service.requests[0] == service.requests[1]
    assert service.waits == [2.0]
    assert observer.rows[RUN_ID]["presentation_active"] is None
    assert _markers(capsys) == []


@pytest.mark.asyncio
@both_modes
async def test_two_rate_limits_are_refused_with_the_same_reason_as_one(
    mode: str, monkeypatch: Any, capsys: Any,
) -> None:
    service = _Service(monkeypatch, mode, _limited(), _limited(), _answered(mode))
    observer = service.observer()

    assert await asyncio.to_thread(_present, observer, mode) == REFUSED
    assert _report(observer) == ("refused", "presentation_failed")
    assert len(service.requests) == 2 and len(service.waits) == 1
    [marker] = _markers(capsys)
    assert (marker["reason"], marker["error_class"], marker["cause"], marker["count"]) == (
        "presentation_failed", "RateLimitError", "none", 1)
    # The line says where it was refused, so a used second attempt is visible.
    assert marker["phase"] == "presentation-retry"


# A stream can report the same trouble after it was answered; that is not an answered 429.
_LIMIT_BODY = {"code": "rate_limit_exceeded", "type": "requests"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "answer", "error_class"), [
    (CHAT, InternalServerError(headers={"retry-after": "1"}), "InternalServerError"),
    (CODEX, InternalServerError(headers={"retry-after": "1"}), "InternalServerError"),
    (CHAT, APIConnectionError(), "APIConnectionError"),
    (CODEX, APIConnectionError(), "APIConnectionError"),
    (CODEX, [SimpleNamespace(type="response.created"), APIError(body=_LIMIT_BODY)], "other"),
    (CODEX, [SimpleNamespace(type="response.failed", response=SimpleNamespace(
        error=SimpleNamespace(**_LIMIT_BODY)))], "ValueError"),
], ids=["chat-500", "codex-500", "chat-dropped", "codex-dropped", "stream-error",
        "stream-failed"])
async def test_no_other_failure_gets_a_second_attempt(
    mode: str, answer: Any, error_class: str, monkeypatch: Any, capsys: Any,
) -> None:
    first = _Stream(list(answer)) if type(answer) is list else answer
    service = _Service(monkeypatch, mode, first, _answered(mode))
    observer = service.observer()

    assert await asyncio.to_thread(_present, observer, mode) == REFUSED
    assert _report(observer) == ("refused", "presentation_failed")
    assert len(service.requests) == 1 and service.waits == []
    [marker] = _markers(capsys)
    assert (marker["error_class"], marker["phase"]) == (error_class, "presentation")


# -- how long it waits --------------------------------------------------------------------


async def _waited(monkeypatch: Any, limited: RateLimitError) -> float:
    service = _Service(monkeypatch, CHAT, limited, _answered(CHAT))
    await service.complete({"wire_requests": 0}, seconds=3600)
    [seconds] = service.waits
    return seconds


@pytest.mark.asyncio
@pytest.mark.parametrize(("retry_after", "expected"), [
    ("7", 7.0), ("0.5", 0.5),
    # None of these is a wait: the short one stands in.
    (None, 2.0), ("", 2.0), ("0", 2.0), ("-5", 2.0), ("nan", 2.0), ("inf", 2.0),
    ("later", 2.0), ("Fri, 31 Dec 1999 23:59:59 GMT", 2.0),
    ("Fri, 99 Dec 2999 23:59:59 GMT", 2.0),
])
async def test_the_wait_is_retry_after_else_a_short_one(
    retry_after: str | None, expected: float, monkeypatch: Any,
) -> None:
    assert await _waited(monkeypatch, _limited(retry_after)) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    None, "text", [], {}, {"resets_at": None}, {"resets_at": True}, {"resets_at": "soon"},
    {"resets_at": 1}, {"resets_at": float("nan")},
    # A whole number too large to subtract from the clock.
    {"resets_at": 10 ** 400},
], ids=repr)
async def test_a_body_that_names_no_moment_ahead_changes_nothing(
    body: object, monkeypatch: Any,
) -> None:
    assert await _waited(monkeypatch, _limited(None, body)) == 2.0
    assert await _waited(monkeypatch, _limited("7", body)) == 7.0


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["date", "body", "both"])
async def test_a_named_moment_is_waited_for_and_the_later_one_wins(
    shape: str, monkeypatch: Any,
) -> None:
    started = time.time()
    moment = int(started) + 900
    date, body = formatdate(moment, usegmt=True), {"resets_at": moment}
    limited = {"date": _limited(date), "body": _limited(None, body),
               "both": _limited("7", body)}[shape]
    waited = await _waited(monkeypatch, limited)
    # Counted from the clock when it is read, which is somewhere inside this test. A date is
    # counted in whole microseconds.
    assert moment - time.time() - 0.001 < waited < moment - started + 0.001


@pytest.mark.asyncio
@both_modes
@pytest.mark.parametrize("named", ["whole-allowance", "quota-used-up", "digits", "short-wait"])
async def test_a_wait_that_does_not_fit_is_refused_at_once(
    named: str, mode: str, monkeypatch: Any, capsys: Any,
) -> None:
    limited = {
        "whole-allowance": _limited("120"),
        "quota-used-up": _limited(None, {
            "type": "usage_limit_reached", "resets_at": int(time.time()) + 3 * 3600}),
        "digits": _limited("9" * 400),
        "short-wait": _limited(),
    }[named]
    if named == "short-wait":
        monkeypatch.setattr(presentation_transport, "RATE_LIMIT_WAIT_SECONDS", 120.0)
    service = _Service(monkeypatch, mode, limited, _answered(mode))
    observer = service.observer()

    assert await asyncio.to_thread(_present, observer, mode) == REFUSED
    assert _report(observer) == ("refused", "presentation_failed")
    assert len(service.requests) == 1 and service.waits == []
    [marker] = _markers(capsys)
    assert (marker["error_class"], marker["phase"]) == ("RateLimitError", "presentation")


# -- a stop during the wait ---------------------------------------------------------------


@pytest.mark.asyncio
@both_modes
@pytest.mark.parametrize("ending", ["stop", "close", "cancel"])
async def test_a_stop_ends_the_wait_and_publishes_nothing(
    ending: str, mode: str, monkeypatch: Any, capsys: Any,
) -> None:
    service = _Service(monkeypatch, mode, _limited("60"), _answered(mode))
    waiting = threading.Event()

    async def really_wait(seconds: float) -> None:
        waiting.set()
        await service.real_sleep(seconds)

    service.on_wait = really_wait
    observer = service.observer()

    def turn() -> str:
        try:
            return _present(observer, mode)
        except asyncio.CancelledError:
            return "cancelled"

    presenting = asyncio.create_task(asyncio.to_thread(turn))
    assert await asyncio.to_thread(waiting.wait, 30)
    row = observer.rows[RUN_ID]
    active = row["presentation_active"]
    # The wait holds the run as a call does, so nothing retires or reports it meanwhile.
    assert active is not None and active["closing"] is False
    if ending == "stop":
        observer.stop(RUN_ID)
    elif ending == "close":
        observer.close()
    else:
        active["loop"].call_soon_threadsafe(active["task"].cancel)

    # Far below the 60 seconds asked for, so the wait did not run out.
    assert await asyncio.wait_for(presenting, 30) == "cancelled"
    assert len(service.requests) == 1 and service.waits == [60.0]
    assert (row["disposition"], row["reason"]) == ("refused", "closed")
    assert row["presentation_active"] is None and RUN_ID not in observer.reports
    [marker] = _markers(capsys)
    assert (marker["reason"], marker["error_class"], marker["phase"]) == (
        "closed", "CancelledError", "presentation")


@pytest.mark.asyncio
@both_modes
async def test_a_stop_as_the_rate_limit_arrives_starts_no_wait(
    mode: str, monkeypatch: Any,
) -> None:
    service = _Service(monkeypatch, mode, _limited(), _answered(mode))
    observer = service.observer()
    # The call is already over when the stop is handled, so there is nothing left to cancel.
    service.on_request = lambda: observer.stop(RUN_ID)

    assert await asyncio.to_thread(_present, observer, mode) == REFUSED
    assert _report(observer) == ("refused", "closed")
    assert len(service.requests) == 1 and service.waits == []


@pytest.mark.asyncio
@both_modes
async def test_a_stop_as_the_wait_runs_out_sends_no_second_request(
    mode: str, monkeypatch: Any,
) -> None:
    service = _Service(monkeypatch, mode, _limited(), _answered(mode))
    observer = service.observer()

    async def stopped_too_late_to_cancel(_seconds: float) -> None:
        observer.stop(RUN_ID)

    service.on_wait = stopped_too_late_to_cancel
    assert await asyncio.to_thread(_present, observer, mode) == REFUSED
    assert _report(observer) == ("refused", "closed")
    assert len(service.requests) == 1


# -- the second attempt stands on its own -------------------------------------------------


@pytest.mark.asyncio
@both_modes
async def test_evidence_describes_the_second_attempt_alone(mode: str, monkeypatch: Any) -> None:
    service = _Service(monkeypatch, mode, _limited(), _answered(mode))
    evidence: dict[str, Any] = {"wire_requests": 0, "source_sha256": "fixed"}
    between: dict[str, Any] = {}

    async def look(_seconds: float) -> None:
        between.update(evidence)

    service.on_wait = look
    await service.complete(evidence)

    assert between["wire_requests"] == 1 and "attempts" not in between
    assert evidence == between | {"attempts": 2}


@pytest.mark.asyncio
@both_modes
async def test_a_second_attempt_that_never_sends_shows_no_request_of_the_first(
    mode: str, monkeypatch: Any,
) -> None:
    service = _Service(monkeypatch, mode, _limited(), _answered(mode))
    evidence: dict[str, Any] = {"wire_requests": 0, "source_sha256": "fixed"}

    async def lose_the_key(_seconds: float) -> None:
        monkeypatch.delenv(KEY)

    service.on_wait = lose_the_key
    with pytest.raises(ValueError, match="^presentation-credential$"):
        await service.complete(evidence)
    assert evidence == {"wire_requests": 0, "source_sha256": "fixed", "attempts": 2}


@pytest.mark.asyncio
@both_modes
async def test_the_second_attempt_reads_the_credential_again(
    mode: str, monkeypatch: Any,
) -> None:
    service = _Service(monkeypatch, mode, _limited(), _answered(mode))

    async def renew_the_key(_seconds: float) -> None:
        monkeypatch.setenv(KEY, "second-key")

    service.on_wait = renew_the_key
    await service.complete({"wire_requests": 0})
    assert service.keys == ["first-key", "second-key"]


@pytest.mark.asyncio
@both_modes
async def test_a_credential_helper_runs_once_for_each_attempt(
    mode: str, monkeypatch: Any, tmp_path: Any,
) -> None:
    service = _Service(monkeypatch, mode, _limited(), _answered(mode))
    count, helper = tmp_path / "count", tmp_path / "helper.py"
    # Each run prints a key that counts the runs so far.
    helper.write_text(
        "import json, pathlib\n"
        f"path = pathlib.Path({str(count)!r})\n"
        "runs = int(path.read_text()) + 1 if path.exists() else 1\n"
        "path.write_text(str(runs))\n"
        "print(json.dumps({'access_token': f'key-{runs}', 'expires_in': 1}))\n")
    service.presentation = Presentation({
        "provider": "test", "base_url": "https://example.com", "model": "test",
        "key_cmd_argv": [sys.executable, "-I", "-B", str(helper)], "api_mode": mode})
    evidence: dict[str, Any] = {"wire_requests": 0}

    await service.complete(evidence)

    assert service.keys == ["key-1", "key-2"]
    assert evidence["attempts"] == 2 and evidence["credential_helper_settled"] is True
