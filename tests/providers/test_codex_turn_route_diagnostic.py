"""Content-free turn routing observations; no provider process is opened."""

import asyncio
import json

import pytest
from test_codex_app_server import (
    DelayedTurnStartCodexTransport,
    DynamicStartCodexTransport,
    FakeCodexTransport,
    FakeWorkToolHandler,
    _snapshot,
)

from hermes_realtime.conversation.task_status import HostSpeechRequest
from hermes_realtime.providers.codex_app_server import CodexAppServerStreamingInference
from scripts.lookup_backend_logs import CappedCapture


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["silent", "text", "status"])
async def test_turn_route_distinguishes_silence_text_and_host_status(route, capsys, tmp_path):
    private = "Synthetic private wording."
    transport = (
        DynamicStartCodexTransport(tool="task_status", arguments={}, assistant_delta=private)
        if route == "status"
        else FakeCodexTransport(assistant_delta=private if route == "text" else "")
    )
    inference = CodexAppServerStreamingInference(
        model="gpt-5.6-terra", effort="low", transport_factory=lambda: transport,
    )
    handler = FakeWorkToolHandler()
    inference.bind_work_tools(handler)
    try:
        parts = [part async for part in inference.stream(_snapshot(), turn_id="turn_private")]
        expected = ([HostSpeechRequest()] if route == "status"
                    else [private] if route == "text" else [])
        assert parts == expected
        assert handler.starts == handler.cancels == handler.exact_cancels == []
    finally:
        await inference.close()
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = [line for line in captured.err.splitlines()
             if line.startswith("[codex-turn-route] ")]
    assert len(lines) == 1
    marker = json.loads(lines[0].removeprefix("[codex-turn-route] "))
    assert marker == {
        "version": 1,
        "selection": "task_status" if route == "status" else "none",
        "statusReady": route == "status",
        "hostStatusRequests": int(route == "status"),
        "hostCancelRequests": 0,
        "hostProposals": 0,
        "textSegments": int(route == "text"),
        "suppressedDeltas": 0,
        "terminalObserved": True,
        "cancelled": False,
    }
    assert private not in lines[0] and "turn_private" not in lines[0]
    raw = (lines[0] + "\n").encode()
    capture = CappedCapture(tmp_path / "raw.private.log", limit=1)
    capture.feed(raw[:17])
    capture.feed(raw[17:])
    facts = capture.finish()
    (tmp_path / "raw.private.log").unlink()
    assert facts["codex_turn_routes"] == [marker]
    assert facts["codex_turn_routes_dropped"] == 0


@pytest.mark.asyncio
async def test_opening_cancellation_observes_final_resolved_active_turn(capsys):
    transport = DelayedTurnStartCodexTransport()
    inference = CodexAppServerStreamingInference(
        model="gpt-5.6-terra", effort="low", transport_factory=lambda: transport,
    )
    inference.bind_work_tools(FakeWorkToolHandler())

    async def consume():
        return [part async for part in inference.stream(_snapshot(), turn_id="turn_opening")]

    consumer = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(transport.turn_start_sent.wait(), 1)
        consumer.cancel()
        await transport.release_turn_start()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(consumer, 1)
        assert [message.get("method") for message in transport.sent].count("turn/interrupt") == 1
    finally:
        await inference.close()
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = [line for line in captured.err.splitlines()
             if line.startswith("[codex-turn-route] ")]
    assert len(lines) == 1
    marker = json.loads(lines[0].removeprefix("[codex-turn-route] "))
    assert marker["cancelled"] is True
    assert marker["selection"] == "none" and marker["textSegments"] == 0
