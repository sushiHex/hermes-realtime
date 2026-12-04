from __future__ import annotations

import json

import pytest

from hermes_realtime.providers.codex_app_server import (
    CodexAppServerStreamingInference,
    _observe_dynamic_shape_refusal,
)


@pytest.mark.parametrize("site", ["admission", "routing"])
@pytest.mark.parametrize("change", ["supported", "unknown", "missing"])
@pytest.mark.parametrize("broken_sink", [False, True])
@pytest.mark.asyncio
async def test_actual_shape_boundaries_still_refuse_and_observe(
    site, change, broken_sink, monkeypatch, capsys,
):
    from tests.providers.test_codex_app_server import ManualDynamicCodexTransport

    inference = CodexAppServerStreamingInference(
        model="gpt-5.6-terra", effort="low", transport_factory=ManualDynamicCodexTransport,
    )
    failures = []
    rejected = []
    monkeypatch.setattr(
        inference, "_mark_turn_failure", lambda identity, error: failures.append(error),
    )
    monkeypatch.setattr(
        inference, "_mark_thread_failure", lambda identity, error: failures.append(error),
    )

    async def reject(*args, **kwargs):
        rejected.append(True)

    monkeypatch.setattr(inference, "_send_rejected_server_request", reject)
    params = {"threadId": "thread_test", "turnId": "turn_test", "callId": "call_test",
              "tool": "cancel_work", "arguments": {}, "namespace": "hermes"}
    if change == "supported":
        params["supportedResultFormat"] = "PRIVATE_INVALID_FORMAT"
    elif change == "unknown":
        params["PRIVATE_UNKNOWN_NAME"] = "PRIVATE_VALUE"
    else:
        del params["arguments"]
    if broken_sink:
        import hermes_realtime.providers.codex_app_server as module

        def fail(*args, **kwargs):
            raise OSError("PRIVATE_FAILURE")

        monkeypatch.setattr(module, "print", fail, raising=False)
    message = {"id": "request_test", "method": "item/tool/call", "params": params}
    if site == "admission":
        inference._admit_server_request(message)
    else:
        await inference._route_server_request(message)
        assert rejected == [True]
    assert len(failures) == 1
    assert str(failures[0]) == "Codex dynamic tool request shape is invalid"
    captured = capsys.readouterr()
    assert captured.out == ""
    if broken_sink:
        assert captured.err == ""
        return
    marker, payload = captured.err.strip().split(" ", 1)
    assert marker == "[codex-dynamic-shape]"
    assert json.loads(payload) == {
        "version": 1, "site": site,
        "requiredPresentMask": 15 if change == "missing" else 31,
        "namespacePresent": True,
        "supportedResultFormat": "other_string" if change == "supported" else "absent",
        "unknownKeyCount": 1 if change == "unknown" else 0,
    }
    assert "PRIVATE" not in captured.err


@pytest.mark.parametrize("value, category", [
    (None, "null"), ("structuredContent", "structured_content"),
    ("PRIVATE_VALUE", "other_string"), ({"PRIVATE_KEY": "PRIVATE_VALUE"}, "other_type"),
])
def test_shape_diagnostic_never_serializes_values(value, category, capsys):
    class Hostile:
        def __str__(self):
            raise AssertionError("must not stringify")

        def __repr__(self):
            raise AssertionError("must not represent")

    _observe_dynamic_shape_refusal(
        {"supportedResultFormat": value, "arguments": Hostile(), "PRIVATE_KEY": Hostile()},
        site="routing",
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.err.split(" ", 1)[1])
    assert payload["supportedResultFormat"] == category
    assert payload["unknownKeyCount"] == 1
    assert "PRIVATE" not in captured.err
    assert captured.out == ""


def test_diagnostic_failure_does_not_replace_original_refusal(monkeypatch):
    import hermes_realtime.providers.codex_app_server as module

    def fail(*args, **kwargs):
        raise OSError("PRIVATE_FAILURE")

    monkeypatch.setattr(module, "print", fail, raising=False)
    _observe_dynamic_shape_refusal({}, site="admission")


def test_invalid_diagnostic_site_is_silent(capsys):
    _observe_dynamic_shape_refusal({}, site="PRIVATE_SITE")
    assert capsys.readouterr() == ("", "")


@pytest.mark.asyncio
async def test_valid_request_emits_no_shape_diagnostic(capsys):
    import asyncio

    from tests.providers.test_codex_app_server import (
        FakeWorkToolHandler,
        ManualDynamicCodexTransport,
        _assert_proposal,
        _collect_stream,
    )

    transport = ManualDynamicCodexTransport()
    handler = FakeWorkToolHandler()
    inference = CodexAppServerStreamingInference(
        model="gpt-5.6-terra", effort="low", transport_factory=lambda: transport,
        request_timeout_seconds=1,
    )
    inference.bind_work_tools(handler)
    stream = asyncio.create_task(_collect_stream(inference, "turn_valid_shape"))
    try:
        await asyncio.wait_for(transport.turn_started.get(), timeout=0.5)
        await transport.start_item()
        await transport.request_tool(request_id="valid_shape_request")
        response = await asyncio.wait_for(transport.tool_responses.get(), timeout=0.5)
        await transport.complete_item(response)
        await transport.complete_turn(delta="Handled.")
        _assert_proposal(await asyncio.wait_for(stream, timeout=0.5), inference)
        assert handler.starts == handler.cancels == handler.exact_cancels == []
    finally:
        await inference.close()
    assert "[codex-dynamic-shape]" not in capsys.readouterr().err


def test_unknown_count_is_saturated(capsys):
    _observe_dynamic_shape_refusal({str(i): None for i in range(65536)}, site="routing")
    assert json.loads(capsys.readouterr().err.split(" ", 1)[1])["unknownKeyCount"] == 65535


@pytest.mark.parametrize("format_value", [None, "structuredContent"])
@pytest.mark.asyncio
async def test_schema_supported_optional_result_format_preserves_proposal(format_value, capsys):
    import asyncio

    from tests.providers.test_codex_app_server import (
        FakeWorkToolHandler,
        ManualDynamicCodexTransport,
        _assert_proposal,
        _collect_stream,
    )

    class SchemaTransport(ManualDynamicCodexTransport):
        async def receive(self):
            message = await super().receive()
            if message.get("method") == "item/tool/call":
                message["params"]["supportedResultFormat"] = format_value
            return message

    transport = SchemaTransport()
    handler = FakeWorkToolHandler()
    inference = CodexAppServerStreamingInference(
        model="gpt-5.6-terra", effort="low", transport_factory=lambda: transport,
        request_timeout_seconds=1,
    )
    inference.bind_work_tools(handler)
    stream = asyncio.create_task(_collect_stream(inference, "turn_supported_format"))
    try:
        await asyncio.wait_for(transport.turn_started.get(), timeout=0.5)
        await transport.start_item()
        await transport.request_tool(request_id="supported_format_request")
        response = await asyncio.wait_for(transport.tool_responses.get(), timeout=0.5)
        # Legacy response remains legal when structuredContent is merely supported.
        assert set(response["result"]) == {"contentItems", "success"}
        assert response["result"]["success"] is True
        await transport.complete_item(response)
        await transport.complete_turn(delta="Handled.")
        _assert_proposal(await asyncio.wait_for(stream, timeout=0.5), inference)
        assert handler.starts == handler.cancels == handler.exact_cancels == []
    finally:
        await inference.close()
        await asyncio.gather(stream, return_exceptions=True)
    assert "[codex-dynamic-shape]" not in capsys.readouterr().err


@pytest.mark.parametrize("site", ["admission", "routing"])
@pytest.mark.parametrize("value", [True, False, 0, 1, [], {}, "", "json", "STRUCTUREDCONTENT"])
def test_invalid_result_format_is_strictly_rejected(site, value):
    from hermes_realtime.providers.codex_app_server import _validate_dynamic_request_shape

    params = {"threadId": "t", "turnId": "u", "callId": "c", "tool": "cancel_work",
              "arguments": {}, "namespace": "hermes", "supportedResultFormat": value}
    with pytest.raises(RuntimeError, match="dynamic tool request shape is invalid"):
        _validate_dynamic_request_shape(params, site=site)


def test_missing_stderr_never_writes_marker_to_stdout(monkeypatch, capsys):
    import hermes_realtime.providers.codex_app_server as module

    with monkeypatch.context() as scoped:
        scoped.setattr(module.sys, "stderr", None)
        _observe_dynamic_shape_refusal({}, site="routing")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
