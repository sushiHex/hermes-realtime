"""Scoped interpreter binding and bounded transport refusal diagnostics."""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "scripts/lookup_backend_gateway.py"


def interpreter_binding(actual, selected, install):
    tree = ast.parse(SOURCE.read_text())
    values = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.keyword) and node.arg == "interpreterExact"
    ]
    assert len(values) == 1
    expression = ast.Expression(values[0])
    return eval(
        compile(expression, str(SOURCE), "eval"),
        {
            "Path": Path,
            "sys": SimpleNamespace(executable=str(actual)),
            "manifest": {"hermes_python": str(selected)},
            "INSTALL": install,
        },
    )


def test_gateway_binds_selected_external_interpreter(tmp_path):
    selected = tmp_path / "separate-env/Scripts/python.exe"
    assert interpreter_binding(selected, selected, tmp_path / "hermes")


def test_default_clone_path_does_not_replace_selected_interpreter(tmp_path):
    install = tmp_path / "hermes"
    assert not interpreter_binding(
        install / "venv/Scripts/python.exe", tmp_path / "separate-env/Scripts/python.exe", install
    )


def test_matching_clone_interpreter_remains_supported(tmp_path):
    install = tmp_path / "hermes"
    selected = install / "venv/Scripts/python.exe"
    assert interpreter_binding(selected, selected, install)


def gateway():
    spec = importlib.util.spec_from_file_location("lookup_gateway_boundary", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metadata_config(base="https://chatgpt.com/backend-api/codex", mode="codex_responses"):
    return {"model": {"provider": "custom", "default": "cloud-model", "base_url": base,
                      "api_mode": mode},
            "plugins": {"entries": {"ordinary-lookup-experimental": {"settings": {
                "presentation": {"provider": "custom", "model": "cloud-model",
                                 "base_url": base, "api_mode": mode}}}}}}


def test_responses_gateway_binds_only_native_metadata_paths():
    base = "https://chatgpt.com/backend-api/codex"
    assert gateway().metadata_urls_from_config(metadata_config()) == frozenset({
        base + "/models", base + "/v1/models",
    })


@pytest.mark.parametrize("field,value", [
    ("provider", "foreign"), ("model", "foreign"), ("base_url", "https://foreign.invalid"),
    ("api_mode", "chat_completions"),
])
def test_responses_gateway_requires_same_native_presentation_route(field, value):
    config = metadata_config()
    presentation = config["plugins"]["entries"]["ordinary-lookup-experimental"]["settings"]
    presentation["presentation"][field] = value
    with pytest.raises(RuntimeError, match="metadata_route_mismatch"):
        gateway().metadata_urls_from_config(config)


@pytest.mark.parametrize("base,mode", [
    ("https://foreign.invalid", "codex_responses"),
    ("https://chatgpt.com/backend-api/codex", "codex_app_server"),
    ("http://127.0.0.1:11441/v1", "codex_app_server"),
    ("https://chatgpt.com/backend-api/codex?secret=1", "codex_responses"),
])
def test_responses_gateway_refuses_unsupported_route(base, mode):
    with pytest.raises(RuntimeError, match="metadata_route_refused"):
        gateway().metadata_urls_from_config(metadata_config(base, mode))


def witness():
    return {
        "searchRequests": 0,
        "extractRequests": 0,
        "transportRefused": False,
        "transportResponses": [],
    }


def marker(output):
    lines = output.splitlines()
    assert len(lines) == 1 and len(lines[0].encode()) < 1024
    prefix = "[lookup-transport-refusal] "
    assert lines[0].startswith(prefix)
    return json.loads(lines[0][len(prefix) :])


def test_transport_refusal_emits_one_private_safe_marker(capsys):
    module, state = gateway(), witness()
    request = SimpleNamespace(url="https://private.invalid/secret", method="GET", body=None)
    send = module.bounded_exa_send(
        lambda *_a, **_k: pytest.fail("must not forward"),
        state,
        set(),
        lambda: None,
        SimpleNamespace(),
    )
    with pytest.raises(RuntimeError, match="metadata_request_refused"):
        send(None, request)
    output = capsys.readouterr().out
    assert "private.invalid" not in output and "secret" not in output
    observed = marker(output)
    assert observed["category"] == "metadata_request_refused"
    assert observed["denialCount"] == 1 and observed["forwarded"] is False
    assert state["transportRefused"] is True


def test_transport_refusal_marker_survives_private_save_failure(capsys):
    module, state = gateway(), witness()

    def save():
        raise OSError("private-path-must-not-print")

    send = module.bounded_exa_send(
        lambda *_a, **_k: pytest.fail("must not forward"), state, set(), save, SimpleNamespace()
    )
    with pytest.raises(OSError):
        send(None, SimpleNamespace(url="https://private.invalid/", method="GET", body=None))
    output = capsys.readouterr().out
    assert "private-path" not in output
    assert marker(output)["category"] == "metadata_request_refused"


def test_success_does_not_emit_refusal_marker(capsys):
    module, state = gateway(), witness()
    response = SimpleNamespace(
        status_code=200, raw=SimpleNamespace(read=lambda *_a, **_k: b"{}"), close=lambda: None
    )
    session = SimpleNamespace(
        get_adapter=lambda _: SimpleNamespace(max_retries=SimpleNamespace(total=0))
    )
    url = "http://127.0.0.1:12345/v1/models"
    send = module.bounded_exa_send(
        lambda *_a, **_k: response, state, set(), lambda: None, SimpleNamespace(), frozenset({url})
    )
    assert send(session, SimpleNamespace(url=url, method="GET", body=None)) is response
    assert capsys.readouterr().out == ""
    assert state["transportRefused"] is False


def test_overflow_refusal_has_fixed_marker_and_preserves_private_cap(capsys):
    module, state = gateway(), witness()
    state.update(transportDenials=[{} for _ in range(8)], transportDenialCount=8)
    send = module.bounded_exa_send(
        lambda *_a, **_k: pytest.fail("must not forward"),
        state,
        set(),
        lambda: None,
        SimpleNamespace(),
    )
    with pytest.raises(RuntimeError):
        send(None, SimpleNamespace(url="https://private.invalid/", method="GET", body=None))
    observed = marker(capsys.readouterr().out)
    assert observed["category"] == "denial_overflow" and observed["denialCount"] == 9
    assert len(state["transportDenials"]) == 8 and state["transportDenialsTruncated"]


def test_policy_diagnostic_retains_only_closed_scalars_and_preserves_stdout():
    module, state, delegate, saved = gateway(), witness(), io.StringIO(), []
    tee = module.PolicyDiagnosticTee(delegate, state, lambda: saved.append(json.dumps(state)))
    event = {"category": "refused", "stage": "retrieval",
             "rejection": "retrieval-required", "calls": 0, "wire_requests": 0,
             "failure_kind": "ValueError",
             "body": "synthetic-private-value", "source_sha256": "synthetic-private-value"}
    raw = "synthetic-private-value\n[lookup-presentation] " + json.dumps(event) + "\n"
    assert tee.write(raw) == len(raw)
    tee.flush()
    assert delegate.getvalue() == raw
    diagnostic = state["policyDiagnostics"]
    assert diagnostic["events"] == [{key: value for key, value in event.items()
                                     if key not in {"body", "source_sha256"}}]
    assert saved and all("synthetic-private-value" not in value for value in saved)


def test_policy_diagnostic_keeps_a_second_attempt_and_adds_none():
    module, state = gateway(), witness()
    tee = module.PolicyDiagnosticTee(io.StringIO(), state, lambda: None)
    once = {"category": "presented", "stage": "complete", "calls": 1, "wire_requests": 1}
    for event in (once, {**once, "attempts": 2}):
        tee.write("[lookup-presentation] " + json.dumps(event) + "\n")
    assert state["policyDiagnostics"]["events"] == [once, {**once, "attempts": 2}]


@pytest.mark.parametrize("changes", [
    {"stage": "synthetic-private-value"}, {"calls": True}, {"calls": 1.5},
    {"calls": -1}, {"calls": 1000000001}, {"response_refusal": "synthetic-private-value"},
])
def test_policy_diagnostic_rejects_non_schema_values(changes):
    module, state = gateway(), witness()
    tee = module.PolicyDiagnosticTee(io.StringIO(), state, lambda: None)
    event = {"category": "refused", "stage": "source", **changes}
    tee.write("[lookup-presentation] " + json.dumps(event) + "\n")
    assert state["policyDiagnostics"]["events"] == []
    assert state["policyDiagnostics"]["invalid"] == 1
    assert "synthetic-private-value" not in json.dumps(state)


def test_policy_diagnostic_bounds_line_before_buffering_and_resynchronizes():
    module, state = gateway(), witness()
    tee = module.PolicyDiagnosticTee(io.StringIO(), state, lambda: None)
    tee.write("[lookup-presentation] " + "x" * 8192)
    assert len(tee._lines.pending) <= 8192
    tee.write("synthetic-private-value\n")
    tee.write('[lookup-presentation] {"category":"refused","stage":"source"}\n')
    diagnostic = state["policyDiagnostics"]
    assert diagnostic["oversized"] == 1 and diagnostic["invalid"] == 0
    assert diagnostic["events"] == [{"category": "refused", "stage": "source"}]


def test_policy_diagnostic_bounds_events_and_reports_truncation_thread_safely():
    module, state = gateway(), witness()
    tee = module.PolicyDiagnosticTee(io.StringIO(), state, lambda: None)
    line = '[lookup-presentation] {"category":"refused","stage":"source"}\n'
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(tee.write, [line] * 20))
    diagnostic = state["policyDiagnostics"]
    assert len(diagnostic["events"]) == 16
    assert diagnostic["observed"] == 20 and diagnostic["truncated"] == 4


def test_policy_diagnostic_save_failure_cannot_replace_stream_behavior():
    module, state, delegate = gateway(), witness(), io.StringIO()
    def save():
        raise OSError("synthetic-private-value")
    tee = module.PolicyDiagnosticTee(delegate, state, save)
    line = '[lookup-presentation] {"category":"refused","stage":"source"}\n'
    assert tee.write(line) == len(line)
    tee.flush()
    assert delegate.getvalue() == line
    # One failed save for the first stdout-kind sighting, one for the marker event.
    assert state["policyDiagnostics"]["saveFailures"] == 2
    assert "synthetic-private-value" not in json.dumps(state)


def test_policy_diagnostic_keeps_separate_threads_fragmented_marker_lines():
    module, state = gateway(), witness()
    tee = module.PolicyDiagnosticTee(io.StringIO(), state, lambda: None)
    barrier = threading.Barrier(2)
    def emit(stage):
        tee.write('[lookup-presentation] ' + json.dumps({"category": "refused", "stage": stage}))
        barrier.wait(timeout=5)
        tee.write("\n")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(emit, ["source", "catalog"]))
    diagnostic = state["policyDiagnostics"]
    assert diagnostic["invalid"] == 0
    assert {event["stage"] for event in diagnostic["events"]} == {"source", "catalog"}


def test_policy_diagnostic_rejects_duplicate_json_keys():
    module, state = gateway(), witness()
    tee = module.PolicyDiagnosticTee(io.StringIO(), state, lambda: None)
    tee.write('[lookup-presentation] {"category":"refused","category":"presented",'
              '"stage":"source"}\n')
    assert state["policyDiagnostics"]["events"] == []
    assert state["policyDiagnostics"]["invalid"] == 1


def test_policy_diagnostic_saturates_counters():
    module, state = gateway(), witness()
    tee = module.PolicyDiagnosticTee(io.StringIO(), state, lambda: None)
    state["policyDiagnostics"]["observed"] = 1000000
    tee.write('[lookup-presentation] {"category":"refused","stage":"source"}\n')
    assert state["policyDiagnostics"]["observed"] == 1000000
    assert len(state["policyDiagnostics"]["events"]) == 1


MARKER = '[lookup-presentation] {"category":"refused","stage":"source"}'
STDOUT_KINDS = ("tee", "routing-proxy-tee", "routing-proxy-other", "other")


class _ThreadRoutingStream:
    """Synthetic stand-in for Hermes's per-thread routing proxy (passthrough only)."""

    def __init__(self, passthrough):
        self._passthrough = passthrough

    def write(self, data):
        return self._passthrough.write(data)

    def flush(self):
        return self._passthrough.flush()


def marker_lines(state):
    return {key: value for key, value in state["policyDiagnostics"]["markerLines"].items()
            if value}


def stdout_writes(state):
    return {key: value for key, value in state["policyDiagnostics"]["stdoutWrites"].items()
            if value}


def test_stdout_witness_counts_marker_at_line_start_through_tee():
    module, state, delegate = gateway(), witness(), io.StringIO()
    tee = module.PolicyDiagnosticTee(delegate, state, lambda: None)
    with redirect_stdout(tee):
        print(MARKER, flush=True)
    assert delegate.getvalue() == MARKER + "\n"
    assert marker_lines(state) == {"line-start:tee": 1}
    assert stdout_writes(state) == {"tee": 2}
    assert state["policyDiagnostics"]["observed"] == 1


def test_stdout_witness_counts_marker_after_unterminated_same_thread_text():
    module, state, delegate, saved = gateway(), witness(), io.StringIO(), []
    tee = module.PolicyDiagnosticTee(delegate, state, lambda: saved.append(json.dumps(state)))
    with redirect_stdout(tee):
        print("synthetic-private-value", end="", flush=True)
        print(MARKER, flush=True)
    assert delegate.getvalue() == "synthetic-private-value" + MARKER + "\n"
    assert marker_lines(state) == {"after-text:tee": 1}
    assert json.loads(saved[-1])["policyDiagnostics"]["markerLines"]["after-text:tee"] == 1
    diagnostic = state["policyDiagnostics"]
    assert diagnostic["observed"] == 0 and diagnostic["invalid"] == 0
    assert all("synthetic-private-value" not in value for value in [*saved, json.dumps(state)])


def test_stdout_witness_names_routing_proxy_whose_passthrough_is_the_tee():
    module, state, delegate, saved = gateway(), witness(), io.StringIO(), []
    tee = module.PolicyDiagnosticTee(delegate, state, lambda: saved.append(json.dumps(state)))
    with redirect_stdout(tee):
        sys.stdout = _ThreadRoutingStream(tee)
        print("synthetic-private-value", flush=True)
        assert json.loads(saved[-1])["policyDiagnostics"]["stdoutWrites"][
            "routing-proxy-tee"] == 1
        print(MARKER, flush=True)
    assert delegate.getvalue() == "synthetic-private-value\n" + MARKER + "\n"
    assert marker_lines(state) == {"line-start:routing-proxy-tee": 1}
    assert stdout_writes(state) == {"routing-proxy-tee": 4}
    assert state["policyDiagnostics"]["observed"] == 1
    assert all("synthetic-private-value" not in value for value in saved)


def test_stdout_witness_separates_proxy_over_another_stream_and_other_stdout():
    module, state = gateway(), witness()
    tee = module.PolicyDiagnosticTee(io.StringIO(), state, lambda: None)
    with redirect_stdout(_ThreadRoutingStream(io.StringIO())):
        tee.write(MARKER + "\n")
    with redirect_stdout(io.StringIO()):
        tee.write(MARKER + "\n")
    assert marker_lines(state) == {"line-start:routing-proxy-other": 1, "line-start:other": 1}
    assert stdout_writes(state) == {"routing-proxy-other": 1, "other": 1}


def test_stdout_witness_records_nothing_for_a_write_that_bypasses_the_tee():
    module, state, delegate = gateway(), witness(), io.StringIO()
    tee = module.PolicyDiagnosticTee(delegate, state, lambda: None)
    with redirect_stdout(tee):
        print(MARKER, file=delegate, flush=True)
        sys.stdout = io.StringIO()
        print(MARKER, flush=True)
    assert delegate.getvalue() == MARKER + "\n"
    assert marker_lines(state) == {} and stdout_writes(state) == {}
    assert state["policyDiagnostics"]["observed"] == 0


def test_stdout_witness_keys_are_fixed_and_saturate():
    module, state = gateway(), witness()
    tee = module.PolicyDiagnosticTee(io.StringIO(), state, lambda: None)
    diagnostic = state["policyDiagnostics"]
    assert diagnostic["version"] == 2
    assert set(diagnostic["stdoutWrites"]) == set(STDOUT_KINDS)
    assert set(diagnostic["markerLines"]) == {
        f"{position}:{kind}" for position in ("line-start", "after-text")
        for kind in STDOUT_KINDS
    }
    diagnostic["stdoutWrites"]["other"] = 1000000
    diagnostic["markerLines"]["line-start:other"] = 1000000
    tee.write(MARKER + "\n")
    assert diagnostic["stdoutWrites"]["other"] == 1000000
    assert diagnostic["markerLines"]["line-start:other"] == 1000000


def test_cloud_metadata_lane_preserves_native_fallback_and_two_request_limit(capsys):
    module, state, calls = gateway(), witness(), []
    allowed = module.metadata_urls_from_config(metadata_config())
    response = SimpleNamespace(
        status_code=404, raw=SimpleNamespace(read=lambda *_a, **_k: b"{}"), close=lambda: None,
    )
    session = SimpleNamespace(
        get_adapter=lambda _: SimpleNamespace(max_retries=SimpleNamespace(total=0)),
    )

    def forward(_session, request, **kwargs):
        calls.append(request.url)
        assert kwargs == {"allow_redirects": False, "stream": True,
                          "timeout": (5, 10), "proxies": {}}
        return response

    send = module.bounded_exa_send(
        forward, state, set(), lambda: None, SimpleNamespace(), allowed,
    )
    for url in sorted(allowed):
        assert send(session, SimpleNamespace(url=url, method="GET", body=None)) is response
    assert len(calls) == state["metadataRequests"] == 2
    assert state["transportRefused"] is False
    assert [row["httpStatus"] for row in state["transportResponses"]] == [404, 404]
    with pytest.raises(RuntimeError, match="metadata_request_refused"):
        send(session, SimpleNamespace(url=sorted(allowed)[0], method="GET", body=None))
    assert len(calls) == 2
    assert marker(capsys.readouterr().out)["forwarded"] is False


@pytest.mark.parametrize("url", [
    "https://chatgpt.com/backend-api/codex/models?extra=1",
    "https://chatgpt.com/backend-api/codex/models/other",
    "https://chatgpt.com.attacker.invalid/backend-api/codex/models",
])
def test_cloud_metadata_lane_refuses_neighboring_urls(url):
    module, state = gateway(), witness()
    send = module.bounded_exa_send(
        lambda *_a, **_k: pytest.fail("must not forward"), state, set(), lambda: None,
        SimpleNamespace(), module.metadata_urls_from_config(metadata_config()),
    )
    with pytest.raises(RuntimeError, match="metadata_request_refused"):
        send(None, SimpleNamespace(url=url, method="GET", body=None))


def _search_send_case(module, witness_state, wire_state, *, proof_caps, body_query=None):
    request_query = wire_state.search["query"] if body_query is None else body_query
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "web_search_exa", "arguments": {
                           "query": request_query, "numResults": wire_state.search["limit"]}}})
    response = SimpleNamespace(
        status_code=200,
        raw=SimpleNamespace(read=lambda *_a, **_k: b"{}"),
        close=lambda: None,
    )
    forwarded = []

    def original(_session, _request, **_kwargs):
        forwarded.append(True)
        return response

    send = module.bounded_exa_send(
        original, witness_state, set(), lambda: None, wire_state, proof_caps=proof_caps,
    )
    result = send(None, SimpleNamespace(
        url="https://mcp.exa.ai/mcp", method="POST", body=body,
    ), timeout=30)
    return result, forwarded


def test_proof_profile_retains_process_wide_search_cap():
    module, state, wire = gateway(), witness(), SimpleNamespace()
    for index in range(5):
        wire.search = {"query": f"query-{index}", "limit": 5, "spent": False}
        result, forwarded = _search_send_case(module, state, wire, proof_caps=True)
        assert forwarded == [True] and result.status_code == 200
    wire.search = {"query": "sixth", "limit": 5, "spent": False}
    with pytest.raises(RuntimeError, match="exa_search_binding_refused"):
        _search_send_case(module, state, wire, proof_caps=True)
    assert state["searchRequests"] == 5


def test_transport_profile_keeps_proof_caps_defaulted_only_to_proof_mode():
    select_caps = gateway().proof_caps_enabled
    assert select_caps("proof") is True
    assert select_caps("interactive") is False
    with pytest.raises(ValueError, match="transport_profile_invalid"):
        select_caps("unknown")


def test_proof_profile_retains_process_wide_extract_cap():
    module, state, wire = gateway(), witness(), SimpleNamespace()
    allowed = {f"https://source-{index}.invalid/page" for index in range(4)}
    send = module.bounded_exa_send(
        lambda *_a, **_k: SimpleNamespace(
            status_code=200,
            raw=SimpleNamespace(read=lambda *_args, **_kwargs: b"{}"),
            close=lambda: None,
        ),
        state, allowed, lambda: None, wire, proof_caps=True,
    )
    for index in range(3):
        url = f"https://source-{index}.invalid/page"
        wire.extract = {"urls": {url}, "spent": set()}
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": "web_fetch_exa", "arguments": {"urls": [url]}}})
        send(None, SimpleNamespace(url="https://mcp.exa.ai/mcp", method="POST", body=body),
             timeout=30)
    url = "https://source-3.invalid/page"
    wire.extract = {"urls": {url}, "spent": set()}
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "web_fetch_exa", "arguments": {"urls": [url]}}})
    with pytest.raises(RuntimeError, match="exa_extract_binding_refused"):
        send(None, SimpleNamespace(url="https://mcp.exa.ai/mcp", method="POST", body=body),
             timeout=30)
    assert state["extractRequests"] == 3


def test_interactive_profile_ignores_old_process_total_but_keeps_query_binding():
    module, state, wire = gateway(), witness(), SimpleNamespace()
    # A prior run can exhaust the proof-only process total; each active provider call still
    # binds its exact query and one send. Per-run policy budgets remain plugin-owned.
    state["searchRequests"] = 5
    wire.search = {"query": "first-run", "limit": 5, "spent": False}
    result, forwarded = _search_send_case(module, state, wire, proof_caps=False)
    assert forwarded == [True] and result.status_code == 200
    assert state["searchRequests"] == 6

    wire.search = {"query": "second-run", "limit": 5, "spent": False}
    result, forwarded = _search_send_case(module, state, wire, proof_caps=False)
    assert forwarded == [True] and result.status_code == 200
    assert state["searchRequests"] == 7

    wire.search = {"query": "second-run", "limit": 5, "spent": False}
    with pytest.raises(RuntimeError, match="exa_search_binding_refused"):
        _search_send_case(module, state, wire, proof_caps=False, body_query="first-run")
    assert state["searchRequests"] == 7


_UNICODE_SAMPLE = "Rayleigh’s “blue” sky — 5 °C… ‘ok’"


def _exa_sse_body(text):
    envelope = {"jsonrpc": "2.0", "id": 1,
                "result": {"content": [{"type": "text", "text": text}]}}
    return ("event: message\ndata: " + json.dumps(envelope, ensure_ascii=False)
            + "\n\n").encode("utf-8")


def _first_sse_text(body):
    for line in body.splitlines():
        if line.startswith("data: "):
            return json.loads(line[len("data: "):])["result"]["content"][0]["text"]
    raise AssertionError("no SSE data line")


def _search_send_response(response):
    module, state, wire = gateway(), witness(), SimpleNamespace()
    wire.search = {"query": "sample", "limit": 5, "spent": False}
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "web_search_exa", "arguments": {
                           "query": "sample", "numResults": 5}}})
    send = module.bounded_exa_send(
        lambda _session, _request, **_kwargs: response, state, set(), lambda: None, wire,
    )
    return send(None, SimpleNamespace(url="https://mcp.exa.ai/mcp", method="POST", body=body),
                timeout=30)


class _UndeclaredEventStreamResponse:
    """requests.Response decode semantics for an Exa SSE body without a charset."""

    def __init__(self, body):
        self.status_code = 200
        self.headers = {"Content-Type": "text/event-stream"}
        # requests.utils.get_encoding_from_headers: undeclared text/* -> ISO-8859-1.
        self.encoding = "ISO-8859-1"
        self.raw = SimpleNamespace(read=lambda *_a, **_k: body)

    def close(self):
        return None

    @property
    def text(self):
        return str(self._content, self.encoding, errors="replace")


def test_exa_event_stream_text_decodes_utf8_punctuation_exactly():
    result = _search_send_response(_UndeclaredEventStreamResponse(_exa_sse_body(_UNICODE_SAMPLE)))
    assert _first_sse_text(result.text) == _UNICODE_SAMPLE


def test_exa_event_stream_preserves_punctuation_through_real_requests_response():
    requests = pytest.importorskip("requests")
    from requests.structures import CaseInsensitiveDict
    from requests.utils import get_encoding_from_headers

    def response(body):
        value = requests.Response()
        value.status_code = 200
        value.headers = CaseInsensitiveDict({"Content-Type": "text/event-stream"})
        value.encoding = get_encoding_from_headers(value.headers)
        value.raw = SimpleNamespace(read=lambda *_a, **_k: body, close=lambda: None)
        return value

    result = _search_send_response(response(_exa_sse_body(_UNICODE_SAMPLE)))
    assert _first_sse_text(result.text) == _UNICODE_SAMPLE
    # A CESU-style encoded surrogate is invalid UTF-8; it never becomes a lone surrogate.
    raw = _exa_sse_body("x").replace(b'"x"', b'"\xed\xa0\x80"')
    text = _search_send_response(response(raw)).text
    assert not any(0xD800 <= ord(character) <= 0xDFFF for character in text)


def test_interactive_profile_keeps_single_wire_send_per_active_search_call():
    module, state, wire = gateway(), witness(), SimpleNamespace()
    wire.search = {"query": "same-run", "limit": 5, "spent": False}
    _search_send_case(module, state, wire, proof_caps=False)
    with pytest.raises(RuntimeError, match="exa_search_binding_refused"):
        _search_send_case(module, state, wire, proof_caps=False)
    assert state["searchRequests"] == 1


def test_interactive_profile_keeps_consecutive_extractions_bound_to_active_call():
    module, state, wire = gateway(), witness(), SimpleNamespace()
    state["extractRequests"] = 3
    response = SimpleNamespace(
        status_code=200,
        raw=SimpleNamespace(read=lambda *_a, **_k: b"{}"),
        close=lambda: None,
    )
    forwarded = []

    def original(_session, _request, **_kwargs):
        forwarded.append(True)
        return response

    send = module.bounded_exa_send(
        original, state, set(), lambda: None, wire, proof_caps=False,
    )
    for url in ("https://source-one.invalid/page", "https://source-two.invalid/page"):
        wire.extract = {"urls": {url}, "spent": set()}
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": "web_fetch_exa", "arguments": {"urls": [url]}}})
        assert send(None, SimpleNamespace(
            url="https://mcp.exa.ai/mcp", method="POST", body=body,
        ), timeout=30) is response
    assert len(forwarded) == 2 and state["extractRequests"] == 5

    wire.extract = {"urls": {"https://source-two.invalid/page"}, "spent": set()}
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "web_fetch_exa", "arguments": {
                           "urls": ["https://source-one.invalid/page"]}}})
    with pytest.raises(RuntimeError, match="exa_extract_binding_refused"):
        send(None, SimpleNamespace(url="https://mcp.exa.ai/mcp", method="POST", body=body),
             timeout=30)
    assert state["extractRequests"] == 5


def test_interactive_transport_receipts_are_bounded():
    module, state = gateway(), witness()
    allowed = module.metadata_urls_from_config(metadata_config())
    response = SimpleNamespace(
        status_code=200,
        raw=SimpleNamespace(read=lambda *_a, **_k: b"{}"),
        close=lambda: None,
    )
    session = SimpleNamespace(
        get_adapter=lambda _: SimpleNamespace(max_retries=SimpleNamespace(total=0)),
    )
    send = module.bounded_exa_send(
        lambda *_a, **_k: response, state, set(), lambda: None, SimpleNamespace(), allowed,
        proof_caps=False,
    )
    url = sorted(allowed)[0]
    request = SimpleNamespace(url=url, method="GET", body=None)
    for _ in range(20):
        send(session, request)
    assert len(state["transportResponses"]) == 16
    assert state["transportResponseCount"] == 20
    assert state["transportResponsesTruncated"] is True


def test_interactive_profile_requires_enabled_reviewed_staged_policy(tmp_path):
    module = gateway()
    stage = module._stage_lookup_policy_module()
    plugin = tmp_path / "plugins" / stage.PLUGIN
    plugin.mkdir(parents=True)
    # Use the staging module's reviewed digests and exact fixed bootstrap artifacts.
    reviewed = {
        "entrypoint.py": (
            Path(__file__).resolve().parents[1]
            / "tests/fixtures/plugin_generation_candidate/entrypoint.py"
        ).read_bytes(),
        "policy.py": (Path(__file__).resolve().parents[1]
                      / "tests/fixtures/plugin_generation_candidate/policy.py").read_bytes(),
        "__init__.py": stage.BOOTSTRAP,
        "plugin.yaml": stage.MANIFEST,
    }
    for name, payload in reviewed.items():
        (plugin / name).write_bytes(payload)
    config = {"plugins": {
        "enabled": ["hermes-realtime", stage.PLUGIN],
        "entries": {stage.PLUGIN: {"allow_tool_override": True}},
    }}
    module.require_interactive_policy_profile(config, tmp_path)

    config["plugins"]["enabled"].remove(stage.PLUGIN)
    with pytest.raises(RuntimeError, match="interactive_policy_profile_refused"):
        module.require_interactive_policy_profile(config, tmp_path)
    config["plugins"]["enabled"].append(stage.PLUGIN)
    config["plugins"]["entries"][stage.PLUGIN]["allow_tool_override"] = False
    with pytest.raises(RuntimeError, match="interactive_policy_profile_refused"):
        module.require_interactive_policy_profile(config, tmp_path)


def test_interactive_profile_refuses_changed_policy_bytes(tmp_path):
    module = gateway()
    stage = module._stage_lookup_policy_module()
    plugin = tmp_path / "plugins" / stage.PLUGIN
    plugin.mkdir(parents=True)
    reviewed = {
        "entrypoint.py": (
            Path(__file__).resolve().parents[1]
            / "tests/fixtures/plugin_generation_candidate/entrypoint.py"
        ).read_bytes(),
        "policy.py": (Path(__file__).resolve().parents[1]
                      / "tests/fixtures/plugin_generation_candidate/policy.py").read_bytes(),
        "__init__.py": stage.BOOTSTRAP,
        "plugin.yaml": stage.MANIFEST,
    }
    for name, payload in reviewed.items():
        (plugin / name).write_bytes(payload)
    config = {"plugins": {
        "enabled": ["hermes-realtime", stage.PLUGIN],
        "entries": {stage.PLUGIN: {"allow_tool_override": True}},
    }}
    (plugin / "policy.py").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="interactive_policy_profile_refused"):
        module.require_interactive_policy_profile(config, tmp_path)


def test_interactive_profile_bounds_reads_of_oversized_policy(tmp_path, monkeypatch):
    module = gateway()
    stage = module._stage_lookup_policy_module()
    plugin = tmp_path / "plugins" / stage.PLUGIN
    plugin.mkdir(parents=True)
    source_root = Path(__file__).resolve().parents[1] / "tests/fixtures/plugin_generation_candidate"
    (plugin / "entrypoint.py").write_bytes((source_root / "entrypoint.py").read_bytes())
    (plugin / "policy.py").write_bytes(b"x" * 500000)
    (plugin / "__init__.py").write_bytes(stage.BOOTSTRAP)
    (plugin / "plugin.yaml").write_bytes(stage.MANIFEST)
    config = {"plugins": {
        "enabled": ["hermes-realtime", stage.PLUGIN],
        "entries": {stage.PLUGIN: {"allow_tool_override": True}},
    }}

    oversized = plugin / "policy.py"
    original_open = Path.open
    requested_reads = []

    class ReadSpy:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            self.stream.close()

        def read(self, size=-1):
            requested_reads.append(size)
            return self.stream.read(size)

    def spy_open(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        return ReadSpy(stream) if path == oversized else stream

    monkeypatch.setattr(Path, "open", spy_open)
    with pytest.raises(RuntimeError, match="interactive_policy_profile_refused"):
        module.require_interactive_policy_profile(config, tmp_path)
    assert requested_reads == [100001]
