"""Retained route observations stay bounded and reject content-bearing fields."""

import json

import pytest

from scripts.lookup_backend_logs import CappedCapture


def route(**changes):
    value = dict(version=1, selection="task_status", statusReady=True,
                 hostStatusRequests=1, hostCancelRequests=0, hostProposals=0,
                 textSegments=0, suppressedDeltas=0, terminalObserved=True, cancelled=False)
    return value | changes


def feed(capture, value):
    capture.feed(b"[codex-turn-route] " + json.dumps(value).encode() + b"\n")


def test_route_capture_retains_first_twelve_and_counts_dropped_after_raw_cap(tmp_path):
    capture = CappedCapture(tmp_path / "raw", limit=1)
    for count in range(14):
        feed(capture, route(textSegments=count))
    facts = capture.finish()
    assert facts["codex_turn_routes"] == [route(textSegments=n) for n in range(12)]
    assert facts["codex_turn_routes_dropped"] == 2
    assert capture.finish() == facts


@pytest.mark.parametrize("changes", [
    {"private": "SYNTHETIC_PRIVATE_VALUE"}, {"selection": "SYNTHETIC_PRIVATE_VALUE"},
    {"version": True}, {"statusReady": 1}, {"textSegments": True},
    {"textSegments": -1}, {"textSegments": 65536},
])
def test_invalid_route_cannot_retain_private_or_unbounded_fields(tmp_path, changes):
    capture = CappedCapture(tmp_path / "raw")
    feed(capture, route(**changes))
    facts = capture.finish()
    assert "codex_turn_routes" not in facts
    assert set(facts["categories"]) == {"codex_turn_route_invalid"}
    assert "SYNTHETIC_PRIVATE_VALUE" not in json.dumps(facts)


def test_duplicate_route_fields_are_not_reinterpreted(tmp_path):
    capture = CappedCapture(tmp_path / "raw")
    raw = json.dumps(route()).replace('"version": 1', '"version": 1, "version": 1')
    capture.feed(b"[codex-turn-route] " + raw.encode() + b"\n")
    assert set(capture.finish()["categories"]) == {"codex_turn_route_invalid"}


def test_start_refusal_survives_log_cap_without_echoing_arguments(tmp_path):
    capture = CappedCapture(tmp_path / "raw", limit=1)
    prefix = b"[codex-start-refusal] "
    for reason in ("shape", "type", "empty", "length", "private_reference", "unavailable"):
        capture.feed(prefix + json.dumps({"version": 1, "refusal": reason}).encode() + b"\n")
    for bad in (
        b'{"version":true,"refusal":"length"}',
        b'{"version":1,"refusal":"length","extra":"private"}',
        b'{"version":1,"refusal":"private"}',
        b'{"version":1,"refusal":"private","refusal":"length"}',
        b'{"version":1,"refusal":"reply_length"}',
    ):
        capture.feed(prefix + bad + b"\n")
    facts = capture.finish()
    assert {k: v["count"] for k, v in facts["categories"].items()} == {
        "codex_start_refusal_shape": 1, "codex_start_refusal_type": 1,
        "codex_start_refusal_empty": 1, "codex_start_refusal_length": 1,
        "codex_start_refusal_private_reference": 1, "codex_start_refusal_unavailable": 1,
        "codex_start_refusal_invalid": 5,
    }


def test_host_proposal_counts_are_closed_and_separate(tmp_path):
    capture = CappedCapture(tmp_path / "raw", limit=1)
    for payload in (
        '{"category":"pending_proposal","count":1}',
        '{"category":"automatic_selected","count":1}',
        '{"category":"private","count":1}',
        '{"category":"offered","count":true}',
        '{"category":"offered","count":2}',
        '{"category":"offered","count":1,"extra":"private"}',
        '{"category":"private","category":"offered","count":1}',
        '{"refusal":"offered","version":1}',
    ):
        capture.feed(b"[task-proposal] " + payload.encode() + b"\n")
    facts = capture.finish()
    assert {k: v["count"] for k, v in facts["categories"].items()} == {
        "task_proposal_pending_proposal": 1,
        "task_proposal_automatic_selected": 1,
        "task_proposal_invalid": 6,
    }
