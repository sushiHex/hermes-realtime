"""Shape enforcement for the browser self-acceptance observation line."""

from __future__ import annotations

import json

from tests.integration.test_browser_self_acceptance import _browser_observation

_PREFIX = "[browser-acceptance] "
_UNEXPECTED = "[unexpected-marker-shape]"


def _payload(line: str) -> dict[str, object]:
    assert line.startswith(_PREFIX)
    assert "\n" not in line
    decoded = json.loads(line[len(_PREFIX) :])
    assert type(decoded) is dict
    return decoded


def test_browser_observation_emits_one_bounded_content_free_line() -> None:
    line = _browser_observation(
        ("bootstrap_complete: 812.4 ms", "typed_input_ready: 1204.0 ms"),
        console_errors=1,
        module_http_status=200,
        page_errors=1,
        typed_input_enabled=True,
    )

    payload = _payload(line)
    assert set(payload) == {
        "console_errors",
        "markers",
        "markers_dropped",
        "module_http_status",
        "page_errors",
        "typed_input_enabled",
        "version",
    }
    assert payload["version"] == 1
    assert payload["markers"] == ["bootstrap_complete: 812.4 ms", "typed_input_ready: 1204.0 ms"]
    assert payload["markers_dropped"] == 0
    assert payload["console_errors"] == 1
    assert payload["module_http_status"] == 200
    assert payload["page_errors"] == 1
    assert payload["typed_input_enabled"] is True


def test_browser_observation_refuses_unexpected_marker_shapes() -> None:
    secrets = (
        "navigated https://example.invalid/launch#unguessable: 3.0 ms",
        "authorization Bearer abc123deadbeef: 4.0 ms",
        "heard browser deterministic typed turn: 5.0 ms",
        "room browser-acceptance-0a1b2c3d4e: 6.0 ms",
    )

    line = _browser_observation(
        (*secrets, "bootstrap_complete: 7.0 ms"),
        console_errors=2,
        typed_input_enabled=False,
    )

    payload = _payload(line)
    assert payload["markers"] == [
        _UNEXPECTED,
        _UNEXPECTED,
        _UNEXPECTED,
        _UNEXPECTED,
        "bootstrap_complete: 7.0 ms",
    ]
    for leaked in (
        "example.invalid",
        "unguessable",
        "abc123deadbeef",
        "deterministic typed turn",
        "browser-acceptance-0a1b2c3d4e",
    ):
        assert leaked not in line
    assert payload["console_errors"] == 2
    assert payload["typed_input_enabled"] is False


def test_browser_observation_accepts_server_monotonic_markers() -> None:
    # `addObjectiveMarker` renders `${event.kind}: server monotonic NNN.N ms`, and
    # `event.kind` is closed by the parse boundary's allowlist, so this shape carries
    # no more content than the elapsed-millisecond one.
    observed = (
        "typed_input_admitted: server monotonic 1234.5 ms",
        "first_playable_audio: server monotonic 0.0 ms",
        "transcript_to_first_token: 41.2 ms",
    )

    payload = _payload(
        _browser_observation(observed, console_errors=0, typed_input_enabled=False)
    )

    assert payload["markers"] == list(observed)
    assert payload["markers_dropped"] == 0


def test_browser_observation_refuses_server_monotonic_lookalikes() -> None:
    lookalikes = (
        "room: server monotonic http://example.invalid/x 1.0 ms",
        "name: server monotonic abc ms",
        "kind: server monotonic 1.0 ms trailing",
        "spaced kind: server monotonic 1.0 ms",
    )

    line = _browser_observation(lookalikes, console_errors=0, typed_input_enabled=None)

    assert _payload(line)["markers"] == [_UNEXPECTED] * len(lookalikes)
    for leaked in ("example.invalid", "abc ms", "trailing", "spaced kind"):
        assert leaked not in line


def test_browser_observation_bounds_and_counts_dropped_markers() -> None:
    markers = tuple(f"marker_{index}: {index}.0 ms" for index in range(200))

    payload = _payload(
        _browser_observation(markers, console_errors=0, typed_input_enabled=True)
    )

    retained = payload["markers"]
    assert type(retained) is list
    assert len(retained) == 128
    assert retained[0] == "marker_72: 72.0 ms"
    assert retained[-1] == "marker_199: 199.0 ms"
    assert retained == list(markers[72:])
    assert payload["markers_dropped"] == 72


def test_browser_observation_reports_an_unreadable_page() -> None:
    line = _browser_observation(None, console_errors=0, typed_input_enabled=None)

    assert "\n" not in line
    assert '"markers":null' in line
    payload = _payload(line)
    assert payload["markers"] is None
    assert payload["module_http_status"] is None
    assert payload["typed_input_enabled"] is None
    assert payload["markers_dropped"] == 0
