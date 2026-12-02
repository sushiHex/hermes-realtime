"""A qualification-only observation cannot replace SDK disposal or its result."""

import os
import sys
from types import SimpleNamespace

import pytest


def install(monkeypatch, *, action=None, write_fails=False):
    from scripts import equivalence_worker as worker

    calls, marks = [], []

    class Client:
        _instance = None

        def _dispose(self, *args, **kwargs):
            calls.append((self, args, kwargs))
            return action(self) if action is not None else result

    target, other, result = Client(), Client(), object()
    Client._instance = target
    monkeypatch.setitem(sys.modules, "livekit.rtc._ffi_client", SimpleNamespace(FfiClient=Client))

    def mark(fd, value):
        assert fd == 17
        if write_fails:
            raise OSError("synthetic disconnected diagnostic pipe")
        marks.append(value)

    monkeypatch.setattr(worker, "_mark_exit", mark)
    worker._observe_livekit_exit(17)
    return Client, target, other, result, calls, marks


@pytest.mark.parametrize("write_fails", [False, True])
def test_dispose_observer_preserves_original_arguments_identity_and_return(
    monkeypatch, write_fails,
):
    client, target, other, result, calls, marks = install(monkeypatch, write_fails=write_fails)
    assert other._dispose("other", flag=False) is result
    assert target._dispose("target", flag=True) is result
    assert target._dispose("again") is result
    assert calls == [(other, ("other",), {"flag": False}),
                     (target, ("target",), {"flag": True}), (target, ("again",), {})]
    assert marks == ([] if write_fails else [b"L", b"R"])
    assert client._instance is target


@pytest.mark.parametrize("write_fails", [False, True])
def test_dispose_observer_preserves_original_exception(monkeypatch, write_fails):
    failure = RuntimeError("synthetic SDK disposal failure")

    def fail(_):
        raise failure

    _, target, _, _, calls, marks = install(monkeypatch, action=fail, write_fails=write_fails)
    with pytest.raises(RuntimeError) as caught:
        target._dispose()
    assert caught.value is failure and len(calls) == 1
    assert marks == ([] if write_fails else [b"L"])


def test_dispose_observer_does_not_add_events_for_reentrant_calls(monkeypatch):
    entered = False
    result = object()

    def reenter(client):
        nonlocal entered
        if not entered:
            entered = True
            assert client._dispose() is result
        return result

    _, target, _, _, calls, marks = install(monkeypatch, action=reenter)
    assert target._dispose() is result
    assert len(calls) == 2 and marks == [b"L", b"R"]


def test_dispose_observer_does_not_import_or_initialize_the_sdk(monkeypatch):
    from scripts import equivalence_worker as worker

    monkeypatch.delitem(sys.modules, "livekit.rtc._ffi_client", raising=False)
    worker._observe_livekit_exit(17)
    assert "livekit.rtc._ffi_client" not in sys.modules


def test_dispose_observer_keeps_uninitialized_client_unchanged(monkeypatch):
    from scripts import equivalence_worker as worker

    class Client:
        _instance = None

        def _dispose(self):
            pytest.fail("observing disposal initialized or invoked the SDK")

    original = Client._dispose
    monkeypatch.setitem(sys.modules, "livekit.rtc._ffi_client", SimpleNamespace(FfiClient=Client))
    worker._observe_livekit_exit(17)
    assert Client._instance is None and Client._dispose is original


@pytest.mark.skipif(os.name != "nt", reason="Windows diagnostic pipe")
@pytest.mark.parametrize("raw,expected", [
    (b"AL", ["atexit_entered", "livekit_dispose_entered"]),
    (b"ALR", ["atexit_entered", "livekit_dispose_entered", "livekit_dispose_returned"]),
    (b"ALRX", ["atexit_entered", "livekit_dispose_entered", "livekit_dispose_returned",
                "atexit_callbacks_returned"]),
    (b"DTSPALRX", ["done_acknowledged", "server_stop_entered", "server_stop_returned",
                    "protocol_closed", "atexit_entered", "livekit_dispose_entered",
                    "livekit_dispose_returned", "atexit_callbacks_returned"]),
    (b"ARL", None), (b"ALL", None), (b"ALRR", None), (b"DTSPALRXX", None),
])
def test_livekit_exit_observations_keep_strict_order_uniqueness_and_bound(raw, expected):
    from scripts.equivalence_process import _read_worker_exit_events

    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, raw)
        assert _read_worker_exit_events(read_fd) == expected
    finally:
        os.close(read_fd)
        os.close(write_fd)
