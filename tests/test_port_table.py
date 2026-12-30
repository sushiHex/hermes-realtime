"""Who holds which local port, as the scripts read it (#515).

The synthetic tables run everywhere: they stand in for ``iphlpapi`` behind ``ctypes.WinDLL``.
The tests that hold real sockets need Windows, stay on the loopback, and look for their own
row: another program may hold the same number in the other family.
"""

from __future__ import annotations

import ast
import ctypes
import hashlib
import json
import math
import os
import socket
import struct
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts import port_table  # noqa: E402

_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="reads the Windows port tables")
_TCP, _UDP = "GetExtendedTcpTable", "GetExtendedUdpTable"
_V4, _V6 = port_table.IPV4, port_table.IPV6
_TABLES = [(_TCP, _V4), (_TCP, _V6), (_UDP, _V4), (_UDP, _V6)]
_KINDS = {(_TCP, _V4): "tcp-ipv4", (_TCP, _V6): "tcp-ipv6",
          (_UDP, _V4): "udp-ipv4", (_UDP, _V6): "udp-ipv6"}
_PORT, _PID = 47_123, 4_242


# ---- a kernel with chosen tables ---------------------------------------------------------


def _row(
    function: str, address: str, pid: int, port: int = _PORT, *, state: int = 0, scope: int = 0,
    remote: bytes = b"", remote_port: int = 0, junk: bytes = bytes(2),
) -> bytes:
    """One row exactly as MIB_TCPROW_OWNER_PID and its three relatives lay it out."""
    held, owner = port.to_bytes(2, "big") + junk, struct.pack("<I", pid)
    if ":" in address:
        local = socket.inet_pton(socket.AF_INET6, address) + struct.pack("<I", scope) + held
        if function == _UDP:
            return local + owner
        return (local + remote.ljust(16, b"\0") + bytes(4) + remote_port.to_bytes(2, "big")
                + junk + struct.pack("<I", state) + owner)
    local = socket.inet_aton(address) + held
    if function == _UDP:
        return local + owner
    return (struct.pack("<I", state) + local + remote.ljust(4, b"\0")
            + remote_port.to_bytes(2, "big") + junk + owner)


def _table(*rows: bytes, count: int | None = None, spare: int = 8) -> bytes:
    """The kernel's size covers a few bytes more than the rows it counts."""
    return struct.pack("<I", len(rows) if count is None else count) + b"".join(rows) + bytes(spare)


class _Function:
    def __init__(self, name: str, kernel: _Kernel) -> None:
        self.name, self.kernel = name, kernel

    def __call__(self, buffer, size, order, family, table_class, reserved):
        assert (order, reserved) == (False, 0)
        assert table_class == (3 if self.name == _TCP else 1)
        self.kernel.calls.append((self.name, family))
        answer = self.kernel.tables.get((self.name, family), _table())
        if callable(answer):
            answer = answer()
        size = size._obj
        if type(answer) is int:
            return answer
        room, size.value = size.value, len(answer)
        if len(answer) > room:
            return 122
        ctypes.memmove(buffer, answer, len(answer))
        return 0


class _Kernel:
    """``iphlpapi``: a table, a Windows status, or something to call for either."""

    def __init__(self) -> None:
        self.tables: dict[tuple[str, int], bytes | int | Callable[[], bytes | int]] = {}
        self.calls: list[tuple[str, int]] = []
        self.GetExtendedTcpTable = _Function(_TCP, self)
        self.GetExtendedUdpTable = _Function(_UDP, self)

    def __call__(self, name: str) -> _Kernel:
        assert name == "iphlpapi"
        return self


@pytest.fixture
def kernel(monkeypatch) -> _Kernel:
    fake = _Kernel()
    monkeypatch.setattr(ctypes, "WinDLL", fake, raising=False)
    return fake


def _read(function: str):
    return port_table.listener_rows if function == _TCP else port_table.udp_rows


def _address(family: int) -> str:
    return "127.0.0.1" if family == _V4 else "::1"


def _refused(capsys, function: str, family: int, category: str, status: int = 0) -> None:
    """The read refuses, and leaves one line that names the table and the reason."""
    with pytest.raises(port_table.PortTableUnreadable) as refusal:
        _read(function)(_PORT)
    assert refusal.value.args == (category,)
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0].removeprefix("[port-table] ")) == {
        "version": 1, "table": _KINDS[function, family], "refusal": category,
        "windows_status": status,
    }


# ---- what a table says -------------------------------------------------------------------


def test_addresses_are_written_as_netstat_writes_them_and_sorted(kernel, capsys) -> None:
    kernel.tables = {
        (function, family): _table(*(
            _row(function, address, pid, scope=scope)
            for address, pid, scope in rows
        ))
        for function in (_TCP, _UDP)
        for family, rows in (
            (_V4, [("192.0.2.10", 9, 0), ("127.0.0.1", 77, 0), ("0.0.0.0", _PID, 0)]),
            (_V6, [("fe80::a1", 5, 13), ("::1", 6, 0), ("::", 7, 0), ("2001:db8::1", 8, 0)]),
        )
    }
    expected = [
        ("0.0.0.0", _PID), ("127.0.0.1", 77), ("192.0.2.10", 9),
        ("[2001:db8::1]", 8), ("[::1]", 6), ("[::]", 7), ("[fe80::a1%13]", 5),
    ]
    assert port_table.listener_rows(_PORT) == expected
    assert port_table.udp_rows(_PORT) == expected
    assert capsys.readouterr().err == ""


def test_one_family_can_be_asked_for_alone(kernel) -> None:
    kernel.tables = {
        (_TCP, _V4): _table(_row(_TCP, "127.0.0.1", 1)), (_TCP, _V6): _table(_row(_TCP, "::1", 2)),
    }
    assert port_table.listener_rows(_PORT, _V4) == [("127.0.0.1", 1)]
    assert kernel.calls == [(_TCP, _V4)]
    assert port_table.listener_rows(_PORT, _V6) == [("[::1]", 2)]
    assert port_table.listener_rows(_PORT) == [("127.0.0.1", 1), ("[::1]", 2)]


@pytest.mark.parametrize("state", [0, 1, 2, 6])
@pytest.mark.parametrize("family", [_V4, _V6])
def test_the_listener_table_decides_who_listens_not_the_state(kernel, family, state) -> None:
    kernel.tables[_TCP, family] = _table(_row(_TCP, _address(family), _PID, state=state))
    assert [pid for _, pid in port_table.listener_rows(_PORT)] == [_PID]


@pytest.mark.parametrize(("function", "family"), _TABLES)
def test_only_the_asked_port_counts_and_its_undefined_bytes_do_not(
    kernel, function, family
) -> None:
    address = _address(family)
    swapped = int.from_bytes(_PORT.to_bytes(2, "little"), "big")
    kernel.tables[function, family] = _table(
        _row(function, address, 1, swapped), _row(function, address, 2, _PORT + 1),
        _row(function, address, _PID, junk=b"\xff\xff"),
    )
    assert [pid for _, pid in _read(function)(_PORT)] == [_PID]
    assert [pid for _, pid in _read(function)(swapped)] == [1]
    assert _read(function)(788) == []


@pytest.mark.parametrize(("function", "family"), _TABLES)
def test_duplicate_rows_and_an_unnamed_owner_stay_in_the_answer(kernel, function, family) -> None:
    address = _address(family)
    kernel.tables[function, family] = _table(
        _row(function, address, _PID), _row(function, address, 0), _row(function, address, _PID)
    )
    assert [pid for _, pid in _read(function)(_PORT)] == [0, _PID, _PID]


@pytest.mark.parametrize("remote", [{"remote": b"\x7f\0\0\1"}, {"remote_port": 443}])
@pytest.mark.parametrize("family", [_V4, _V6])
def test_a_listener_stays_one_whatever_its_remote_fields_say(kernel, family, remote) -> None:
    """Windows gives them no meaning for a listener."""
    kernel.tables[_TCP, family] = _table(_row(_TCP, _address(family), _PID, **remote))
    assert [pid for _, pid in port_table.listener_rows(_PORT)] == [_PID]


# ---- what is no answer -------------------------------------------------------------------


@pytest.mark.parametrize("fault", [None, OSError("synthetic"), ValueError("closed file")])
def test_a_refusal_stays_one_when_its_line_cannot_be_written(
    kernel, monkeypatch, capsys, fault
) -> None:
    def write(_text):
        raise fault

    kernel.tables[_TCP, _V4] = 5
    monkeypatch.setattr(
        sys, "stderr", fault and SimpleNamespace(write=write, flush=lambda: None)
    )
    with pytest.raises(port_table.PortTableUnreadable, match="port_table_api"):
        port_table.listener_rows(_PORT)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("fault", ["empty", "short count", "row missing", "half a row"])
@pytest.mark.parametrize(("function", "family"), _TABLES)
def test_a_truncated_table_is_refused(kernel, capsys, function, family, fault) -> None:
    held = _row(function, _address(family), _PID)
    kernel.tables[function, family] = {
        "empty": b"", "short count": b"\0\0\0",
        "row missing": _table(held, count=2), "half a row": _table(held, spare=0)[:-1],
    }[fault]
    _refused(capsys, function, family, "port_table_truncated")


def test_an_answer_larger_than_its_buffer_is_refused(kernel, capsys, monkeypatch) -> None:
    def answer(buffer, size, *_):
        size._obj.value += 1
        return 0

    monkeypatch.setattr(kernel, "GetExtendedTcpTable", _Bare(answer))
    _refused(capsys, _TCP, _V4, "port_table_truncated")


class _Bare:
    """A function that takes the attributes ``ctypes`` sets and nothing else."""

    def __init__(self, call) -> None:
        self.call = call

    def __call__(self, *arguments):
        return self.call(*arguments)


@pytest.mark.parametrize("status", [5, 50, 87, 232])
@pytest.mark.parametrize(("function", "family"), _TABLES)
def test_an_api_error_in_either_family_is_no_answer(
    kernel, capsys, function, family, status
) -> None:
    for other in (_V4, _V6):
        kernel.tables[function, other] = _table(_row(function, _address(other), _PID))
    kernel.tables[function, family] = status
    _refused(capsys, function, family, "port_table_api", status)


@pytest.mark.parametrize(("function", "family"), _TABLES)
def test_a_table_that_grows_between_two_calls_is_read_whole(kernel, function, family) -> None:
    address = _address(family)
    other = _row(function, address, 1, _PORT + 1)
    sizes = iter([30_000, 60_000, 60_000])

    def grown() -> bytes:
        return _table(*[other] * next(sizes), _row(function, address, _PID))

    kernel.tables[function, family] = grown
    assert [pid for _, pid in _read(function)(_PORT)] == [_PID]
    assert kernel.calls.count((function, family)) == 3


@pytest.mark.parametrize(("function", "family"), _TABLES)
def test_a_table_that_never_stops_growing_is_refused(kernel, capsys, function, family) -> None:
    room = [port_table._FIRST_BYTES]

    def larger() -> bytes:
        room[0] += 1
        return bytes(room[0])

    kernel.tables[function, family] = larger
    _refused(capsys, function, family, "port_table_growing")
    assert kernel.calls.count((function, family)) == port_table._MAX_READS


def test_a_table_past_the_bound_is_refused_without_asking_again(kernel, capsys) -> None:
    kernel.tables[_TCP, _V4] = lambda: bytes(port_table._MAX_BYTES + 1)
    _refused(capsys, _TCP, _V4, "port_table_growing")
    assert kernel.calls == [(_TCP, _V4)]


@pytest.mark.parametrize("function", [_TCP, _UDP])
def test_without_the_windows_tables_there_is_no_answer(monkeypatch, capsys, function) -> None:
    monkeypatch.delattr(ctypes, "WinDLL", raising=False)  # As on Linux.
    _refused(capsys, function, _V4, "port_table_unavailable")


def test_a_library_that_does_not_load_is_no_answer(monkeypatch, capsys) -> None:
    def missing(_name):
        raise FileNotFoundError("synthetic")

    monkeypatch.setattr(ctypes, "WinDLL", missing, raising=False)
    _refused(capsys, _TCP, _V4, "port_table_unavailable")


@pytest.mark.parametrize("port", ["47123", True, None, 47123.0, 0, 65536, -1])
@pytest.mark.parametrize("function", [_TCP, _UDP])
def test_a_port_that_is_no_port_number_is_refused_not_free(kernel, function, port) -> None:
    with pytest.raises(ValueError, match="port_number"):
        _read(function)(port)
    assert kernel.calls == []


# ---- real sockets ------------------------------------------------------------------------

_HOLD = """
import os, socket, sys
family = socket.AF_INET6 if ":" in sys.argv[1] else socket.AF_INET
kind = socket.SOCK_STREAM if sys.argv[2] == "tcp" else socket.SOCK_DGRAM
held = socket.socket(family, kind)
held.bind((sys.argv[1], 0))
if kind == socket.SOCK_STREAM:
    held.listen()
print(held.getsockname()[1], os.getpid(), flush=True)
sys.stdin.read()
"""


@_WINDOWS
@pytest.mark.parametrize("function", [_TCP, _UDP])
@pytest.mark.parametrize("address", ["127.0.0.1", "::1"])
def test_a_socket_of_this_process_is_seen_and_so_is_its_release(address, function) -> None:
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    kind = socket.SOCK_STREAM if function == _TCP else socket.SOCK_DGRAM
    written = f"[{address}]" if ":" in address else address
    with socket.socket(family, kind) as held:
        held.bind((address, 0))
        port, row = held.getsockname()[1], (written, os.getpid())
        if function == _TCP:
            assert row not in _read(function)(port)  # Bound, and not yet listening.
            held.listen()
        assert row in _read(function)(port)
    assert row not in _read(function)(port)


@_WINDOWS
@pytest.mark.parametrize("kind", ["tcp", "udp"])
@pytest.mark.parametrize("address", ["127.0.0.1", "::1"])
def test_a_socket_of_another_process_is_seen_and_so_is_its_release(tmp_path, address, kind) -> None:
    script = tmp_path / "hold.py"
    script.write_text(_HOLD, encoding="utf-8")
    read = _read(_TCP if kind == "tcp" else _UDP)
    child = subprocess.Popen(
        [sys.executable, "-I", "-B", str(script), address, kind],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        # The child names itself: a virtual environment starts Python through a launcher.
        port, pid = map(int, child.stdout.readline().split())
        assert pid != os.getpid()
        row = (f"[{address}]" if ":" in address else address, pid)
        assert row in read(port)
    finally:
        child.communicate(timeout=60)
    assert child.returncode == 0
    assert row not in read(port)


@_WINDOWS
@pytest.mark.parametrize("function", [_TCP, _UDP])
def test_a_dual_stack_socket_is_seen_at_the_address_it_serves(function) -> None:
    kind = socket.SOCK_STREAM if function == _TCP else socket.SOCK_DGRAM
    with socket.socket(socket.AF_INET6, kind) as held:
        held.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        held.bind(("::ffff:127.0.0.1", 0))
        if function == _TCP:
            held.listen()
        assert ("127.0.0.1", os.getpid()) in _read(function)(held.getsockname()[1])


# ---- every reader, with a netstat that is slow or leaves a listener out -------------------


def _preview(port: int):
    from scripts import preview_cutover

    return preview_cutover._listener_rows(port)


def _task(port: int):
    from scripts import lookup_backend_task

    return lookup_backend_task.listener_rows(port)


def _model(port: int):
    from scripts import lookup_backend_model

    rows = lookup_backend_model._listeners(port, math.inf)
    assert all(address.endswith(f":{port}") for address, _ in rows)
    return [(address.removesuffix(f":{port}"), pid) for address, pid in rows]


def _rehearsal(port: int):
    from scripts import rehearse_desktop_mvp

    return [(address, os.getpid()) for address in
            rehearse_desktop_mvp.listeners(port, deadline=1e12)]


def _netstat(monkeypatch, answer: str, row: str) -> None:
    real = subprocess.run

    def run(command, **options):
        if command[0] != "netstat":
            return real(command, **options)
        if answer == "too slow":
            raise subprocess.TimeoutExpired(command, options.get("timeout"))
        return subprocess.CompletedProcess(command, 0, stdout=row)

    monkeypatch.setattr(subprocess, "run", run)


@_WINDOWS
@pytest.mark.parametrize("answer", ["leaves the state out", "too slow"])
@pytest.mark.parametrize("reader", [_preview, _task, _model, _rehearsal])
def test_a_held_listener_is_seen_whatever_netstat_says(monkeypatch, reader, answer) -> None:
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen()
        port = held.getsockname()[1]
        _netstat(monkeypatch, answer, f"  TCP  127.0.0.1:{port}  0.0.0.0:0  {os.getpid()}\n")
        assert ("127.0.0.1", os.getpid()) in reader(port)


@_WINDOWS
@pytest.mark.parametrize("answer", ["leaves it out", "too slow"])
def test_a_held_udp_port_is_seen_whatever_netstat_says(monkeypatch, answer) -> None:
    from scripts import preview_cutover

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as held:
        held.bind(("127.0.0.1", 0))
        port = held.getsockname()[1]
        _netstat(monkeypatch, answer, "")
        assert ("127.0.0.1", os.getpid()) in preview_cutover._udp_rows(port)


# ---- what each reader does with an answer, and with none -----------------------------------


def _no_answer(kernel) -> None:
    kernel.tables[_TCP, _V4] = kernel.tables[_UDP, _V4] = 5


def test_the_preview_names_the_port_check_when_windows_gives_no_table(kernel, capsys) -> None:
    from scripts import preview_cutover

    _no_answer(kernel)
    for read in (preview_cutover._listener_rows, preview_cutover._udp_rows):
        with pytest.raises(RuntimeError) as refusal:
            read(_PORT)
        assert preview_cutover._failure_status(refusal.value) == {
            "category": "refused", "failure_kind": "ValueError",
            "failure_category": "port_table_api",
        }


def test_the_model_reader_keeps_its_deadline_and_its_address_form(kernel) -> None:
    from scripts import lookup_backend_model as model

    kernel.tables = {
        (_TCP, _V4): _table(_row(_TCP, "127.0.0.1", 1)), (_TCP, _V6): _table(_row(_TCP, "::1", 2)),
    }
    assert model._listeners(_PORT, math.inf) == [(f"127.0.0.1:{_PORT}", 1), (f"[::1]:{_PORT}", 2)]
    kernel.calls.clear()
    with pytest.raises(TimeoutError, match="model-deadline"):
        model._listeners(_PORT, 0.0)
    assert kernel.calls == []
    _no_answer(kernel)
    with pytest.raises(port_table.PortTableUnreadable):
        model._listeners(_PORT, math.inf)


_SIGNALING = pytest.mark.parametrize(("rows", "fault"), [
    pytest.param(rows, fault, id=fault) for fault, rows in {
        "none": [("127.0.0.1", _PID)],
        "nobody listens": [],
        "another owner": [("127.0.0.1", _PID + 1)],
        "every address": [("0.0.0.0", _PID)],
        "another interface": [("192.0.2.10", _PID)],
        "a second one elsewhere": [("127.0.0.1", _PID), ("192.0.2.10", _PID + 1)],
        "a duplicate row": [("127.0.0.1", _PID), ("127.0.0.1", _PID)],
    }.items()
])


def _signaling(kernel, rows, port: int) -> None:
    kernel.tables = {
        (_TCP, _V4): _table(*(_row(_TCP, address, pid, port) for address, pid in rows)),
        (_TCP, _V6): 5,  # Both readers ask about IPv4 alone, as they did before.
    }


@_SIGNALING
def test_the_equivalence_guard_wants_one_owned_loopback_listener(kernel, rows, fault) -> None:
    from scripts.equivalence_process import _require_owned_listener

    _signaling(kernel, rows, _PORT)
    if fault == "none":
        _require_owned_listener(_PORT, _PID)
    else:
        with pytest.raises(ValueError, match="not the retained loopback LiveKit process"):
            _require_owned_listener(_PORT, _PID)


def test_the_equivalence_guard_refuses_a_table_it_cannot_read(kernel) -> None:
    from scripts.equivalence_process import _require_owned_listener

    _no_answer(kernel)
    with pytest.raises(port_table.PortTableUnreadable):
        _require_owned_listener(_PORT, _PID)


def _gate(monkeypatch, layout: str) -> Callable[[], int]:
    """As its own script the gate finds its siblings directly; imported, under scripts."""
    if layout == "package":
        monkeypatch.setattr(sys, "path", [
            entry for entry in sys.path if Path(entry).resolve() != ROOT / "scripts"
        ])
        monkeypatch.delitem(sys.modules, "port_table", raising=False)
    gate = run_path(str(ROOT / "scripts" / "release_gate.py"))
    return gate["_verified_livekit_listener_pid"]


@_WINDOWS
@pytest.mark.parametrize("layout", ["script", "package"])
@_SIGNALING
def test_the_release_gate_names_the_one_loopback_listener(
    kernel, monkeypatch, rows, fault, layout
) -> None:
    gate = _gate(monkeypatch, layout)
    _signaling(kernel, rows, 7880)
    if fault in ("none", "another owner"):  # Its caller compares the owner it returns.
        assert gate() == rows[0][1]
        return
    with pytest.raises(RuntimeError, match=(
        "expected exactly one" if fault in ("nobody listens", "a duplicate row")
        else "not an exact IPv4 loopback listener"
    )):
        gate()


@_WINDOWS
def test_the_release_gate_refuses_a_table_it_cannot_read(kernel, monkeypatch) -> None:
    gate = _gate(monkeypatch, "script")
    _no_answer(kernel)
    with pytest.raises(RuntimeError, match="could not inspect the owned LiveKit"):
        gate()


# ---- the reader is bound wherever the guard that uses it is --------------------------------


def test_the_reader_ships_and_is_digested_with_the_guard_that_uses_it() -> None:
    from scripts import qualification_launch, release_gate

    assert {"equivalence_process", "port_table"} <= set(
        qualification_launch._RESOURCE_SOURCE_NAMES
    )
    assert "scripts/port_table.py" in release_gate.required_sdist_paths()


def test_whoever_lists_the_rehearsal_lists_the_scripts_it_imports() -> None:
    """Isolated proofs load it by name. In a full run a missing one is found on the path."""
    rehearsal = ast.parse((ROOT / "scripts/rehearse_desktop_mvp.py").read_bytes())
    imported = {alias.name for node in rehearsal.body if isinstance(node, ast.Import)
                for alias in node.names}
    imported |= {node.module for node in rehearsal.body if isinstance(node, ast.ImportFrom)}
    needed = {name for name in imported if (ROOT / "scripts" / f"{name}.py").exists()}
    assert "port_table" in needed
    missing, lists = {}, 0
    for path in (ROOT / "tests").glob("*.py"):
        raw = path.read_bytes()
        for node in ast.walk(ast.parse(raw)) if b"rehearse_desktop_mvp" in raw else ():
            if not isinstance(node, ast.Tuple):
                continue
            names = {Path(item.value).stem for item in node.elts
                     if isinstance(item, ast.Constant) and type(item.value) is str}
            if "rehearse_desktop_mvp" in names and names & needed:
                lists += 1
                if needed - names:
                    missing[path.name, node.lineno] = needed - names
    assert lists and missing == {}


@_WINDOWS
def test_an_archived_run_refuses_a_reader_that_differs_from_its_archive(monkeypatch) -> None:
    from scripts import equivalence_process as owner

    metadata = SimpleNamespace(manifest=tuple(
        SimpleNamespace(
            path=f"scripts/{path.name}",
            sha256="0" * 64 if path.name == "port_table.py"
            else hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in (ROOT / "scripts").glob("*.py")
    ))
    monkeypatch.setattr(
        owner.archives, "verified_candidate_source_archive_metadata", lambda _: metadata
    )
    monkeypatch.setattr(owner.archives, "_archive_bytes_for_consumer", lambda *_: b"synthetic")
    monkeypatch.setattr(owner, "_executable", lambda *_: pytest.fail("the run went on"))
    with pytest.raises(ValueError, match="executing runner differs from candidate archive"):
        owner._run_archived_scenario(
            None, None, scenario="deterministic_equivalence", wheel=None,
            livekit_executable=Path(sys.executable), livekit_sha256="a" * 64,
        )
