"""Who holds which local port, from the Windows kernel's own tables.

The one owner of this fact for the scripts (#515). It starts no program, reads no text and
needs no time limit: a read takes milliseconds with thousands of sockets open. An answer is
complete or it is ``PortTableUnreadable``, never an empty list that means "could not tell".
"""

from __future__ import annotations

import ctypes
import json
import socket
import struct
import sys
from typing import Literal, NamedTuple

IPV4, IPV6 = 2, 23  # Windows AF_INET and AF_INET6; Linux gives AF_INET6 another number.
_INSUFFICIENT_BUFFER = 122
_FIRST_BYTES = 256 * 1024
_MAX_BYTES = 8 * 1024**2
_MAX_READS = 8

Kind = Literal["tcp-ipv4", "tcp-ipv6", "udp-ipv4", "udp-ipv6"]
Category = Literal[
    "port_table_unavailable", "port_table_api", "port_table_growing", "port_table_truncated",
    "port_table_row",
]


class PortTableUnreadable(RuntimeError):
    """Nobody can say who holds the port, so it is neither held nor free."""

    def __init__(self, category: Category, status: int = 0) -> None:
        super().__init__(category)
        self.category: Category = category
        self.status = status


class _Table(NamedTuple):
    """One kernel table: a DWORD count, then its rows.

    ``row`` reads (local address, port, remote address, remote port, owner). An IPv6 local
    address keeps its scope id. A port is the first two bytes of its DWORD, in network order;
    the other two are undefined. UDP has no remote end. A listener's state is skipped: being in
    the listener table is what makes it a listener, and some Windows builds report state 0 for
    one (#514).
    """

    kind: Kind
    function: str
    family: int
    table_class: int
    row: struct.Struct


_LISTENERS = {  # TCP_TABLE_OWNER_PID_LISTENER
    IPV4: _Table("tcp-ipv4", "GetExtendedTcpTable", IPV4, 3, struct.Struct("<4x4s2s2x4s2s2xI")),
    IPV6: _Table(
        "tcp-ipv6", "GetExtendedTcpTable", IPV6, 3, struct.Struct("<20s2s2x16s4x2s2x4xI")
    ),
}
_UDP = {  # UDP_TABLE_OWNER_PID
    IPV4: _Table("udp-ipv4", "GetExtendedUdpTable", IPV4, 1, struct.Struct("<4s2s2x0s0sI")),
    IPV6: _Table("udp-ipv6", "GetExtendedUdpTable", IPV6, 1, struct.Struct("<20s2s2x0s0sI")),
}


def listener_rows(port: int, family: int | None = None) -> list[tuple[str, int]]:
    """Each TCP listener on ``port`` as (address, process ID), sorted; both families or one."""
    families = (IPV4, IPV6) if family is None else (family,)
    return sorted(row for each in families for row in _rows(_LISTENERS[each], port))


def udp_rows(port: int) -> list[tuple[str, int]]:
    """Each UDP socket bound to ``port`` as (address, process ID), sorted."""
    return sorted(row for table in _UDP.values() for row in _rows(table, port))


def _rows(table: _Table, port: int) -> list[tuple[str, int]]:
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port_number")
    refusal: PortTableUnreadable | None = None
    try:
        raw = _read(table)
        end = 4 + int.from_bytes(raw[:4], "little") * table.row.size
        if end > len(raw):
            raise PortTableUnreadable("port_table_truncated")
        found = []
        for local, held, remote, remote_port, owner in table.row.iter_unpack(raw[4:end]):
            if int.from_bytes(held, "big") == port:
                if any(remote + remote_port):  # A listener has no remote end.
                    raise PortTableUnreadable("port_table_row")
                # An owner of 0 stays: the port is held, by a process Windows does not name.
                found.append((_address(local), owner))
        return found
    except PortTableUnreadable as error:
        refusal = error
        raise
    finally:
        if refusal is not None:
            _report(table.kind, refusal.category, refusal.status)


def _report(kind: Kind, category: Category, status: int) -> None:
    print("[port-table] " + json.dumps({
        "version": 1, "table": kind, "refusal": category, "windows_status": status,
    }), file=sys.stderr, flush=True)


def _read(table: _Table) -> bytes:
    """One whole table. It can grow between two calls, so each retry uses the size asked for."""
    try:
        function = getattr(ctypes.WinDLL("iphlpapi"), table.function)
    except (AttributeError, OSError):  # Not Windows, or a Windows without this table.
        raise PortTableUnreadable("port_table_unavailable") from None
    function.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
        ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32,
    ]
    function.restype = ctypes.c_uint32
    size = ctypes.c_uint32(_FIRST_BYTES)
    for _ in range(_MAX_READS):
        capacity = size.value
        if capacity > _MAX_BYTES:
            break
        buffer = ctypes.create_string_buffer(capacity)
        status = function(
            buffer, ctypes.byref(size), False, table.family, table.table_class, 0
        )
        if status == 0:
            if size.value > capacity:
                raise PortTableUnreadable("port_table_truncated")
            return buffer.raw[: size.value]
        if status != _INSUFFICIENT_BUFFER:
            raise PortTableUnreadable("port_table_api", status)
    raise PortTableUnreadable("port_table_growing")


def _address(local: bytes) -> str:
    """Written as netstat does: 127.0.0.1, [::1], [fe80::1%5]."""
    if len(local) == 4:
        return socket.inet_ntoa(local)
    # The scope id is in host byte order, although its documentation says network order.
    scope = int.from_bytes(local[16:], "little")
    text = socket.inet_ntop(socket.AF_INET6, local[:16])
    return f"[{text}%{scope}]" if scope else f"[{text}]"
