"""Tell background jobs this PC's disk space, memory, uptime and time, and nothing else.

One tool without arguments returns one fixed record. It goes to the model provider, so it
holds no volume label, account, host, program or path.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import string
import sys
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, get_args

from .tool_catalog import THIS_PC_TOOL

TOOLSET = "hermes-realtime-this-pc"
_DRIVE_FIXED = 3
# Hermes first shows a model only 60 characters of the first sentence, which is just that long.
_DESCRIPTION = (
    "Free disk space, memory, uptime and time of this Windows PC. Takes no arguments. Only "
    "drives that Windows classes as fixed are listed. A TB is 1024 GB."
)

_Refusal = Literal[
    "this-pc-guard-required", "this-pc-setting-refused", "this-pc-tool-unregistered",
    "this-pc-windows-required",
]


class _Memory(ctypes.Structure):
    """MEMORYSTATUSEX, of which only physical memory is used."""

    _fields_ = (
        ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
        ("total", ctypes.c_uint64), ("free", ctypes.c_uint64),
        ("page_file_and_virtual", ctypes.c_uint64 * 5),
    )


def _kernel32() -> Any:
    library = ctypes.WinDLL("kernel32")
    # The default is a signed 32-bit number, which ends after 24 days of uptime.
    library.GetTickCount64.restype = ctypes.c_uint64
    return library


def _size(value: int) -> str:
    """Use TB from 1024 GB up; the rounded size decides, so 1024.0 GB is 1.00 TB."""
    gigabytes = f"{value / 2**30:.1f}"
    return f"{value / 2**40:.2f} TB" if float(gigabytes) >= 1024 else f"{gigabytes} GB"


def _amounts(filled: int, total: int, free: int) -> dict[str, str]:
    """Both numbers ready to say, or neither if Windows did not fill them in."""
    return {
        name: _size(value) if filled else "unreadable"
        for name, value in (("total", total), ("free", free))
    }


def _clock(moment: datetime) -> str:
    """In the offset this PC had at that moment, also across a change of the clocks."""
    return f"{moment.astimezone():%A %Y-%m-%d %H:%M UTC%z}"


def _record() -> dict[str, object]:
    windows = _kernel32()
    drives = []
    target = ctypes.create_unicode_buffer(1024)
    for letter in string.ascii_uppercase:
        root = f"{letter}:\\"
        # A letter made with subst repeats another drive, or waits for a share that is gone.
        if windows.QueryDosDeviceW(root[:2], target, len(target)) and (
                target.value.startswith("\\??\\")):
            continue
        if windows.GetDriveTypeW(root) != _DRIVE_FIXED:
            continue
        free, total = ctypes.c_uint64(), ctypes.c_uint64()
        filled = windows.GetDiskFreeSpaceExW(root, ctypes.byref(free), ctypes.byref(total), None)
        drives.append({"drive": f"{letter}:"} | _amounts(filled, total.value, free.value))
    memory = _Memory(length=ctypes.sizeof(_Memory))
    filled = windows.GlobalMemoryStatusEx(ctypes.byref(memory))
    now, running = datetime.now(UTC), windows.GetTickCount64()
    hours, minutes = divmod(running // 60_000, 60)
    days, hours = divmod(hours, 24)
    return {
        "fixed_drives": drives,
        "memory": _amounts(filled, memory.total, memory.free),
        "windows_running_for": f"{days} days, {hours} hours and {minutes} minutes",
        # Ready to say, so that no model has to subtract.
        "windows_started": _clock(now - timedelta(milliseconds=running)),
        "local_time": _clock(now),
    }


def _answer(arguments: object, **_: object) -> str:
    if type(arguments) is not dict or arguments:
        return json.dumps(
            {"error": f"{THIS_PC_TOOL} takes no arguments; call it again without any"})
    return json.dumps(_record())


def register_this_pc_status(context: object) -> None:
    """Register the tool when the operator switched on the setting that shares its name."""
    get_config = getattr(context, "get_config", None)
    if not callable(get_config):
        return
    selected = get_config(THIS_PC_TOOL, False)
    if selected is False:
        return
    register = getattr(context, "register_tool", None)
    refused: _Refusal | None = None
    try:
        if selected is not True:
            refused = "this-pc-setting-refused"
        elif sys.platform != "win32":
            refused = "this-pc-windows-required"
        elif get_config("read_only_tools") is not True:
            refused = "this-pc-guard-required"
        elif not callable(register) or register(
            name=THIS_PC_TOOL,
            toolset=TOOLSET,
            schema={
                "name": THIS_PC_TOOL,
                "description": _DESCRIPTION,
                "parameters": {
                    "type": "object", "properties": {}, "additionalProperties": False,
                },
            },
            handler=_answer,
            description=_DESCRIPTION,
        ) is None:  # Hermes logs a name clash and returns None instead of raising.
            refused = "this-pc-tool-unregistered"
        if refused is not None:
            raise RuntimeError(refused)
    finally:
        if refused is not None:
            # Hermes only logs the exception and goes on without this plugin.
            with contextlib.suppress(Exception):
                print("[this-pc-status-refused] " + json.dumps({
                    "category": "load_refused",
                    "kind": refused if refused in get_args(_Refusal) else None,
                    "version": 1,
                }, separators=(",", ":")), file=sys.stderr, flush=True)
