"""The one tool that tells a job this PC's basic numbers, and the only things it tells."""

import contextlib
import ctypes
import io
import json
import os
import re
import shutil
import string
import sys
import time
from ctypes import wintypes
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from hermes_realtime.integration import this_pc_status
from hermes_realtime.integration.tool_catalog import THIS_PC_TOOL
from tests.integration.test_project_reading import PluginContext, full_configuration, listed

GB = 2**30
FIXED = 3
# Unknown, no such drive, removable, network, CD and RAM disk, as GetDriveTypeW numbers them.
OTHER_KINDS = (0, 1, 2, 4, 5, 6)
TIME_FORMAT = "%A %Y-%m-%d %H:%M UTC%z"
NAMES = {"fixed_drives", "memory", "windows_running_for", "windows_started", "local_time"}
AMOUNT = r"\d+\.\d GB|\d+\.\d\d TB"
ON = {THIS_PC_TOOL: True, "read_only_tools": True}


class Windows:
    """The five questions the tool asks Windows, answered from ``drives`` and fixed numbers.

    ``drives`` gives each letter its kind and, for a fixed one, total and free bytes or None
    when it cannot be read. Windows leaves whatever was there in the output of a failed call.
    """

    def __init__(self, drives, memory=(64 * GB, 16 * GB), uptime_ms=0, substituted=None):
        self.drives, self.memory, self.uptime_ms = drives, memory, uptime_ms
        self.substituted = substituted or {}

    def QueryDosDeviceW(self, letter, target, size):
        assert re.fullmatch("[A-Z]:", letter) and len(target) == size
        target.value = self.substituted.get(letter[0], "\\Device\\HarddiskVolume3")
        return len(target.value) + 2

    def GetDriveTypeW(self, root):
        assert re.fullmatch(r"[A-Z]:\\", root)
        assert root[0] not in self.substituted, "this question can wait 20 seconds on a dead share"
        return self.drives.get(root[0], (1,))[0]

    def GetDiskFreeSpaceExW(self, root, free, total, _):
        kind, amounts = self.drives[root[0]]
        assert kind == FIXED, "only a fixed drive may be asked for its size"
        total._obj.value, free._obj.value = amounts or (7 * GB, 7 * GB)
        return int(amounts is not None)

    def GlobalMemoryStatusEx(self, status):
        assert status._obj.length == ctypes.sizeof(status._obj) == 64
        status._obj.total, status._obj.free = self.memory or (7 * GB, 7 * GB)
        return int(self.memory is not None)

    def GetTickCount64(self):
        return self.uptime_ms


def register(configured):
    """Register against the public signature at hermes_cli/plugins.py:1778 of the pinned source."""
    tools = {}

    def register_tool(*, name, toolset, schema, handler, description):
        tools[name] = SimpleNamespace(
            toolset=toolset, schema=schema, handler=handler, description=description)
        return object()

    this_pc_status.register_this_pc_status(SimpleNamespace(
        get_config=lambda key, default=None: configured.get(key, default),
        register_tool=register_tool,
    ))
    return tools


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(this_pc_status.sys, "platform", "win32")


@pytest.fixture
def tool(windows):
    [(name, registered)] = register(ON).items()
    assert name == registered.schema["name"] == THIS_PC_TOOL == "this_pc_status"
    return registered


@pytest.fixture
def ask(tool, monkeypatch):
    def answer(system):
        monkeypatch.setattr(this_pc_status, "_kernel32", lambda: system)
        # Hermes passes its own keywords beside the arguments (model_tools.py:1554-1559).
        raw = tool.handler({}, task_id="t", session_id="s", user_task=None)
        assert type(raw) is str
        return raw
    return answer


# --- what the record holds ------------------------------------------------------------------


def test_the_record_is_exactly_these_ready_made_values(ask):
    system = Windows(
        # A disk sold as one terabyte, and one of eight, counted in 1024s.
        {"C": (FIXED, (1_000_204_886_016, 132_499_000_000)), "D": (FIXED, (8001 * 10**9, 0))},
        memory=(68_633_227_264, 28_894_000_000),
        # Past 2**32 milliseconds, where the older 32-bit counter starts again.
        uptime_ms=((100 * 24 + 5) * 60 + 59) * 60_000 + 59_999,
    )
    record = json.loads(ask(system))
    for name in ("windows_started", "local_time"):
        assert datetime.strptime(record.pop(name), TIME_FORMAT).tzinfo is not None
    assert record == {
        "fixed_drives": [
            {"drive": "C:", "total": "931.5 GB", "free": "123.4 GB"},
            {"drive": "D:", "total": "7.28 TB", "free": "0.0 GB"},
        ],
        "memory": {"total": "63.9 GB", "free": "26.9 GB"},
        "windows_running_for": "100 days, 5 hours and 59 minutes",
    }


@pytest.mark.parametrize(
    ("size", "said"),
    [
        (0, "0.0 GB"),
        (1023.9 * GB, "1023.9 GB"),
        (1023.94 * GB, "1023.9 GB"),
        (1023.96 * GB, "1.00 TB"),
        (1024 * GB, "1.00 TB"),
        (3734.2 * GB, "3.65 TB"),
    ],
)
def test_drives_and_memory_change_to_terabytes_at_1024_gigabytes(ask, size, said):
    amounts = (int(size), int(size))
    record = json.loads(ask(Windows({"C": (FIXED, amounts)}, memory=amounts)))
    expected = {"total": said, "free": said}
    assert record["fixed_drives"] == [{"drive": "C:"} | expected]
    assert record["memory"] == expected


def test_the_time_is_local_and_says_its_weekday_and_offset(ask):
    given = json.loads(ask(Windows({})))["local_time"]
    told = datetime.strptime(given, TIME_FORMAT)
    assert timedelta(0) <= datetime.now(UTC) - told < timedelta(minutes=2)
    assert told.strftime("%z") == time.strftime("%z")
    assert told.strftime(TIME_FORMAT) == given


# Half a year apart, so that one of them lies across a change of the clocks where there is one.
@pytest.mark.parametrize("days", [0, 7, 182])
def test_the_start_is_the_time_minus_the_uptime_in_the_offset_of_that_day(ask, days):
    uptime = timedelta(days=days, hours=5, minutes=59)
    earliest = datetime.now(UTC) - uptime
    record = json.loads(ask(Windows({}, uptime_ms=uptime // timedelta(milliseconds=1))))
    given = record["windows_started"]
    told = datetime.strptime(given, TIME_FORMAT)
    # The record has whole minutes.
    assert timedelta(minutes=-1) < told - earliest < timedelta(minutes=1)
    assert told.strftime("%z") == time.strftime("%z", time.localtime(told.timestamp()))
    assert told.strftime(TIME_FORMAT) == given


@pytest.mark.parametrize("kind", OTHER_KINDS)
def test_only_a_fixed_drive_is_listed_or_asked_for_its_size(ask, kind):
    record = json.loads(ask(Windows({"C": (FIXED, (2 * GB, GB)), "E": (kind, None)})))
    assert [drive["drive"] for drive in record["fixed_drives"]] == ["C:"]


@pytest.mark.parametrize("target", [r"\??\C:\Windows", r"\??\UNC\server\share"])
def test_a_letter_that_only_stands_for_a_folder_is_left_out_without_asking_it(ask, target):
    drives = {"C": (FIXED, (2 * GB, GB)), "S": (FIXED, (2 * GB, GB))}
    record = json.loads(ask(Windows(drives, substituted={"S": target})))
    assert [drive["drive"] for drive in record["fixed_drives"]] == ["C:"]


def test_what_cannot_be_read_says_so_and_leaves_the_rest_alone(ask):
    drives = {"C": (FIXED, (2 * GB, GB)), "D": (FIXED, None), "E": (FIXED, (4 * GB, 3 * GB))}
    record = json.loads(ask(Windows(drives, memory=None)))
    assert record["fixed_drives"] == [
        {"drive": "C:", "total": "2.0 GB", "free": "1.0 GB"},
        {"drive": "D:", "total": "unreadable", "free": "unreadable"},
        {"drive": "E:", "total": "4.0 GB", "free": "3.0 GB"},
    ]
    assert record["memory"] == {"total": "unreadable", "free": "unreadable"}
    assert record["windows_running_for"] == "0 days, 0 hours and 0 minutes"


def test_every_letter_at_the_largest_size_is_listed_in_a_small_answer(ask):
    most = 2**64 - 1
    longest = timedelta(days=9_999) // timedelta(milliseconds=1)
    system = Windows(
        dict.fromkeys(string.ascii_uppercase, (FIXED, (most, most))), (most, most), longest)
    raw = ask(system)
    assert [drive["drive"][0] for drive in json.loads(raw)["fixed_drives"]] == list(
        string.ascii_uppercase)
    assert len(raw) < 2_500


class MoreThanADict(dict):
    pass


@pytest.mark.parametrize("arguments", [
    {"drive": "C:"}, {"drive": None}, {"path": "C:/"}, None, [], "", "C:", MoreThanADict(),
])
def test_any_argument_is_refused_before_anything_is_read(tool, monkeypatch, arguments):
    monkeypatch.setattr(this_pc_status, "_kernel32", lambda: pytest.fail("Windows was asked"))
    monkeypatch.setattr(this_pc_status, "datetime", None)
    assert json.loads(tool.handler(arguments, task_id="t")) == {
        "error": "this_pc_status takes no arguments; call it again without any"}


# --- against the real Windows ---------------------------------------------------------------


class Performance(ctypes.Structure):
    """PERFORMANCE_INFORMATION, which counts memory in pages."""

    _fields_ = [
        ("size", wintypes.DWORD),
        *[(name, ctypes.c_size_t) for name in (
            "committed", "commit_limit", "commit_peak", "total", "available", "cache",
            "kernel_total", "kernel_paged", "kernel_nonpaged", "page")],
        *[(name, wintypes.DWORD) for name in ("handles", "processes", "threads")],
    ]


def running_minutes():
    """How long Windows has been running, by its interrupt clock, which also counts sleep."""
    elapsed = ctypes.c_uint64()
    clock = ctypes.WinDLL("api-ms-win-core-realtime-l1-1-1").QueryInterruptTime
    clock.restype = None
    clock(ctypes.byref(elapsed))
    return elapsed.value // (10**7 * 60)


@pytest.mark.skipif(sys.platform != "win32", reason="reads the real Windows")
def test_the_values_agree_with_a_second_reading_of_this_pc(tool):
    earliest = running_minutes()
    raw = tool.handler({}, task_id="t")
    latest = running_minutes()
    record = json.loads(raw)
    # Every value fits one narrow shape, so no label, name or path can be in one.
    assert set(record) == NAMES
    assert os.environ["SYSTEMDRIVE"] in [drive["drive"] for drive in record["fixed_drives"]]

    def agrees(given, total, free):
        assert all(re.fullmatch(AMOUNT, given[name]) for name in ("total", "free"))
        said = {}
        for name in ("total", "free"):
            number, unit = given[name].split()
            said[name] = float(number) * (1024 if unit == "TB" else 1)
        # Two decimals of a TB are about 10 GB, so the last digit may be 5 GB off.
        assert abs(said["total"] - total / GB) <= (5.2 if total >= 1024 * GB else 0.1)
        # Other programs go on working between the two readings; allow them two GB more.
        assert abs(said["free"] - free / GB) <= 2 + (5.2 if free >= 1023 * GB else 0.1)

    for drive in record["fixed_drives"]:
        assert set(drive) == {"drive", "total", "free"}
        assert re.fullmatch("[A-Z]:", drive["drive"])
        try:
            usage = shutil.disk_usage(drive["drive"] + "\\")
        except OSError:
            assert (drive["total"], drive["free"]) == ("unreadable", "unreadable")
        else:
            agrees(drive, usage.total, usage.free)

    second = Performance(size=ctypes.sizeof(Performance))
    assert ctypes.WinDLL("psapi").GetPerformanceInfo(ctypes.byref(second), second.size)
    assert set(record["memory"]) == {"total", "free"}
    agrees(record["memory"], second.total * second.page, second.available * second.page)

    days, hours, minutes = map(int, re.fullmatch(
        r"(\d+) days, (\d+) hours and (\d+) minutes", record["windows_running_for"]).groups())
    assert hours < 24 and minutes < 60
    # Both clocks round down to a minute, and they can turn over at slightly different times.
    assert earliest - 1 <= (days * 24 + hours) * 60 + minutes <= latest + 1
    told, started = (datetime.strptime(record[name], TIME_FORMAT)
                     for name in ("local_time", "windows_started"))
    assert earliest - 1 <= (told - started) // timedelta(minutes=1) <= latest + 1


@pytest.mark.skipif(sys.platform != "win32", reason="reads the real Windows")
def test_the_uptime_counter_is_read_whole():
    # ctypes takes a result for a signed 32-bit number, which ends after 24 days of uptime.
    assert this_pc_status._kernel32().GetTickCount64.restype is ctypes.c_uint64


# --- registration ---------------------------------------------------------------------------


def test_the_schema_has_no_arguments_and_its_first_line_says_what_it_returns(tool):
    assert tool.toolset == "hermes-realtime-this-pc"
    assert tool.schema["parameters"] == {
        "type": "object", "properties": {}, "additionalProperties": False}
    description = tool.schema["description"]
    assert description == tool.description and len(description) <= 400
    line = listed(description)
    assert line == "Free disk space, memory, uptime and time of this Windows PC."
    assert description.startswith(line + " ")


@pytest.mark.parametrize("context", [
    SimpleNamespace(), SimpleNamespace(get_config=lambda key, default=None: default),
    SimpleNamespace(get_config={THIS_PC_TOOL: False}.get),
])
@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_nothing_is_registered_or_said_unless_it_is_switched_on(
    monkeypatch, capsys, platform, context,
):
    monkeypatch.setattr(this_pc_status.sys, "platform", platform)
    context.register_tool = lambda **_: pytest.fail("registered without the setting")
    this_pc_status.register_this_pc_status(context)
    assert capsys.readouterr() == ("", "")


@contextlib.contextmanager
def refuses(kind):
    """One refusal, and exactly one line that says no more than its word."""
    out, err = io.StringIO(), io.StringIO()
    with (
        contextlib.redirect_stdout(out), contextlib.redirect_stderr(err),
        pytest.raises(RuntimeError, match=f"^{kind}$"),
    ):
        yield
    assert out.getvalue() == ""
    assert err.getvalue() == (
        f'[this-pc-status-refused] {{"category":"load_refused","kind":"{kind}","version":1}}\n')


@pytest.mark.parametrize("value", [None, 1, 0, "true", "false", {}, []])
def test_a_setting_that_is_not_a_boolean_is_refused(windows, value):
    with refuses("this-pc-setting-refused"):
        register(ON | {THIS_PC_TOOL: value})


@pytest.mark.parametrize("value", [False, None, 1, "true"])
def test_it_is_refused_without_the_read_only_guard(windows, value):
    with refuses("this-pc-guard-required"):
        register(ON | {"read_only_tools": value})


@pytest.mark.parametrize("platform", ["linux", "darwin", "cygwin"])
def test_it_is_refused_off_windows(monkeypatch, platform):
    monkeypatch.setattr(this_pc_status.sys, "platform", platform)
    with refuses("this-pc-windows-required"):
        register(ON)


@pytest.mark.parametrize("extra", [{}, {"register_tool": lambda **_: None}])
def test_a_tool_hermes_did_not_register_is_refused(windows, extra):
    # Hermes logs a name clash and returns None instead of raising.
    with refuses("this-pc-tool-unregistered"):
        this_pc_status.register_this_pc_status(SimpleNamespace(get_config=ON.get, **extra))


def test_a_failed_write_does_not_change_the_refusal(windows, monkeypatch):
    writes = []

    class Broken:
        def write(self, text):
            writes.append(text)
            raise OSError("synthetic broken stream")

    monkeypatch.setattr(this_pc_status.sys, "stderr", Broken())
    with pytest.raises(RuntimeError, match="^this-pc-setting-refused$"):
        register(ON | {THIS_PC_TOOL: 1})
    assert len(writes) == 1


@pytest.fixture
def plugin(monkeypatch):
    from hermes_realtime import hermes_plugin

    monkeypatch.setattr(hermes_plugin, "_runtime", None)
    for name in ("HERMES_REALTIME_COMPANION_PORT", "HERMES_REALTIME_COMPANION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    return hermes_plugin


def test_the_plugin_adds_only_this_tool_and_a_refusal_leaves_nothing_behind(plugin, windows):
    # The pinned loader never removes a platform handler (hermes_cli/plugins.py:3152), so
    # nothing may be registered before every refusal has had its turn.
    configured = full_configuration(None)
    del configured["project_snapshot"]
    without, switched_on = PluginContext(configured), PluginContext(configured | ON)
    plugin.register(without)
    plugin.register(switched_on)
    assert sorted(switched_on.registered) == sorted([*without.registered, THIS_PC_TOOL])

    refused = PluginContext(configured | {THIS_PC_TOOL: 1})
    with refuses("this-pc-setting-refused"):
        plugin.register(refused)
    assert refused.registered == []
