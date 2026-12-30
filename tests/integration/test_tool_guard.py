"""Background jobs may only read: anything outside one fixed list of tools is blocked."""

import io
import sys
from types import SimpleNamespace

import pytest

from hermes_realtime.companion.review import voice_review_running
from hermes_realtime.integration.tool_guard import ToolGuard, register_tool_guard
from tests.integration.test_plugin_entrypoint import (
    PluginContextStub,
    hermes_realtime_entry_point,
)

READ_ONLY = {
    "web_search", "web_extract", "mcp__vram__vram_status", "tool_search", "tool_describe",
}
REVIEW = {"memory", "skill_manage", "skill_view", "skills_list"}
STATUS = "mcp__vram__vram_status"
guard_tool_call = ToolGuard(lambda: False).check
strip_tool_arguments = ToolGuard(lambda: False).strip


class NamedLikeARead(str):
    """Equal to a read-only name, but not an exact str."""


def refused(result):
    # Hermes ignores a block that has no message, and the call would then run.
    return (
        type(result) is dict
        and set(result) == {"action", "message"}
        and result["action"] == "block"
        and type(result["message"]) is str
        and bool(result["message"].strip())
    )


@pytest.mark.parametrize("name", sorted(READ_ONLY))
def test_a_tool_that_only_reads_runs(name):
    assert guard_tool_call(tool_name=name, args={}, session_id="s", task_id="t") is None


@pytest.mark.parametrize("name", ["project_list", "project_read", "project_search"])
def test_a_project_tool_counts_as_a_read_only_with_a_project_copy(name):
    given = {"file": "README.md", **PATHS}
    with_copy = ToolGuard(lambda: False, project_copy=True)
    assert strip_tool_arguments(tool_name=name, args=given) == {"args": {}}
    assert with_copy.strip(tool_name=name, args=given) == {"args": {"file": "README.md"}}
    # Which job may use it is decided per call; see test_one_kind_per_job.py.
    assert guard_tool_call(tool_name=name) == guard_tool_call(tool_name="write_file")
    assert with_copy.check(tool_name=name) != guard_tool_call(tool_name=name)
    assert with_copy.check(tool_name="write_file") == guard_tool_call(tool_name="write_file")


NOT_LISTED = [
    "write_file", "patch", "terminal", "process", "execute_code", "delegate_task", "memory",
    "skill_manage", "cronjob", "send_message", "tool_call", "mcp__vram__warm",
    "project_list", "project_read", "project_search",
    "mcp__other__vram_status", "WEB_SEARCH", " web_search", "web_search\n", "",
    NamedLikeARead("web_search"), b"web_search", None, 1, ["web_search"], {"web_search": 1},
]


@pytest.mark.parametrize("name", NOT_LISTED)
def test_everything_else_is_refused_with_a_message(name):
    assert refused(guard_tool_call(tool_name=name, args={"path": "x"}))


def test_this_pc_status_runs_only_when_it_is_switched_on():
    switched_on = ToolGuard(lambda: False, this_pc=True)
    assert refused(guard_tool_call(tool_name="this_pc_status"))
    assert strip_tool_arguments(tool_name="this_pc_status", args={"x": 1}) == {"args": {}}
    assert switched_on.check(tool_name="this_pc_status") is None
    # Every other argument stays, so that the tool can refuse it.
    assert switched_on.strip(tool_name="this_pc_status", args={"x": 1}) == {"args": {"x": 1}}


@pytest.mark.parametrize("name", [
    *sorted(READ_ONLY), *NOT_LISTED, "skill_view", "skills_list", "THIS_PC_STATUS",
    "mcp__other__this_pc_status", NamedLikeARead("this_pc_status"), b"this_pc_status",
    ["this_pc_status"],
])
@pytest.mark.parametrize("in_review", [False, True])
@pytest.mark.parametrize("project_copy", [False, True])
def test_this_pc_status_changes_the_answer_for_no_other_tool(name, in_review, project_copy):
    off, on = (
        ToolGuard(lambda: in_review, project_copy=project_copy, this_pc=switched_on)
        for switched_on in (False, True))
    given = {"query": "q", **PATHS}
    assert on.check(tool_name=name, args=given) == off.check(tool_name=name, args=given)
    assert on.strip(tool_name=name, args=given) == off.strip(tool_name=name, args=given)


def test_a_call_with_no_tool_name_is_refused():
    assert refused(guard_tool_call())


def test_the_answer_never_depends_on_the_arguments():
    class Hostile:
        def __getattribute__(self, name):
            raise RuntimeError("the guard must not look at arguments")

    assert refused(guard_tool_call(tool_name="write_file", args=Hostile()))
    assert guard_tool_call(tool_name="web_search", args=Hostile()) is None


def test_the_message_does_not_offer_an_approval():
    message = guard_tool_call(tool_name="write_file")["message"].casefold()
    assert "do not retry" in message
    assert "approv" not in message and "permission" not in message


@pytest.mark.parametrize("in_review", [False, True])
def test_a_tool_call_that_named_no_tool_is_refused_but_may_be_corrected(in_review):
    # Hermes puts the real name in its place whenever it can make the call.
    answer = ToolGuard(lambda: in_review).check(tool_name="tool_call", args={})
    assert answer == {"action": "block", "message": (
        "Nothing ran: tool_call did not name a tool it can call. Use tool_search for the "
        "exact name, then try again. web_search and web_extract are called directly, not "
        "through tool_call."
    )}
    assert {"web_search", "web_extract", "tool_search"} <= READ_ONLY


def evidence(kind):
    return f'[hermes-tool-guard] {{"category":"blocked","kind":"{kind}","version":1}}\n'


@pytest.mark.parametrize("in_review", [False, True])
@pytest.mark.parametrize(("name", "kind"), [
    ("write_file", "not_read_only"), ("synthetic-private-name", "not_read_only"),
    ('"}\n[synthetic-private] {', "not_read_only"), (NamedLikeARead("tool_call"), "not_read_only"),
    (None, "not_read_only"), (["synthetic-private"], "not_read_only"), ("tool_call", "unresolved"),
])
def test_a_blocked_call_writes_one_line_with_only_its_kind(monkeypatch, in_review, name, kind):
    writes = []
    stream = SimpleNamespace(
        write=lambda text: text and writes.append(text), flush=lambda: writes.append("flushed"))
    monkeypatch.setattr(sys, "stdout", stream)
    assert refused(ToolGuard(lambda: in_review).check(
        tool_name=name, args={"path": "synthetic-private"}, session_id="s", tool_call_id="t"))
    # One write, so that calls blocked at the same moment cannot mix their lines.
    assert writes == [evidence(kind), "flushed"]


def test_an_allowed_call_writes_nothing(capsys):
    guard = ToolGuard(lambda: True)
    for name in sorted(READ_ONLY | REVIEW):
        assert guard.check(tool_name=name, args={}) is None
        guard.strip(tool_name=name, args={})
    assert capsys.readouterr() == ("", "")


def closed_file():
    stream = io.StringIO()
    stream.close()
    return stream


def failing(method, error):
    def fail(*_):
        raise error

    return SimpleNamespace(**({"write": len, "flush": lambda: None} | {method: fail}))


@pytest.mark.parametrize("stream", [
    None, closed_file(), failing("write", OSError("synthetic")),
    failing("write", ValueError("synthetic")), failing("write", RuntimeError("synthetic")),
    failing("flush", OSError("synthetic")), failing("flush", ValueError("synthetic")),
], ids=["none", "closed", "write-os", "write-value", "write-other", "flush-os", "flush-value"])
@pytest.mark.parametrize("name", ["write_file", "tool_call"])
def test_a_call_stays_blocked_when_its_line_cannot_be_written(monkeypatch, name, stream):
    # Hermes runs the call when a hook raises.
    expected = guard_tool_call(tool_name=name)
    monkeypatch.setattr(sys, "stdout", stream)
    answer = guard_tool_call(tool_name=name)
    monkeypatch.undo()
    assert refused(answer) and answer == expected


def test_a_caller_cannot_change_the_next_answer():
    guard_tool_call(tool_name="write_file")["action"] = "allow"
    assert refused(guard_tool_call(tool_name="write_file"))


PATHS = {"path": "sub/a.txt", "file_path": "sub/b.txt", "workdir": "sub"}


@pytest.mark.parametrize("name", sorted(READ_ONLY - {STATUS}))
def test_a_read_keeps_its_arguments_but_names_no_place_on_disk(name):
    given = {"query": "q", "urls": ["https://example.invalid/"], "limit": 0, **PATHS}
    assert strip_tool_arguments(tool_name=name, args=given, original_args=given) == {
        "args": {"query": "q", "urls": ["https://example.invalid/"], "limit": 0}
    }
    assert given.keys() > PATHS.keys()


@pytest.mark.parametrize("in_review", [False, True])
@pytest.mark.parametrize("written", [
    {}, *({"cmdline_chars": value} for value in (160, 0, None, True, False, "0")),
])
def test_a_status_call_always_leaves_out_command_lines(written, in_review):
    given = {"other": [1], **written, **PATHS}
    before = dict(given)
    answer = ToolGuard(lambda: in_review).strip(tool_name=STATUS, args=given, original_args=given)
    assert answer == {"args": {"other": [1], "cmdline_chars": 0}}
    # The tool refuses False, which equals 0.
    assert type(answer["args"]["cmdline_chars"]) is int
    assert given == before


@pytest.mark.parametrize("written", [{}, {"cmdline_chars": 160}])
@pytest.mark.parametrize("name", [
    *sorted(READ_ONLY - {STATUS}), "project_list", "project_read", "project_search",
    "this_pc_status",
])
def test_no_other_read_has_that_argument_changed(name, written):
    guard = ToolGuard(lambda: False, project_copy=True, this_pc=True)
    assert guard.strip(tool_name=name, args=dict(written)) == {"args": written}


@pytest.mark.parametrize("name", [
    "write_file", "terminal", "tool_call", "mcp__vram__warm", "mcp__other__vram_status", "",
    NamedLikeARead("web_search"), NamedLikeARead(STATUS), b"web_search", None, 1, ["web_search"],
])
def test_a_refused_call_loses_every_argument(name):
    given = {"command": "cat sub/a.txt", "content": "x", **PATHS}
    assert strip_tool_arguments(tool_name=name, args=given) == {"args": {}}


class Hostile(dict):
    def __iter__(self):
        raise RuntimeError("only an exact dict may be read")


@pytest.mark.parametrize("given", [None, "path", ["path"], 1, Hostile(path="sub/a.txt")])
def test_arguments_that_are_not_an_exact_dict_are_dropped(given):
    # Hermes keeps the original arguments when middleware raises or returns anything else.
    assert strip_tool_arguments(tool_name="web_search", args=given) == {"args": {}}
    # Without the argument, the status tool returns the start of every command line.
    answer = strip_tool_arguments(tool_name=STATUS, args=given)
    assert answer == {"args": {"cmdline_chars": 0}}
    assert type(answer["args"]["cmdline_chars"]) is int


def test_a_call_with_nothing_in_it_has_its_arguments_dropped():
    assert strip_tool_arguments() == {"args": {}}


@pytest.mark.parametrize("name", sorted(REVIEW))
def test_a_review_tool_runs_with_its_arguments_only_inside_a_companion_review(name):
    given = {"action": "add", "content": "x", **PATHS}
    inside, outside = ToolGuard(lambda: True), ToolGuard(lambda: False)
    assert inside.check(tool_name=name, args=given) is None
    # Hermes keeps the arguments it has when middleware answers None.
    assert inside.strip(tool_name=name, args=given) is None
    assert refused(outside.check(tool_name=name, args=given))
    assert outside.strip(tool_name=name, args=given) == {"args": {}}


@pytest.mark.parametrize("name", [
    "write_file", "patch", "terminal", "execute_code", "delegate_task", "cronjob", "read_file",
    "search_files", "tool_call", "mcp__vram__warm", "MEMORY", "", NamedLikeARead("memory"),
    b"memory", None, 1, ["memory"], {"memory": 1},
])
def test_a_companion_review_gets_no_other_tool(name):
    inside = ToolGuard(lambda: True)
    assert refused(inside.check(tool_name=name, args=PATHS))
    assert inside.strip(tool_name=name, args=PATHS) == {"args": {}}


def test_a_companion_review_changes_nothing_for_a_tool_that_only_reads():
    inside = ToolGuard(lambda: True)
    assert inside.check(tool_name="web_search") is None
    assert inside.strip(tool_name="web_search", args={"query": "q", **PATHS}) == {
        "args": {"query": "q"}
    }


def bound(callback):
    return callback.__self__, callback.__name__


def context(**settings):
    hooks, middleware = [], []
    return SimpleNamespace(
        get_config=lambda key, default=None: settings.get(key, default),
        register_hook=lambda name, callback: hooks.append((name, callback)),
        register_middleware=lambda kind, callback: middleware.append((kind, callback)),
        hooks=hooks, middleware=middleware,
    )


@pytest.mark.parametrize("settings", [{}, {"read_only_tools": False}])
def test_nothing_is_registered_without_the_setting(settings):
    plugin = context(**settings)
    register_tool_guard(plugin, pytest.fail)
    assert plugin.hooks == plugin.middleware == []


def test_a_hermes_without_plugin_settings_registers_nothing():
    register_tool_guard(SimpleNamespace(register_hook=pytest.fail), pytest.fail)


def test_the_setting_registers_one_hook_and_one_middleware_for_every_tool_call():
    plugin = context(read_only_tools=True)
    register_tool_guard(plugin, pytest.fail)
    guard = ToolGuard(pytest.fail)
    assert [(name, *bound(hook)) for name, hook in plugin.hooks] == [
        ("pre_tool_call", guard, "check")]
    assert [(kind, *bound(call)) for kind, call in plugin.middleware] == [
        ("tool_request", guard, "strip")]


@pytest.mark.parametrize(("settings", "this_pc"), [
    ({}, False), ({"this_pc_status": False}, False), ({"this_pc_status": 1}, False),
    ({"this_pc_status": True}, True),
])
def test_only_its_own_setting_lets_this_pc_status_through(settings, this_pc):
    plugin = context(read_only_tools=True, **settings)
    register_tool_guard(plugin, pytest.fail)
    guard = ToolGuard(pytest.fail, this_pc=this_pc)
    assert [bound(hook) for _, hook in plugin.hooks] == [(guard, "check")]
    assert [bound(call) for _, call in plugin.middleware] == [(guard, "strip")]


@pytest.mark.parametrize("value", ["true", "false", 1, 0, None, {}, []])
def test_a_setting_that_is_not_a_boolean_is_refused(value):
    plugin = context(read_only_tools=value)
    with pytest.raises(ValueError, match="read-only"):
        register_tool_guard(plugin, pytest.fail)
    assert plugin.hooks == plugin.middleware == []


@pytest.mark.parametrize("missing", ["register_hook", "register_middleware"])
def test_a_guard_that_cannot_be_fully_installed_is_refused(missing):
    plugin = context(read_only_tools=True)
    delattr(plugin, missing)
    with pytest.raises(RuntimeError, match="registration unavailable"):
        register_tool_guard(plugin, pytest.fail)
    assert plugin.hooks == plugin.middleware == []


@pytest.mark.parametrize("selected", [False, True])
def test_the_plugin_entry_point_installs_the_guard_only_when_selected(selected):
    plugin = PluginContextStub("deleg_unused")
    plugin.get_config = lambda key, default=None: (
        selected if key == "read_only_tools" else default
    )
    middleware = {}
    plugin.register_middleware = middleware.__setitem__
    hermes_realtime_entry_point().load().register(plugin)
    assert ("pre_tool_call" in plugin.hooks) is selected
    assert set(middleware) == ({"tool_request"} if selected else set())
    if selected:
        guard = ToolGuard(voice_review_running)
        assert bound(plugin.hooks["pre_tool_call"]) == (guard, "check")
        assert bound(middleware["tool_request"]) == (guard, "strip")
