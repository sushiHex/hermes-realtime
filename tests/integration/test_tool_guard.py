"""Background jobs may only read: anything outside one fixed list of tools is blocked."""

from types import SimpleNamespace

import pytest

from hermes_realtime.integration.tool_guard import guard_tool_call, register_tool_guard
from tests.integration.test_plugin_entrypoint import (
    PluginContextStub,
    hermes_realtime_entry_point,
)

READ_ONLY = {
    "web_search", "web_extract", "mcp__vram__vram_status", "tool_search", "tool_describe",
}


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


@pytest.mark.parametrize("name", [
    "write_file", "patch", "terminal", "process", "execute_code", "delegate_task", "memory",
    "skill_manage", "cronjob", "send_message", "tool_call", "mcp__vram__warm",
    "mcp__other__vram_status", "WEB_SEARCH", " web_search", "web_search\n", "",
    NamedLikeARead("web_search"), b"web_search", None, 1, ["web_search"], {"web_search": 1},
])
def test_everything_else_is_refused_with_a_message(name):
    assert refused(guard_tool_call(tool_name=name, args={"path": "x"}))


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


def test_a_caller_cannot_change_the_next_answer():
    guard_tool_call(tool_name="write_file")["action"] = "allow"
    assert refused(guard_tool_call(tool_name="write_file"))


def context(**settings):
    hooks = []
    return SimpleNamespace(
        get_config=lambda key, default=None: settings.get(key, default),
        register_hook=lambda name, callback: hooks.append((name, callback)),
        hooks=hooks,
    )


@pytest.mark.parametrize("settings", [{}, {"read_only_tools": False}])
def test_nothing_is_registered_without_the_setting(settings):
    plugin = context(**settings)
    register_tool_guard(plugin)
    assert plugin.hooks == []


def test_a_hermes_without_plugin_settings_registers_nothing():
    register_tool_guard(SimpleNamespace(register_hook=pytest.fail))


def test_the_setting_registers_one_hook_for_every_tool_call():
    plugin = context(read_only_tools=True)
    register_tool_guard(plugin)
    assert plugin.hooks == [("pre_tool_call", guard_tool_call)]


@pytest.mark.parametrize("value", ["true", "false", 1, 0, None, {}, []])
def test_a_setting_that_is_not_a_boolean_is_refused(value):
    plugin = context(read_only_tools=value)
    with pytest.raises(ValueError, match="read-only"):
        register_tool_guard(plugin)
    assert plugin.hooks == []


def test_a_selected_guard_that_cannot_be_installed_is_refused():
    with pytest.raises(RuntimeError, match="hook"):
        register_tool_guard(SimpleNamespace(get_config=lambda *_: True))


@pytest.mark.parametrize("selected", [False, True])
def test_the_plugin_entry_point_installs_the_guard_only_when_selected(selected):
    plugin = PluginContextStub("deleg_unused")
    plugin.get_config = lambda key, default=None: (
        selected if key == "read_only_tools" else default
    )
    hermes_realtime_entry_point().load().register(plugin)
    assert plugin.hooks.get("pre_tool_call") is (guard_tool_call if selected else None)
