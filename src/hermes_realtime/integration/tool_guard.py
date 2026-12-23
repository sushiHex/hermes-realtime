"""Let background jobs use only the tools known to read, in every Hermes tool call."""

from __future__ import annotations

# Hermes shows tool_search and tool_describe instead of an MCP tool; both only read the
# tool list. It unwraps their partner tool_call to the real name before the hook. A
# tool_call that still arrives here was not unwrapped, so it stays off the list.
_READ_ONLY_TOOLS = frozenset({
    "mcp__vram__vram_status", "tool_describe", "tool_search", "web_extract", "web_search",
})
# After every call, even a blocked one, Hermes looks up these arguments on disk and adds any
# AGENTS.md or similar file it finds there to the result. No listed tool takes one.
_PATH_ARGUMENTS = frozenset({"file_path", "path", "workdir"})
_REFUSAL = (
    "Background jobs may only read, and this tool is not on the read-only list. "
    "Do not retry; tell the user what would need to change."
)


def guard_tool_call(tool_name: object = None, **_: object) -> dict[str, str] | None:
    """Answer Hermes's ``pre_tool_call``: None lets the call run, a block refuses it.

    Hermes runs the call when a hook raises, and ignores a block without a message. This
    only compares an exact str with a fixed set, so there is nothing here that can raise.
    """
    if type(tool_name) is str and tool_name in _READ_ONLY_TOOLS:
        return None
    return {"action": "block", "message": _REFUSAL}


def strip_tool_arguments(
    tool_name: object = None, args: object = None, **_: object
) -> dict[str, dict[object, object]]:
    """Answer Hermes's ``tool_request``: the arguments every later step may see.

    A read loses the arguments that name a place on disk; any other call loses them all.
    Hermes keeps the original arguments when this raises or answers with anything but a
    dict of ``args``, so it reads nothing except an exact dict. It also goes back to the
    original arguments for a call it gives up on (a timeout or a stop); this cannot cover that.
    """
    if type(tool_name) is not str or tool_name not in _READ_ONLY_TOOLS or type(args) is not dict:
        return {"args": {}}
    return {"args": {key: args[key] for key in args if key not in _PATH_ARGUMENTS}}


def register_tool_guard(context: object) -> None:
    get_config = getattr(context, "get_config", None)
    if not callable(get_config):
        return
    selected = get_config("read_only_tools", False)
    if type(selected) is not bool:
        raise ValueError("native read-only tools selection refused")
    if not selected:
        return
    register_hook = getattr(context, "register_hook", None)
    register_middleware = getattr(context, "register_middleware", None)
    if not callable(register_hook) or not callable(register_middleware):
        raise RuntimeError("native read-only tools registration unavailable")
    register_hook("pre_tool_call", guard_tool_call)
    register_middleware("tool_request", strip_tool_arguments)
