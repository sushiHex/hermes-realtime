"""Let background jobs use only the tools known to read, in every Hermes tool call."""

from __future__ import annotations

# Hermes shows tool_search and tool_describe instead of an MCP tool; both only read the
# tool list. It unwraps their partner tool_call to the real name before the hook. A
# tool_call that still arrives here was not unwrapped, so it stays off the list.
_READ_ONLY_TOOLS = frozenset({
    "mcp__vram__vram_status", "tool_describe", "tool_search", "web_extract", "web_search",
})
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


def register_tool_guard(context: object) -> None:
    get_config = getattr(context, "get_config", None)
    if not callable(get_config):
        return
    selected = get_config("read_only_tools", False)
    if type(selected) is not bool:
        raise ValueError("native read-only tools selection refused")
    if not selected:
        return
    register = getattr(context, "register_hook", None)
    if not callable(register):
        raise RuntimeError("native read-only tools hook registration unavailable")
    register("pre_tool_call", guard_tool_call)
