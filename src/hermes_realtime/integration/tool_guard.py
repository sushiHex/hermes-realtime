"""Let background jobs use only the tools known to read, in every Hermes tool call.

With a project copy configured, a job may also use only one of the project and the web. Web
evidence knows the job, so its middleware decides; this hook, which Hermes asks inside that
middleware, gives the answer. Answering there would bring back files the guard keeps out:
Hermes takes over the arguments cleaned by ``strip`` only when the middleware goes on.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal

from .project_reading import project_copy_configured
from .tool_catalog import PROJECT_TOOLS, THIS_PC_TOOL, WEB_TOOLS

# Hermes shows tool_search and tool_describe instead of an MCP tool; both only read the
# tool list. It unwraps their partner tool_call to the real name before the hook. A
# tool_call that still arrives here was not unwrapped, so it stays off the list.
_READ_ONLY_TOOLS = frozenset({
    "mcp__vram__vram_status", "tool_describe", "tool_search", "web_extract", "web_search",
})
# All the tools Hermes offers a voice companion review. Hermes has its own review whitelist,
# but keeps it on the review's thread and asks this hook on another, so it limits nothing here.
_REVIEW_TOOLS = frozenset({"memory", "skill_manage", "skill_view", "skills_list"})
# After every call, even a blocked one, Hermes looks up these arguments on disk and adds any
# AGENTS.md or similar file it finds there to the result. No listed tool takes one.
_PATH_ARGUMENTS = frozenset({"file_path", "path", "workdir"})
# Unless told 0, this tool returns the command lines of other programs, which can hold secrets.
_STATUS_TOOL = "mcp__vram__vram_status"
_REFUSAL = (
    "Background jobs may only read, and this tool is not on the read-only list. "
    "Do not retry; tell the user what would need to change."
)
_UNRESOLVED = (
    "Nothing ran: tool_call did not name a tool it can call. Use tool_search for the "
    "exact name, then try again. web_search and web_extract are called directly, not "
    "through tool_call."
)
_ONE_KIND = (
    "One job may use project files or the web, never both, so that project text cannot "
    "leave in a web address. That holds until this job ends. The user can ask for this "
    "part as a separate job."
)
# Why a call is blocked, as its evidence line names it, and what the model is told: plain facts,
# because Hermes marks web results as data whose instructions are ignored.
Blocked = Literal[
    "not_read_only", "unresolved", "untied", "web_after_project", "project_after_web"]
_MESSAGES: dict[Blocked, str] = {
    "not_read_only": _REFUSAL,
    "unresolved": _UNRESOLVED,
    "untied": "Not done: this call could not be tied to one running job, so it may use neither "
    "project files nor the web. The user can ask again as a new job.",
    "web_after_project": "Not done: this web call did not run, because this job started with "
    "project files. " + _ONE_KIND,
    "project_after_web": "Not done: no project file was read, because this job started with the "
    "web. " + _ONE_KIND,
}
# Hermes gives the middleware and the hook inside it the same values for one call.
_IDENTITY = ("tool_name", "session_id", "task_id", "turn_id", "api_request_id", "tool_call_id")


@dataclass
class _Decision:
    """The running call and why it is blocked, or None to let it run.

    Hermes asks the hook in the call's context or, when hooks have a timeout, on another thread
    with a copy of it. Every copy shares this object, so clearing ``call`` ends them all.
    """

    call: tuple[str, ...] | None = None
    blocked: Blocked | None = None


_decision: ContextVar[_Decision | None] = ContextVar(
    "hermes-realtime-call-decision", default=None)


def _identity(call: Mapping[str, object]) -> tuple[str, ...] | None:
    """What names one tool call, or None when Hermes did not name it."""
    names = []
    for key in _IDENTITY:
        name = call.get(key)
        if type(name) is not str:
            return None
        names.append(name)
    return tuple(names) if call.get("tool_call_id") else None


@contextlib.contextmanager
def decided(call: Mapping[str, object], blocked: Blocked | None) -> Iterator[None]:
    """Let the hook answer this one call, and no other: block it, or let it run if None."""
    decision = _Decision(_identity(call), blocked)
    _decision.set(decision)
    try:
        yield
    finally:
        decision.call = None


@dataclass(frozen=True)
class ToolGuard:
    """Both answers to one tool call. ``in_review`` says if a companion review is making it."""

    in_review: Callable[[], bool]
    project_copy: bool = False
    this_pc: bool = False

    def _only_reads(self, tool_name: object) -> bool:
        return type(tool_name) is str and (
            tool_name in _READ_ONLY_TOOLS or self.project_copy and tool_name in PROJECT_TOOLS
            or self.this_pc and tool_name == THIS_PC_TOOL)

    def _is_review_tool_in_a_review(self, tool_name: object) -> bool:
        return type(tool_name) is str and tool_name in _REVIEW_TOOLS and self.in_review()

    def check(self, tool_name: object = None, **call: object) -> dict[str, str] | None:
        """Answer Hermes's ``pre_tool_call``: None lets the call run, a block refuses it.

        Hermes runs the call when a hook raises, and ignores a block without a message. This
        only compares exact strs and reads the review marker and the decision for this call,
        which cannot raise. Writing the evidence line can, so a failure there ends there.
        """
        kind: Blocked | None = None
        if self._only_reads(tool_name):
            if self.project_copy and tool_name in WEB_TOOLS | PROJECT_TOOLS:
                decision = _decision.get() or _Decision()
                decided_call, blocked = decision.call, decision.blocked
                if decided_call is None or decided_call != _identity(
                        call | {"tool_name": tool_name}):
                    kind = "untied"
                elif blocked is not None:
                    kind = blocked if blocked in _MESSAGES else "untied"
        elif not self._is_review_tool_in_a_review(tool_name):
            unresolved = type(tool_name) is str and tool_name == "tool_call"
            kind = "unresolved" if unresolved else "not_read_only"
        if kind is None:
            return None
        try:
            return {"action": "block", "message": _MESSAGES[kind]}
        finally:
            with contextlib.suppress(Exception):
                # One write: calls blocked at the same moment would mix a line and its ending.
                print("[hermes-tool-guard] " + json.dumps(
                    {"category": "blocked", "kind": kind, "version": 1}, separators=(",", ":"),
                ) + "\n", end="", flush=True)

    def strip(
        self, tool_name: object = None, args: object = None, **_: object
    ) -> dict[str, dict[object, object]] | None:
        """Answer Hermes's ``tool_request``: the arguments every later step may see.

        A read loses the arguments that name a place on disk, a companion review's own call
        keeps them all (None), and any other call loses them all. Hermes also keeps the
        original arguments when this raises or answers with anything but a dict of ``args``,
        so it reads nothing except an exact dict. The GPU status tool is always told to leave
        out command lines, whatever the model wrote.

        The staged profile's empty working folder already keeps context files out of every
        result, also when Hermes gives up on a call (a timeout or a stop) and goes back to
        its original arguments. Still open for such a call, and for a review's own, is the
        lookup itself: Hermes resolves the path, over the network if it names another host.
        """
        if self._is_review_tool_in_a_review(tool_name):
            return None
        if not self._only_reads(tool_name):
            return {"args": {}}
        kept: dict[object, object] = {}
        if type(args) is dict:
            kept = {key: args[key] for key in args if key not in _PATH_ARGUMENTS}
        if tool_name == _STATUS_TOOL:
            kept["cmdline_chars"] = 0
        return {"args": kept}


def register_tool_guard(context: object, in_review: Callable[[], bool]) -> None:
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
    guard = ToolGuard(
        in_review, project_copy_configured(get_config), get_config(THIS_PC_TOOL, False) is True)
    register_hook("pre_tool_call", guard.check)
    register_middleware("tool_request", guard.strip)
