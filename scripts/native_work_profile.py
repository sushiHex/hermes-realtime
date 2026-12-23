"""Stage an explicit native-work profile with one reviewed read-only MCP tool.

The caller supplies the reviewed launcher identity; this helper never discovers
credentials, starts a process, or selects capabilities from a task objective.
"""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024  # The plugin that loads the project copy refuses more.


@dataclass(frozen=True)
class StatusServer:
    command: Path
    sha256: str
    state_dir: Path
    python_user_base: Path | None = None


def web_evidence_selected(config: dict[str, Any]) -> bool:
    """Read an explicit deployment choice; never infer grounding from tool names."""
    settings = config.get("plugins", {}).get("entries", {}).get(
        "hermes-realtime", {}
    ).get("settings", {})
    selected = settings.get("web_evidence", False)
    if type(selected) is not bool:
        raise ValueError("native web evidence selection refused")
    if selected:
        presentation = settings.get("presentation")
        if type(presentation) is not dict:
            raise NativeProfileRefusal("native_web_presentation_config")
    return selected


class NativeProfileRefusal(ValueError):
    """A fixed, content-free category the preview retains as refusal evidence."""


def _background_toolsets(entry: dict[str, Any], settings: dict[str, Any]) -> list[str]:
    """The only accepted toolsets: each of the plugin's own exactly when its setting is on.

    Hermes enables a registered plugin toolset that the platform list omits, so the setting
    without its toolset would hand the worker tools this profile does not declare.
    """
    # Hermes also reads a plugin setting from the entry's former ``config`` location.
    former = _section(entry, "config", "plugin_settings_refused")
    if "project_snapshot" in former:
        raise NativeProfileRefusal("project_snapshot_refused")
    this_pc = settings.get("this_pc_status", False)
    if "this_pc_status" in former or type(this_pc) is not bool:
        raise NativeProfileRefusal("this_pc_status_refused")
    this_pc_toolset = ["hermes-realtime-this-pc"] if this_pc else []
    if "project_snapshot" not in settings:
        return ["web", "mcp-vram", *this_pc_toolset]
    # Web evidence keeps a job that read the project away from the web.
    if settings.get("web_evidence") is not True:
        raise NativeProfileRefusal("project_web_evidence_refused")
    snapshot = settings["project_snapshot"]
    if (
        type(snapshot) is not dict
        or set(snapshot) != {"path", "sha256"}
        or type(snapshot["path"]) is not str
        or not Path(snapshot["path"]).is_absolute()
        or type(snapshot["sha256"]) is not str
        or re.fullmatch(r"[0-9a-f]{64}", snapshot["sha256"]) is None
    ):
        raise NativeProfileRefusal("project_snapshot_refused")
    # Checked here because Hermes only logs a plugin that refuses its copy and carries on.
    try:
        with open(snapshot["path"], "rb") as stream:
            raw = stream.read(MAX_SNAPSHOT_BYTES + 1)
    except (OSError, ValueError):
        raise NativeProfileRefusal("project_snapshot_refused") from None
    if len(raw) > MAX_SNAPSHOT_BYTES or hashlib.sha256(raw).hexdigest() != snapshot["sha256"]:
        raise NativeProfileRefusal("project_snapshot_refused")
    return ["web", "mcp-vram", "hermes-realtime-project", *this_pc_toolset]


# Hermes can take a short reply for an unfinished one and tell the worker to go on. Web evidence
# has taken it for the answer by then and closed the job, so every later project call would fail.
_ONE_ANSWER = {"stall_guards": False, "intent_ack_continuation": False}


def memory_provider_inspection(config: dict[str, Any]) -> str:
    """Refuse an external memory provider; report the config-only result by category.

    At the pinned Hermes revision ``memory.provider`` alone selects the external
    provider, and its empty-string default means built-in only. This inspects the
    profile configuration; it is not a readback of a running gateway's memory state.
    """
    if "memory" not in config:
        return "absent"
    memory = config["memory"]
    if type(memory) is not dict:
        raise NativeProfileRefusal("memory_provider_refused")
    if "provider" not in memory:
        return "absent"
    provider = memory["provider"]
    if type(provider) is not str:
        raise NativeProfileRefusal("memory_provider_refused")
    if provider:
        raise NativeProfileRefusal("memory_provider_selected")
    return "builtin"


def _section(parent: dict[str, Any], name: str, category: str) -> dict[str, Any]:
    """One mapping of the config, empty if absent or, like a bare ``name:`` in YAML, null."""
    value = parent.get(name)
    if value is None:
        return {}
    if type(value) is not dict:
        raise NativeProfileRefusal(category)
    return value


def _server_config(server: StatusServer) -> dict[str, Any]:
    if (
        not server.command.is_absolute()
        or not server.command.is_file()
        or re.fullmatch(r"[0-9a-f]{64}", server.sha256) is None
        or hashlib.sha256(server.command.read_bytes()).hexdigest() != server.sha256
    ):
        raise ValueError("native status launcher identity refused")
    directories = [server.state_dir]
    if server.python_user_base is not None:
        directories.append(server.python_user_base)
    if any(not path.is_absolute() or not path.is_dir() for path in directories):
        raise ValueError("native status installation refused")
    env = {"VRAM_MCP_AUDIT": "0", "VRAM_MCP_STATE_DIR": str(server.state_dir)}
    if server.python_user_base is not None:
        env["PYTHONUSERBASE"] = str(server.python_user_base)
    return {
        "command": str(server.command),
        "args": [],
        "env": env,
        "trust": "full",
        "tools": {"include": ["vram_status"], "resources": False, "prompts": False},
    }


def _require_empty_working_folder(config: dict[str, Any]) -> None:
    """Hermes adds AGENTS.md and similar files from below this folder to its tool results.

    Without the setting it uses its home folder, and a relative name would mean whatever
    folder the gateway starts in, so only an absolute name of an empty folder will do.
    """
    name = _section(config, "terminal", "working_folder_refused").get("cwd")
    if type(name) is not str:
        raise NativeProfileRefusal("working_folder_refused")
    folder = Path(name)
    if not folder.is_absolute() or not folder.is_dir() or any(folder.iterdir()):
        raise NativeProfileRefusal("working_folder_refused")


# Hermes hands a whole turn to these programs, and they run their own tools: the plugin's
# block is never asked. The main model, named providers, fallbacks and helper models can each
# select one, by several keys, so no value anywhere in the config may contain one's name.
# That also finds aliases such as github-copilot-acp, without a list of them to go stale.
_UNGUARDED_RUNTIMES = ("codex_app_server", "copilot-acp", "acp://", "acp+tcp://")


def _names_an_unguarded_runtime(value: object) -> bool:
    if type(value) is dict:
        return any(_names_an_unguarded_runtime(item) for item in value.values())
    if type(value) is list:
        return any(_names_an_unguarded_runtime(item) for item in value)
    return type(value) is str and any(
        runtime in value.casefold() for runtime in _UNGUARDED_RUNTIMES)


def _operator_values(config: dict[str, Any]) -> dict[str, Any]:
    """The config without the paths staging adds or the project copy's, which have own checks.

    Also without the providers Hermes is told to hide: naming one there chooses nothing.
    """
    values = {name: value for name, value in config.items() if name != "mcp_servers"}
    for section, name in (("terminal", "cwd"), ("model_catalog", "excluded_providers"),
                          ("skills", "external_dirs")):
        if type(values.get(section)) is dict:
            values[section] = values[section] | {name: None}
    plugins, entries, entry, settings = _plugin_sections(config)
    entry = entry | {"settings": settings | {"project_snapshot": None}}
    values["plugins"] = plugins | {"entries": entries | {"hermes-realtime": entry}}
    return values


def _plugin_sections(config: dict[str, Any]) -> list[dict[str, Any]]:
    """``plugins``, its ``entries``, this plugin's entry there, and that entry's settings."""
    sections = [config]
    for name in ("plugins", "entries", "hermes-realtime", "settings"):
        sections.append(_section(sections[-1], name, "plugin_settings_refused"))
    return sections[1:]


def build_native_work_profile(
    base: dict[str, Any], server: StatusServer, working_folder: Path
) -> dict[str, Any]:
    """Copy trusted profile settings, replacing its explicit capability selection.

    Creates ``working_folder`` for this profile alone; its parent must already exist.
    """
    config = copy.deepcopy(base)
    config["mcp_servers"] = {"vram": _server_config(server)}
    *_, entry, settings = _plugin_sections(config)
    config.setdefault("platform_toolsets", {})["api_server"] = _background_toolsets(
        entry, settings)
    entry["settings"] = settings | {"background_capabilities": True, "read_only_tools": True}
    # Zero has Hermes run the tool guard's check on the calling thread. Under a time limit the
    # check has one slot for the whole gateway, and a job asking meanwhile is refused.
    config["plugins"] = {
        "enabled": ["hermes-realtime"], "entries": {"hermes-realtime": entry},
        "hook_callback_timeout": 0,
    }
    if "project_snapshot" in settings:
        config["agent"] = _section(
            config, "agent", "project_agent_settings_refused") | _ONE_ANSWER
    terminal = _section(config, "terminal", "working_folder_refused")
    working_folder.mkdir(exist_ok=True)
    config["terminal"] = terminal | {"cwd": str(working_folder)}
    validate_native_work_profile(config, server)
    return config


def validate_native_work_profile(config: dict[str, Any], server: StatusServer) -> dict[str, Any]:
    """Fail closed on capability drift; return only non-secret staging metadata."""
    if config.get("mcp_servers") != {"vram": _server_config(server)}:
        raise ValueError("native status capability refused")
    plugins, entries, entry, settings = _plugin_sections(config)
    toolsets = _background_toolsets(entry, settings)
    if config.get("platform_toolsets", {}).get("api_server") != toolsets:
        raise ValueError("native platform capability refused")
    approvals = config.get("approvals", {})
    if approvals.get("mode") != "manual" or approvals.get("unattended_mode") != "deny":
        raise ValueError("native approval policy refused")
    timeout = plugins.get("hook_callback_timeout")
    if (
        # Hermes copies this key into its environment, and then loads no plugin at all.
        any(str(name).upper() == "HERMES_SAFE_MODE" for name in config)
        # Any other key is refused: `disabled` alone would keep the plugin from loading.
        or set(plugins) != {"enabled", "entries", "hook_callback_timeout"}
        or type(timeout) is not int
        or timeout != 0
        or plugins["enabled"] != ["hermes-realtime"]
        or set(entries) != {"hermes-realtime"}
        or entry.get("allow_tool_override") is not False
        or settings.get("background_capabilities") is not True
        or settings.get("read_only_tools") is not True
    ):
        raise NativeProfileRefusal("plugin_settings_refused")
    if "project_snapshot" in settings:
        agent = _section(config, "agent", "project_agent_settings_refused")
        if any(agent.get(name) is not False for name in _ONE_ANSWER):
            raise NativeProfileRefusal("project_agent_settings_refused")
    _require_empty_working_folder(config)
    if _names_an_unguarded_runtime(_operator_values(config)):
        raise NativeProfileRefusal("model_runtime_refused")
    # With this on, viewing a skill runs the commands in it, and a review may write skills.
    skills = _section(config, "skills", "skill_commands_refused")
    if skills.get("inline_shell", False) is not False:
        raise NativeProfileRefusal("skill_commands_refused")
    web_evidence_selected(config)
    memory_provider_inspection(config)
    return {
        "version": 1,
        "mode": "native-work/v1",
        "lookup_policy": None,
        "toolsets": toolsets,
        "monitoring_tools": ["mcp__vram__vram_status"],
        "monitoring_scope": "gpu_and_ollama_residency",
        "launcher_sha256": server.sha256,
    }
