"""Native-work profile staging never selects capabilities from objective text."""

import copy
import hashlib
import json

import pytest

from hermes_realtime.integration import project_reading, this_pc_status
from hermes_realtime.integration.tool_catalog import THIS_PC_TOOL
from scripts import native_work_profile
from scripts.native_work_profile import (
    NativeProfileRefusal,
    StatusServer,
    build_native_work_profile,
    memory_provider_inspection,
    validate_native_work_profile,
)


@pytest.fixture
def server(tmp_path):
    command = tmp_path / "vram-mcp.exe"
    command.write_bytes(b"synthetic-reviewed-launcher")
    return StatusServer(command, hashlib.sha256(command.read_bytes()).hexdigest(), tmp_path)


def build(base, server):
    return build_native_work_profile(base, server, server.command.parent / "empty")


def base_config():
    return {
        "approvals": {"mode": "manual", "unattended_mode": "deny"},
        "platform_toolsets": {"api_server": ["web"]},
        "model": {"default": "synthetic-model"},
        "plugins": {
            "enabled": ["hermes-realtime"],
            "entries": {"hermes-realtime": {"allow_tool_override": False}},
        },
    }


def test_native_profile_enables_only_existing_status_and_preserves_approvals(server):
    original = base_config()
    before = copy.deepcopy(original)
    config = build(original, server)
    assert original == before
    assert config["approvals"] == original["approvals"]
    assert config["model"] == original["model"]
    assert config["platform_toolsets"]["api_server"] == ["web", "mcp-vram"]
    assert config["mcp_servers"] == {
        "vram": {
            "command": str(server.command),
            "args": [],
            "env": {"VRAM_MCP_AUDIT": "0", "VRAM_MCP_STATE_DIR": str(server.state_dir)},
            "trust": "full",
            "tools": {"include": ["vram_status"], "resources": False, "prompts": False},
        }
    }
    assert config["plugins"]["entries"]["hermes-realtime"]["settings"] == {
        "background_capabilities": True, "read_only_tools": True,
    }
    assert validate_native_work_profile(config, server)["lookup_policy"] is None


def test_existing_python_installation_binding_is_explicit_and_private(server, tmp_path):
    bound = StatusServer(server.command, server.sha256, server.state_dir, tmp_path)
    config = build(base_config(), bound)
    assert config["mcp_servers"]["vram"]["env"] == {
        "VRAM_MCP_AUDIT": "0",
        "VRAM_MCP_STATE_DIR": str(server.state_dir),
        "PYTHONUSERBASE": str(tmp_path),
    }
    manifest = validate_native_work_profile(config, bound)
    assert str(tmp_path) not in repr(manifest)
    missing = StatusServer(server.command, server.sha256, server.state_dir, tmp_path / "missing")
    with pytest.raises(ValueError, match="installation refused"):
        build(base_config(), missing)
    missing_state = StatusServer(server.command, server.sha256, tmp_path / "missing-state")
    with pytest.raises(ValueError, match="installation refused"):
        build(base_config(), missing_state)


def test_lookup_plugin_is_removed_only_from_the_new_profile_copy(server):
    original = base_config()
    original["plugins"]["enabled"].append("ordinary-lookup-experimental")
    original["plugins"]["entries"]["ordinary-lookup-experimental"] = {"settings": {}}
    config = build(original, server)
    assert "ordinary-lookup-experimental" in original["plugins"]["enabled"]
    assert config["plugins"]["enabled"] == ["hermes-realtime"]
    assert set(config["plugins"]["entries"]) == {"hermes-realtime"}


@pytest.mark.parametrize("selection", ["true", 1, {}, None])
def test_native_web_evidence_requires_an_explicit_boolean(server, selection):
    original = base_config()
    original["plugins"]["entries"]["hermes-realtime"]["settings"] = {
        "web_evidence": selection
    }
    with pytest.raises(ValueError, match="evidence"):
        build(original, server)


def test_native_web_evidence_requires_a_reviewed_presentation_route(server):
    original = base_config()
    original["plugins"]["entries"]["hermes-realtime"]["settings"] = {"web_evidence": True}
    with pytest.raises(ValueError, match="native_web_presentation_config"):
        build(original, server)


def test_explicit_web_presentation_preserves_native_capabilities(server, monkeypatch):
    import builtins

    original_import = builtins.__import__

    def no_runtime(name, *args, **kwargs):
        if name.startswith("hermes_realtime"):
            raise ImportError("staging must not import the ambient runtime")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_runtime)
    original = base_config()
    settings = {
        "web_evidence": True,
        "presentation": {
            "provider": "synthetic", "base_url": "https://example.invalid/v1",
            "model": "synthetic-model", "api_key_env": "SYNTHETIC_KEY",
        },
    }
    original["plugins"]["entries"]["hermes-realtime"]["settings"] = settings
    before = copy.deepcopy(original)
    config = build(original, server)
    assert original == before
    staged = config["plugins"]["entries"]["hermes-realtime"]["settings"]
    assert staged == settings | {"background_capabilities": True, "read_only_tools": True}
    assert config["approvals"] == original["approvals"]
    assert config["platform_toolsets"]["api_server"] == ["web", "mcp-vram"]
    assert validate_native_work_profile(config, server)["lookup_policy"] is None


@pytest.mark.parametrize("value", ["absent", False, None, 1, "true"])
def test_profile_without_the_read_only_tool_guard_is_refused(server, value):
    config = build(base_config(), server)
    settings = config["plugins"]["entries"]["hermes-realtime"]["settings"]
    if value == "absent":
        del settings["read_only_tools"]
    else:
        settings["read_only_tools"] = value
    with pytest.raises(ValueError, match="plugin_settings_refused"):
        validate_native_work_profile(config, server)


def test_staging_turns_the_read_only_tool_guard_on_whatever_the_source_says(server):
    original = base_config()
    original["plugins"]["entries"]["hermes-realtime"]["settings"] = {"read_only_tools": False}
    config = build(original, server)
    settings = config["plugins"]["entries"]["hermes-realtime"]["settings"]
    assert settings["read_only_tools"] is True


@pytest.mark.parametrize("value", ["absent", None, False, 0.0, "0", -1, 1, 30])
def test_profile_refuses_any_hook_timeout_but_zero(server, value):
    config = build(base_config(), server)
    if value == "absent":
        del config["plugins"]["hook_callback_timeout"]
    else:
        config["plugins"]["hook_callback_timeout"] = value
    with pytest.raises(ValueError, match="plugin_settings_refused"):
        validate_native_work_profile(config, server)


@pytest.mark.parametrize("extra", [
    {"disabled": ["hermes-realtime"]}, {"disabled": []}, {"synthetic": True},
])
def test_only_the_reviewed_plugin_settings_are_staged_or_accepted(server, extra):
    # Hermes loads no plugin it finds in `disabled`, whatever `enabled` says.
    original = base_config()
    original["plugins"] |= extra | {"hook_callback_timeout": 30}
    config = build(original, server)
    assert set(config["plugins"]) == {"enabled", "entries", "hook_callback_timeout"}
    assert config["plugins"]["hook_callback_timeout"] == 0
    config["plugins"] |= extra
    with pytest.raises(ValueError, match="plugin_settings_refused"):
        validate_native_work_profile(config, server)


@pytest.mark.parametrize("value", [True, "1", False, None])
@pytest.mark.parametrize("name", ["HERMES_SAFE_MODE", "hermes_safe_mode"])
def test_profile_refuses_the_key_that_starts_hermes_without_plugins(server, name, value):
    # The gateway copies top-level keys into its environment, where Windows ignores case.
    with pytest.raises(ValueError, match="plugin_settings_refused"):
        build(base_config() | {name: value}, server)
    config = build(base_config(), server) | {name: value}
    with pytest.raises(ValueError, match="plugin_settings_refused"):
        validate_native_work_profile(config, server)


def test_staging_points_the_working_folder_at_a_new_empty_one(server, tmp_path):
    original = base_config() | {"terminal": {"cwd": str(tmp_path), "timeout": 60}}
    config = build(original, server)
    folder = tmp_path / "empty"
    assert folder.is_dir() and not any(folder.iterdir())
    assert config["terminal"] == {"cwd": str(folder), "timeout": 60}
    assert original["terminal"]["cwd"] == str(tmp_path)


def test_staging_takes_a_section_named_without_a_value_as_an_empty_one(server, tmp_path):
    # In YAML a bare `terminal:` or `settings:` is null.
    original = base_config() | {"terminal": None}
    original["plugins"]["entries"]["hermes-realtime"]["settings"] = None
    config = build(original, server)
    assert config["terminal"] == {"cwd": str(tmp_path / "empty")}
    assert config["plugins"] == build(base_config(), server)["plugins"]


@pytest.mark.parametrize("value", [[], ["x"], "", "x", 0, 1, False, True])
@pytest.mark.parametrize(("path", "category"), [
    (("terminal",), "working_folder_refused"),
    (("plugins",), "plugin_settings_refused"),
    (("plugins", "entries"), "plugin_settings_refused"),
    (("plugins", "entries", "hermes-realtime"), "plugin_settings_refused"),
    (("plugins", "entries", "hermes-realtime", "settings"), "plugin_settings_refused"),
    (("plugins", "entries", "hermes-realtime", "config"), "plugin_settings_refused"),
], ids=lambda value: ".".join(value) if type(value) is tuple else "")
def test_staging_and_preflight_refuse_a_section_that_is_not_a_mapping(
    server, path, category, value
):
    staged = build(base_config(), server)
    for config, check in (
        (base_config(), build), (staged, validate_native_work_profile)
    ):
        parent = config
        for name in path[:-1]:
            parent = parent[name]
        parent[path[-1]] = value
        with pytest.raises(ValueError) as refused:
            check(config, server)
        assert refused.value.args == (category,)


def test_staging_refuses_a_working_folder_that_already_holds_something(server, tmp_path):
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "AGENTS.md").write_text("synthetic", encoding="utf-8")
    with pytest.raises(ValueError, match="working_folder_refused"):
        build(base_config(), server)


@pytest.mark.parametrize("terminal", [
    "absent", None, [], {}, {"cwd": None}, {"cwd": 1}, {"cwd": ["empty"]}, {"cwd": ""},
    {"cwd": "."}, {"cwd": "auto"}, {"cwd": "empty"}, {"cwd": "~"},
])
def test_profile_refuses_a_working_folder_it_does_not_name_exactly(
    server, tmp_path, monkeypatch, terminal
):
    # The relative names all exist and are empty from here, so only their form is wrong.
    config = build(base_config(), server)
    (tmp_path / "from" / "empty").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "from" / "empty" if terminal == {"cwd": "."}
                      else tmp_path / "from")
    if terminal == "absent":
        del config["terminal"]
    else:
        config["terminal"] = terminal
    with pytest.raises(ValueError, match="working_folder_refused"):
        validate_native_work_profile(config, server)


@pytest.mark.parametrize("change", ["removed", "file", "holds_file", "holds_folder"])
def test_profile_refuses_a_working_folder_that_is_not_an_empty_folder(server, tmp_path, change):
    config = build(base_config(), server)
    folder = tmp_path / "empty"
    if change == "holds_file":
        (folder / "AGENTS.md").write_text("synthetic", encoding="utf-8")
    elif change == "holds_folder":
        (folder / "project").mkdir()
    else:
        folder.rmdir()
        if change == "file":
            folder.write_text("synthetic", encoding="utf-8")
    with pytest.raises(ValueError, match="working_folder_refused"):
        validate_native_work_profile(config, server)


_ROUTE = {"base_url": "https://example.invalid/v1", "default_model": "synthetic-model"}


@pytest.mark.parametrize("change", [
    {"model": {"default": "m", "provider": "openai", "openai_runtime": "codex_app_server"}},
    {"model": {"default": "m", "provider": "openai", "openai_runtime": " Codex_App_Server "}},
    {"model": {"default": "m", "provider": "custom", "api_mode": "codex_app_server"}},
    {"providers": {"mine": _ROUTE | {"api_mode": "codex_app_server"}}},
    {"providers": {"mine": _ROUTE | {"transport": "codex_app_server"}}},
    {"custom_providers": [_ROUTE | {"name": "mine", "api_mode": "codex_app_server"}]},
    {"model": {"default": "m", "provider": "copilot-acp"}},
    {"model": {"default": "m", "provider": " Copilot-ACP "}},
    {"model": {"default": "m", "provider": "github-copilot-acp"}},
    {"model": {"default": "m", "provider": "copilot-acp-agent"}},
    # Hermes adds aliases over time, so a name inside a longer one counts, known or not.
    {"model": {"default": "m", "provider": "custom:copilot-acp"}},
    {"model": {"default": "m", "provider": "some-new-copilot-acp-alias"}},
    {"model": {"default": "m", "provider": "custom", "base_url": "acp://copilot"}},
    {"model": {"default": "m", "provider": "custom", "base_url": "ACP+TCP://127.0.0.1:1"}},
    {"fallback_providers": [{"provider": "custom"}, {"provider": "copilot-acp"}]},
    {"fallback_model": {"provider": "copilot-acp", "model": "m"}},
    {"auxiliary": {"web_extract": {"provider": "copilot-acp"}}},
    {"model_catalog": {"excluded_providers": [], "synthetic": "copilot-acp"}},
    {"providers": {"excluded_providers": {"base_url": "acp://copilot"}}},
    {"terminal": {"synthetic": "copilot-acp"}},
    {"HERMES_INFERENCE_PROVIDER": "copilot-acp"},
], ids=lambda change: json.dumps(change)[:60])
def test_profile_refuses_a_runtime_that_never_asks_the_tool_guard(server, change):
    with pytest.raises(ValueError, match="model_runtime_refused"):
        build(base_config() | change, server)
    staged = build(base_config(), server)
    config = staged | change | {"terminal": staged["terminal"] | change.get("terminal", {})}
    with pytest.raises(ValueError, match="model_runtime_refused"):
        validate_native_work_profile(config, server)


@pytest.mark.parametrize("change", [
    {"model": {"default": "m", "provider": "custom", "openai_runtime": "auto"}},
    {"model": {"default": "m", "provider": "custom:mine"},
     "providers": {"mine": _ROUTE | {"api_mode": "codex_responses"}}},
    {"model": {"default": "m", "provider": "copilot"}},
    # Hermes's own default setting: how it compacts such a session, not a choice of one.
    {"compression": {"codex_app_server_auto": "native"}},
    # Hermes hides these providers from its model list; that chooses none of them.
    {"model_catalog": {"excluded_providers": ["copilot-acp", "acp://copilot"]}},
    {"model_catalog": None},
])
def test_profile_keeps_every_other_model_route(server, change):
    config = build(base_config() | change, server)
    assert {key: config[key] for key in change} == change


def test_the_paths_staging_adds_may_be_named_like_a_runtime(tmp_path):
    root = tmp_path / "copilot-acp" / "codex_app_server"
    root.mkdir(parents=True)
    command = root / "vram-mcp.exe"
    command.write_bytes(b"synthetic-reviewed-launcher")
    digest = hashlib.sha256(command.read_bytes()).hexdigest()
    config = build(base_config(), StatusServer(command, digest, root, root))
    assert config["terminal"]["cwd"] == str(root / "empty")


@pytest.mark.parametrize("skills", [
    {"inline_shell": True}, {"inline_shell": "false"}, {"inline_shell": None},
    {"inline_shell": 0}, {"inline_shell": 1}, {"inline_shell": []}, [], "", "inline_shell",
])
def test_profile_refuses_skills_that_may_run_shell_commands(server, skills):
    # A review may save a skill and view it, and Hermes takes any truthy value as on.
    with pytest.raises(ValueError, match="skill_commands_refused"):
        build(base_config() | {"skills": skills}, server)
    config = build(base_config(), server) | {"skills": skills}
    with pytest.raises(ValueError, match="skill_commands_refused"):
        validate_native_work_profile(config, server)


@pytest.mark.parametrize("skills", [
    None, {}, {"inline_shell": False}, {"template_vars": True},
])
def test_profile_keeps_skills_that_run_nothing(server, skills):
    assert build(base_config() | {"skills": skills}, server)["skills"] == skills


_SECRET = "synthetic-memory-secret-value"


@pytest.mark.parametrize("name", ["synthetic-provider", " "])
def test_profile_refuses_a_selected_external_memory_provider_by_category_only(server, name):
    original = base_config()
    original["memory"] = {
        "provider": name,
        "synthetic-provider": {"api_key": _SECRET, "base_url": "https://example.invalid/v1"},
    }
    with pytest.raises(ValueError) as refused:
        build(original, server)
    assert refused.value.args == ("memory_provider_selected",)
    for private in (_SECRET, "example.invalid", "synthetic-provider"):
        assert private not in str(refused.value)

    config = build(base_config(), server)
    config["memory"] = {"provider": "synthetic-provider"}
    with pytest.raises(ValueError, match="memory_provider_selected"):
        validate_native_work_profile(config, server)


@pytest.mark.parametrize(
    ("memory", "expected"),
    [
        (None, "absent"),
        ({}, "absent"),
        ({"memory_enabled": True, "nudge_interval": 10}, "absent"),
        ({"provider": ""}, "builtin"),
    ],
    ids=["section_absent", "section_empty", "provider_absent", "builtin_only"],
)
def test_built_in_memory_passes_and_is_reported_as_config_inspection(server, memory, expected):
    original = base_config()
    if memory is not None:
        original["memory"] = memory
    config = build(original, server)
    assert config.get("memory") == memory
    assert memory_provider_inspection(config) == expected


@pytest.mark.parametrize(
    "memory",
    [[], "builtin", 0, {"provider": None}, {"provider": 1}, {"provider": ["x"]},
     {"provider": {}}, {"provider": False}],
)
def test_profile_refuses_a_memory_value_of_the_wrong_exact_type(server, memory):
    original = base_config()
    original["memory"] = memory
    with pytest.raises(ValueError) as refused:
        build(original, server)
    assert refused.value.args == ("memory_provider_refused",)


@pytest.mark.parametrize(
    "change",
    [
        "extra_server",
        "extra_tool",
        "resources",
        "prompts",
        "terminal",
        "approval",
        "source",
        "plugin",
        "override",
        "env",
        "state_dir",
    ],
)
def test_profile_refuses_capability_or_source_drift(server, change):
    config = build(base_config(), server)
    if change == "extra_server":
        config["mcp_servers"]["foreign"] = {}
    elif change == "extra_tool":
        config["mcp_servers"]["vram"]["tools"]["include"].append("warm")
    elif change in {"resources", "prompts"}:
        config["mcp_servers"]["vram"]["tools"][change] = True
    elif change == "terminal":
        config["platform_toolsets"]["api_server"].append("terminal")
    elif change == "approval":
        config["approvals"]["unattended_mode"] = "allow"
    elif change == "plugin":
        config["plugins"]["enabled"].append("ordinary-lookup-experimental")
    elif change == "override":
        config["plugins"]["entries"]["hermes-realtime"]["allow_tool_override"] = True
    elif change == "env":
        config["mcp_servers"]["vram"]["env"]["VRAM_MCP_AUDIT"] = "1"
    elif change == "state_dir":
        config["mcp_servers"]["vram"]["env"]["VRAM_MCP_STATE_DIR"] = "foreign-domain"
    else:
        server.command.write_bytes(b"changed")
    with pytest.raises(ValueError):
        validate_native_work_profile(config, server)


_PROJECT = ["web", "mcp-vram", "hermes-realtime-project"]


def project_config(tmp_path):
    snapshot = tmp_path / "copy.json"
    snapshot.write_bytes(b"synthetic project copy")
    config = base_config()
    config["plugins"]["entries"]["hermes-realtime"]["settings"] = {
        "project_snapshot": {
            "path": str(snapshot), "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        },
        "web_evidence": True,
        "presentation": {},
    }
    return config


def assert_project_snapshot_refused(config, server, label="project_snapshot_refused"):
    # Preparation records the category only for this exact type (scripts/preview_cutover.py).
    with pytest.raises(ValueError) as refused:
        validate_native_work_profile(config, server)
    assert type(refused.value) is NativeProfileRefusal
    assert refused.value.args == (label,)


def test_a_project_snapshot_setting_selects_the_only_additional_toolset_shape(server, tmp_path):
    original = project_config(tmp_path)
    before = copy.deepcopy(original)
    config = build(original, server)
    assert original == before
    assert config["platform_toolsets"]["api_server"] == _PROJECT
    assert set(config["plugins"]) == {"enabled", "entries", "hook_callback_timeout"}
    assert config["plugins"]["hook_callback_timeout"] == 0
    settings = config["plugins"]["entries"]["hermes-realtime"]["settings"]
    assert settings["project_snapshot"] == (
        before["plugins"]["entries"]["hermes-realtime"]["settings"]["project_snapshot"]
    )
    manifest = validate_native_work_profile(config, server)
    assert manifest["toolsets"] == _PROJECT
    assert str(tmp_path) not in repr(manifest)

    plain = build(base_config(), server)
    assert validate_native_work_profile(plain, server)["toolsets"] == ["web", "mcp-vram"]


_THIS_PC = ["web", "mcp-vram", "hermes-realtime-this-pc"]


def this_pc_config(value=True):
    config = base_config()
    config["plugins"]["entries"]["hermes-realtime"]["settings"] = {"this_pc_status": value}
    return config


def test_switching_this_pc_status_on_adds_only_its_toolset_and_setting(server, tmp_path):
    original = this_pc_config()
    before = copy.deepcopy(original)
    config = build(original, server)
    assert original == before
    plain = build(base_config(), server)
    assert validate_native_work_profile(plain, server) | {"toolsets": _THIS_PC} == (
        validate_native_work_profile(config, server))
    plain["platform_toolsets"]["api_server"] = _THIS_PC
    plain["plugins"]["entries"]["hermes-realtime"]["settings"]["this_pc_status"] = True
    assert config == plain

    both = project_config(tmp_path)
    both["plugins"]["entries"]["hermes-realtime"]["settings"]["this_pc_status"] = True
    staged = build(both, server)
    assert staged["platform_toolsets"]["api_server"] == [*_PROJECT, "hermes-realtime-this-pc"]
    assert validate_native_work_profile(staged, server)["toolsets"] == [
        *_PROJECT, "hermes-realtime-this-pc"]


@pytest.mark.parametrize(("original", "toolsets"), [
    (this_pc_config(), ["web", "mcp-vram"]), (this_pc_config(), [*_THIS_PC, "terminal"]),
    (this_pc_config(), ["mcp-vram", "web", "hermes-realtime-this-pc"]),
    (this_pc_config(), [*_THIS_PC, "hermes-realtime-project"]),
    (this_pc_config(False), _THIS_PC), (base_config(), _THIS_PC),
])
def test_the_setting_and_the_toolset_of_this_pc_status_go_together(server, original, toolsets):
    config = build(original, server)
    config["platform_toolsets"]["api_server"] = toolsets
    with pytest.raises(ValueError, match="native platform capability refused"):
        validate_native_work_profile(config, server)


@pytest.mark.parametrize("value", [None, 1, 0, "true", {}, []])
def test_a_this_pc_status_setting_that_is_not_a_boolean_is_refused(server, value):
    config = build(base_config(), server)
    config["plugins"]["entries"]["hermes-realtime"]["settings"]["this_pc_status"] = value
    assert_project_snapshot_refused(config, server, "this_pc_status_refused")


@pytest.mark.parametrize("value", [True, False])
def test_the_legacy_plugin_settings_location_cannot_carry_this_pc_status(server, value):
    config = build(base_config(), server)
    config["plugins"]["entries"]["hermes-realtime"]["config"] = {"this_pc_status": value}
    assert_project_snapshot_refused(config, server, "this_pc_status_refused")


def test_staging_spells_this_pc_status_as_the_plugin_does():
    assert THIS_PC_TOOL == "this_pc_status"
    assert ["web", "mcp-vram", this_pc_status.TOOLSET] == _THIS_PC


@pytest.mark.parametrize("toolsets", [
    ["web", "mcp-vram"], ["web", "hermes-realtime-project"], ["hermes-realtime-project"],
    ["mcp-vram", "web", "hermes-realtime-project"], ["web", "hermes-realtime-project", "mcp-vram"],
    [*_PROJECT, "terminal"], [*_PROJECT, "file"], [*_PROJECT, "hermes-realtime-project"],
    ["web", "mcp-vram", "Hermes-Realtime-Project"], tuple(_PROJECT), None,
])
def test_the_project_setting_requires_its_exact_toolset_shape(server, tmp_path, toolsets):
    config = build(project_config(tmp_path), server)
    config["platform_toolsets"]["api_server"] = toolsets
    with pytest.raises(ValueError, match="native platform capability refused"):
        validate_native_work_profile(config, server)


def test_the_project_toolset_without_its_setting_is_refused(server):
    config = build(base_config(), server)
    config["platform_toolsets"]["api_server"] = list(_PROJECT)
    with pytest.raises(ValueError, match="native platform capability refused"):
        validate_native_work_profile(config, server)


@pytest.mark.parametrize("change", [
    None, [], "copy.json", {}, {"path": "copy.json"}, {"path": None}, {"path": ""},
    {"sha256": "a" * 64}, {"sha256": "a" * 63}, {"sha256": None}, "upper sha256", "line sha256",
    {"extra": 1}, "missing path", "missing sha256",
])
def test_an_invalid_project_snapshot_setting_is_refused_by_category_only(server, tmp_path, change):
    config = build(project_config(tmp_path), server)
    settings = config["plugins"]["entries"]["hermes-realtime"]["settings"]
    valid = settings["project_snapshot"]
    if type(change) is dict and change:
        settings["project_snapshot"] = valid | change
    elif change == "upper sha256":
        valid["sha256"] = valid["sha256"].upper()
    elif change == "line sha256":
        valid["sha256"] += "\n"
    elif type(change) is str and change.startswith("missing "):
        del valid[change.split()[1]]
    else:
        settings["project_snapshot"] = change
    assert_project_snapshot_refused(config, server)


@pytest.mark.parametrize("selected", [False, None, 1, "true", "missing"])
def test_a_project_copy_is_refused_without_the_web_evidence_that_separates_jobs(
    server, tmp_path, selected,
):
    config = build(project_config(tmp_path), server)
    settings = config["plugins"]["entries"]["hermes-realtime"]["settings"]
    settings["web_evidence"] = selected
    if selected == "missing":
        del settings["web_evidence"]
    assert_project_snapshot_refused(config, server, "project_web_evidence_refused")


@pytest.mark.parametrize("value", ["missing", None, [], "custom", True])
def test_a_project_copy_without_a_presentation_is_refused_by_name(server, tmp_path, value):
    # The preview gives a presentation it cannot use the same category (preview_cutover.py).
    config = build(project_config(tmp_path), server)
    settings = config["plugins"]["entries"]["hermes-realtime"]["settings"]
    settings["presentation"] = value
    if value == "missing":
        del settings["presentation"]
    assert_project_snapshot_refused(config, server, "native_web_presentation_config")


def test_only_a_project_copy_stops_hermes_from_prolonging_a_finished_answer(server, tmp_path):
    original = project_config(tmp_path) | {"agent": {"max_turns": 9, "stall_guards": True}}
    config = build(original, server)
    assert config["agent"] == {
        "max_turns": 9, "stall_guards": False, "intent_ack_continuation": False,
    }
    assert original["agent"]["stall_guards"] is True
    assert "agent" not in build(base_config(), server)
    # In YAML a bare `agent:` is null.
    config = build(project_config(tmp_path) | {"agent": None}, server)
    assert config["agent"] == {"stall_guards": False, "intent_ack_continuation": False}


@pytest.mark.parametrize("value", [[], ["x"], "", "x", 0, 1, False, True])
def test_a_project_copy_is_refused_when_the_agent_section_is_not_a_mapping(
    server, tmp_path, value
):
    staged = build(project_config(tmp_path), server) | {"agent": value}
    assert_project_snapshot_refused(staged, server, "project_agent_settings_refused")
    with pytest.raises(NativeProfileRefusal) as refused:
        build(project_config(tmp_path) | {"agent": value}, server)
    assert refused.value.args == ("project_agent_settings_refused",)


def test_the_project_copy_may_be_in_a_folder_named_like_a_runtime(server, tmp_path):
    folder = tmp_path / "copilot-acp" / "codex_app_server"
    folder.mkdir(parents=True)
    config = build(project_config(folder), server)
    settings = config["plugins"]["entries"]["hermes-realtime"]["settings"]
    assert settings["project_snapshot"]["path"].startswith(str(folder))
    # Only that path is left out of the search, not what stands beside it.
    settings["presentation"] = {"synthetic": "copilot-acp"}
    assert_project_snapshot_refused(config, server, "model_runtime_refused")
    settings["presentation"] = {}
    config["plugins"]["entries"]["hermes-realtime"]["synthetic"] = "acp://copilot"
    assert_project_snapshot_refused(config, server, "model_runtime_refused")


@pytest.mark.parametrize("value", [True, "auto", "off", None, 0, "missing"])
@pytest.mark.parametrize("name", ["stall_guards", "intent_ack_continuation"])
def test_a_project_copy_requires_hermes_to_end_a_job_at_its_answer(server, tmp_path, name, value):
    config = build(project_config(tmp_path), server)
    config["agent"][name] = value
    if value == "missing":
        del config["agent"][name]
    assert_project_snapshot_refused(config, server, "project_agent_settings_refused")
    config["agent"] = None
    assert_project_snapshot_refused(config, server, "project_agent_settings_refused")


@pytest.mark.parametrize("change", ["missing", "changed", "folder"])
def test_a_project_copy_that_is_missing_or_changed_is_refused(server, tmp_path, change):
    config = build(project_config(tmp_path), server)
    snapshot = tmp_path / "copy.json"
    if change == "changed":
        snapshot.write_bytes(b"synthetic project copy, rebuilt")
    else:
        snapshot.unlink()
    if change == "folder":
        snapshot.mkdir()
    assert_project_snapshot_refused(config, server)


def test_a_project_copy_is_read_only_up_to_the_size_the_plugin_loads(
    server, tmp_path, monkeypatch,
):
    assert native_work_profile.MAX_SNAPSHOT_BYTES == project_reading.MAX_SNAPSHOT_BYTES
    config = build(project_config(tmp_path), server)
    size = (tmp_path / "copy.json").stat().st_size
    monkeypatch.setattr(native_work_profile, "MAX_SNAPSHOT_BYTES", size)
    validate_native_work_profile(config, server)
    monkeypatch.setattr(native_work_profile, "MAX_SNAPSHOT_BYTES", size - 1)
    assert_project_snapshot_refused(config, server)


def test_the_legacy_plugin_settings_location_cannot_carry_a_project_snapshot(server, tmp_path):
    # Hermes reads ``config`` when ``settings`` lacks the key (hermes_cli/plugins.py:1518).
    config = build(base_config(), server)
    settings = project_config(tmp_path)["plugins"]["entries"]["hermes-realtime"]["settings"]
    config["plugins"]["entries"]["hermes-realtime"]["config"] = settings
    assert_project_snapshot_refused(config, server)
