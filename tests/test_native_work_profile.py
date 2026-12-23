"""Native-work profile staging never selects capabilities from objective text."""

import copy
import hashlib

import pytest

from hermes_realtime.integration import project_reading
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
    config = build_native_work_profile(original, server)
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
    assert (
        config["plugins"]["entries"]["hermes-realtime"]["settings"]["background_capabilities"]
        is True
    )
    assert validate_native_work_profile(config, server)["lookup_policy"] is None


def test_existing_python_installation_binding_is_explicit_and_private(server, tmp_path):
    bound = StatusServer(server.command, server.sha256, server.state_dir, tmp_path)
    config = build_native_work_profile(base_config(), bound)
    assert config["mcp_servers"]["vram"]["env"] == {
        "VRAM_MCP_AUDIT": "0",
        "VRAM_MCP_STATE_DIR": str(server.state_dir),
        "PYTHONUSERBASE": str(tmp_path),
    }
    manifest = validate_native_work_profile(config, bound)
    assert str(tmp_path) not in repr(manifest)
    missing = StatusServer(server.command, server.sha256, server.state_dir, tmp_path / "missing")
    with pytest.raises(ValueError, match="installation refused"):
        build_native_work_profile(base_config(), missing)
    missing_state = StatusServer(server.command, server.sha256, tmp_path / "missing-state")
    with pytest.raises(ValueError, match="installation refused"):
        build_native_work_profile(base_config(), missing_state)


def test_lookup_plugin_is_removed_only_from_the_new_profile_copy(server):
    original = base_config()
    original["plugins"]["enabled"].append("ordinary-lookup-experimental")
    original["plugins"]["entries"]["ordinary-lookup-experimental"] = {"settings": {}}
    config = build_native_work_profile(original, server)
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
        build_native_work_profile(original, server)


def test_native_web_evidence_requires_a_reviewed_presentation_route(server):
    original = base_config()
    original["plugins"]["entries"]["hermes-realtime"]["settings"] = {"web_evidence": True}
    with pytest.raises(ValueError, match="evidence"):
        build_native_work_profile(original, server)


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
    config = build_native_work_profile(original, server)
    assert original == before
    staged = config["plugins"]["entries"]["hermes-realtime"]["settings"]
    assert staged == settings | {"background_capabilities": True}
    assert config["approvals"] == original["approvals"]
    assert config["platform_toolsets"]["api_server"] == ["web", "mcp-vram"]
    assert validate_native_work_profile(config, server)["lookup_policy"] is None


_SECRET = "synthetic-memory-secret-value"


@pytest.mark.parametrize("name", ["synthetic-provider", " "])
def test_profile_refuses_a_selected_external_memory_provider_by_category_only(server, name):
    original = base_config()
    original["memory"] = {
        "provider": name,
        "synthetic-provider": {"api_key": _SECRET, "base_url": "https://example.invalid/v1"},
    }
    with pytest.raises(ValueError) as refused:
        build_native_work_profile(original, server)
    assert refused.value.args == ("memory_provider_selected",)
    for private in (_SECRET, "example.invalid", "synthetic-provider"):
        assert private not in str(refused.value)

    config = build_native_work_profile(base_config(), server)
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
    config = build_native_work_profile(original, server)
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
        build_native_work_profile(original, server)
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
    config = build_native_work_profile(base_config(), server)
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
    }
    return config


def assert_project_snapshot_refused(config, server):
    # Preparation records the category only for this exact type (scripts/preview_cutover.py).
    with pytest.raises(ValueError) as refused:
        validate_native_work_profile(config, server)
    assert type(refused.value) is NativeProfileRefusal
    assert refused.value.args == ("project_snapshot_refused",)


def test_a_project_snapshot_setting_selects_the_only_additional_toolset_shape(server, tmp_path):
    original = project_config(tmp_path)
    before = copy.deepcopy(original)
    config = build_native_work_profile(original, server)
    assert original == before
    assert config["platform_toolsets"]["api_server"] == _PROJECT
    settings = config["plugins"]["entries"]["hermes-realtime"]["settings"]
    assert settings["project_snapshot"] == (
        before["plugins"]["entries"]["hermes-realtime"]["settings"]["project_snapshot"]
    )
    manifest = validate_native_work_profile(config, server)
    assert manifest["toolsets"] == _PROJECT
    assert str(tmp_path) not in repr(manifest)

    plain = build_native_work_profile(base_config(), server)
    assert validate_native_work_profile(plain, server)["toolsets"] == ["web", "mcp-vram"]


@pytest.mark.parametrize("toolsets", [
    ["web", "mcp-vram"], ["web", "hermes-realtime-project"], ["hermes-realtime-project"],
    ["mcp-vram", "web", "hermes-realtime-project"], ["web", "hermes-realtime-project", "mcp-vram"],
    [*_PROJECT, "terminal"], [*_PROJECT, "file"], [*_PROJECT, "hermes-realtime-project"],
    ["web", "mcp-vram", "Hermes-Realtime-Project"], tuple(_PROJECT), None,
])
def test_the_project_setting_requires_its_exact_toolset_shape(server, tmp_path, toolsets):
    config = build_native_work_profile(project_config(tmp_path), server)
    config["platform_toolsets"]["api_server"] = toolsets
    with pytest.raises(ValueError, match="native platform capability refused"):
        validate_native_work_profile(config, server)


def test_the_project_toolset_without_its_setting_is_refused(server):
    config = build_native_work_profile(base_config(), server)
    config["platform_toolsets"]["api_server"] = list(_PROJECT)
    with pytest.raises(ValueError, match="native platform capability refused"):
        validate_native_work_profile(config, server)


@pytest.mark.parametrize("change", [
    None, [], "copy.json", {}, {"path": "copy.json"}, {"path": None}, {"path": ""},
    {"sha256": "a" * 64}, {"sha256": "a" * 63}, {"sha256": None}, "upper sha256", "line sha256",
    {"extra": 1}, "missing path", "missing sha256",
])
def test_an_invalid_project_snapshot_setting_is_refused_by_category_only(server, tmp_path, change):
    config = build_native_work_profile(project_config(tmp_path), server)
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


@pytest.mark.parametrize("change", ["missing", "changed", "folder"])
def test_a_project_copy_that_is_missing_or_changed_is_refused(server, tmp_path, change):
    config = build_native_work_profile(project_config(tmp_path), server)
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
    config = build_native_work_profile(project_config(tmp_path), server)
    size = (tmp_path / "copy.json").stat().st_size
    monkeypatch.setattr(native_work_profile, "MAX_SNAPSHOT_BYTES", size)
    validate_native_work_profile(config, server)
    monkeypatch.setattr(native_work_profile, "MAX_SNAPSHOT_BYTES", size - 1)
    assert_project_snapshot_refused(config, server)


def test_the_legacy_plugin_settings_location_cannot_carry_a_project_snapshot(server, tmp_path):
    # Hermes reads ``config`` when ``settings`` lacks the key (hermes_cli/plugins.py:1518).
    config = build_native_work_profile(base_config(), server)
    settings = project_config(tmp_path)["plugins"]["entries"]["hermes-realtime"]["settings"]
    config["plugins"]["entries"]["hermes-realtime"]["config"] = settings
    assert_project_snapshot_refused(config, server)
