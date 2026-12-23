"""Prepare and own one parameterized native voice-preview cutover."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from scripts.native_work_profile import StatusServer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
_PREFIX = "[voice-preview] "
_STATUS_LIMIT = 8192
_JSON_LIMIT = 65536
_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_PLUGIN = "ordinary-lookup-experimental"
_POLICY = "ordinary-lookup/v1"
_STOP_POLL_SECONDS = 0.5
_MAX_PROFILE_FILES = 4096
_MAX_PROFILE_BYTES = 64 * 1024**2
_MAX_SPEECH_RECEIPT_BYTES = 1024**2
_MAX_SPEECH_FILES = 128
_MAX_SPEECH_FILE_BYTES = 512 * 1024**2
_MAX_SPEECH_TOTAL_BYTES = 1024**3


class PreviewRefusal(ValueError):
    """A fixed operator category, distinct from arbitrary dependency exceptions."""


def require(condition: bool, category: str) -> None:
    if not condition:
        raise PreviewRefusal(category)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path: Path, limit: int = _JSON_LIMIT) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit, "input_bound")
    return raw


def _json(raw: bytes) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            require(key not in result, "json_duplicate_field")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=pairs)


def _profile_config(raw: bytes) -> dict[str, Any]:
    """Parse the bounded Hermes profile config without weakening JSON checks."""
    try:
        value = _json(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        try:
            import yaml

            value = yaml.safe_load(raw.decode("utf-8"))
        except Exception:
            raise PreviewRefusal("profile_config_parse") from None
    require(type(value) is dict, "profile_config_parse")
    return value


def _validate_native_model_binding(config: dict[str, Any], plan: PreviewPlanV1) -> None:
    """Match the plan's native defaults; this plan forbids model-specific overrides.

    Hermes accepts provider-prefixed model aliases when resolving per-model
    reasoning overrides. To avoid duplicating that resolver here, native plans
    require an empty ``agent.reasoning_overrides`` map.
    """
    model_section = config.get("model")
    if type(model_section) is dict:
        model = model_section.get("default") or model_section.get("model")
    else:
        model = model_section
    agent = config.get("agent")
    require(type(model) is str and model == plan.models["background"], "native_model_binding")
    require(type(agent) is dict, "native_model_binding")
    effort = agent.get("reasoning_effort")
    overrides = agent.get("reasoning_overrides", {})
    require(type(overrides) is dict and not overrides, "native_model_binding")
    require(effort == plan.models["background_effort"], "native_model_binding")


@dataclass(frozen=True)
class PreviewPlanV1:
    output: Path
    state_root: Path
    realtime_source: Path
    realtime_revision: str
    realtime_tree: str
    wheel: Path
    wheel_sha256: str
    runtime_target: Path
    runtime_record_sha256: str
    git_executable: Path
    hermes_source: Path
    hermes_revision: str
    hermes_tree: str
    hermes_python: Path
    profile_source: Path
    native_status: StatusServer | None
    speech_assets: dict[str, Path]
    policy_mode: str
    ports: dict[str, Any]
    models: dict[str, str]
    speech: dict[str, Any]
    executables: dict[str, Path]
    host_options: dict[str, Any]
    readiness_policy: str = "kernel_listeners"


_OWNED_PORT_KEYS = ("api", "companion", "livekit", "host")
_MEDIA_PORT_KEYS = ("livekit_rtc_tcp", "livekit_rtc_udp")


def _owned_ports(plan: PreviewPlanV1) -> list[int]:
    return [plan.ports[name] for name in _OWNED_PORT_KEYS]


def _livekit_media_ports(plan: PreviewPlanV1) -> tuple[int, int] | None:
    if _MEDIA_PORT_KEYS[0] not in plan.ports:
        return None
    return (plan.ports[_MEDIA_PORT_KEYS[0]], plan.ports[_MEDIA_PORT_KEYS[1]])


def _planned_livekit_command(plan: PreviewPlanV1, executable: Path) -> list[str]:
    media = _livekit_media_ports(plan)
    if media is None:
        # A plan without media ports spawns exactly as it did before they existed.
        return _livekit_command(executable, plan.ports["livekit"])
    return _livekit_command(executable, plan.ports["livekit"], rtc_ports=media)


def _checked_ports(plan: PreviewPlanV1) -> list[int]:
    """Owned TCP listeners verified free before spawn and counted after stop.

    The UDP media port has no listener row to observe, so only RTC TCP joins the check.
    """

    ports = _owned_ports(plan)
    media = _livekit_media_ports(plan)
    return ports if media is None else ports + [media[0]]


def _udp_rows(port: int) -> list[tuple[str, int]]:
    from scripts.lookup_backend_task import udp_rows

    rows: list[tuple[str, int]] = udp_rows(port)
    return rows


def _bound_udp_count(ports: Any) -> int:
    """Kernel-bound UDP endpoints (any local address) on the given ports."""
    return sum(len(_udp_rows(port)) for port in sorted(set(ports)))


def _checked_udp_ports(plan: PreviewPlanV1) -> list[int]:
    media = _livekit_media_ports(plan)
    return [] if media is None else [media[1]]


def _previous_media_ports(value: Any) -> list[int]:
    """The previous run's optional [rtc_tcp, rtc_udp] pair; absent means a four-port run."""
    if value is None:
        return []
    require(
        type(value) is list
        and len(value) == 2
        and all(type(port) is int and 1024 <= port <= 65535 for port in value)
        and value[0] != value[1],
        "previous_media_ports_shape",
    )
    return list(value)


def load_plan(path: Path) -> PreviewPlanV1:
    value = _json(_read(path))
    require(
        type(value) is dict
        and set(value) - {"readiness_policy"}
        == {
            "version",
            "output",
            "state_root",
            "realtime",
            "hermes",
            "profile_mode",
            "native_status",
            "speech_assets",
            "ports",
            "models",
            "speech",
            "executables",
            "host_options",
        },
        "plan_fields",
    )
    require(type(value["version"]) is int and value["version"] == 1, "plan_version")
    readiness_policy = value.get("readiness_policy", "kernel_listeners")
    require(type(readiness_policy) is str
            and readiness_policy in {"kernel_listeners", "dev_owned_services"},
            "readiness_policy")
    require(
        type(value["profile_mode"]) is str and value["profile_mode"] in {"lookup", "native"},
        "profile_mode",
    )

    def abs_path(raw: Any, label: str) -> Path:
        require(type(raw) is str and 0 < len(raw) <= 2048, label + "_path")
        path_value = Path(raw)
        require(path_value.is_absolute() and ".." not in path_value.parts, label + "_path")
        return path_value

    realtime = value["realtime"]
    hermes = value["hermes"]
    require(
        type(realtime) is dict
        and set(realtime)
        == {
            "source",
            "revision",
            "tree",
            "wheel",
            "wheel_sha256",
            "runtime_target",
            "record_sha256",
            "git_executable",
        },
        "realtime_fields",
    )
    require(
        type(hermes) is dict
        and set(hermes)
        == {
            "source",
            "revision",
            "tree",
            "python",
            "profile_source",
        },
        "hermes_fields",
    )
    native_status = value["native_status"]
    if value["profile_mode"] == "native":
        from scripts.native_work_profile import StatusServer

        require(
            type(native_status) is dict
            and set(native_status) == {"command", "sha256", "state_dir", "python_user_base"},
            "native_status_fields",
        )
        require(
            type(native_status["sha256"]) is str and _HEX64.fullmatch(native_status["sha256"]),
            "native_status_digest",
        )
        require(
            native_status["python_user_base"] is None
            or type(native_status["python_user_base"]) is str,
            "native_status_python_base",
        )
        native_status_value = StatusServer(
            command=abs_path(native_status["command"], "native_status_command"),
            sha256=native_status["sha256"],
            state_dir=abs_path(native_status["state_dir"], "native_status_state_dir"),
            python_user_base=(
                abs_path(native_status["python_user_base"], "native_status_python_base")
                if native_status["python_user_base"] is not None
                else None
            ),
        )
    else:
        require(native_status is None, "lookup_native_status_unexpected")
        native_status_value = None
    speech_assets = value["speech_assets"]
    require(
        type(speech_assets) is dict
        and set(speech_assets) == {"receipt", "moonshine_cache", "kokoro_cache"},
        "speech_assets_fields",
    )
    speech_assets_value = {
        key: abs_path(raw, "speech_asset_" + key) for key, raw in speech_assets.items()
    }
    for obj, fields in ((realtime, ("revision", "tree")), (hermes, ("revision", "tree"))):
        require(
            all(type(obj[name]) is str and _HEX40.fullmatch(obj[name]) for name in fields),
            "source_oid",
        )
    require(
        type(realtime["wheel_sha256"]) is str
        and _HEX64.fullmatch(realtime["wheel_sha256"])
        and type(realtime["record_sha256"]) is str
        and _HEX64.fullmatch(realtime["record_sha256"]),
        "wheel_digest",
    )
    ports = value["ports"]
    # LiveKit's RTC media ports are optional, both or neither: a plan without them keeps
    # the defaults, so it can never run beside another local LiveKit server.
    require(
        type(ports) is dict
        and set(ports) - set(_MEDIA_PORT_KEYS) == {*_OWNED_PORT_KEYS, "protected"}
        and len(set(ports).intersection(_MEDIA_PORT_KEYS)) in {0, 2},
        "ports_fields",
    )
    owned = [ports[name] for name in _OWNED_PORT_KEYS]
    if _MEDIA_PORT_KEYS[0] in ports:
        from scripts import local_livekit

        media = (ports[_MEDIA_PORT_KEYS[0]], ports[_MEDIA_PORT_KEYS[1]])
        try:
            local_livekit._validate_ports(ports["livekit"], media)
        except (TypeError, ValueError):
            require(False, "livekit_media_ports")
        owned += list(media)
    protected = ports["protected"]
    require(
        all(type(port) is int and 1024 <= port <= 65535 for port in owned)
        and len(set(owned)) == len(owned)
        and type(protected) is list
        and len(protected) <= 8
        and all(type(port) is int and 1024 <= port <= 65535 for port in protected)
        and len(set(protected)) == len(protected)
        and not set(owned).intersection(protected),
        "ports_values",
    )
    models = value["models"]
    require(
        type(models) is dict
        and set(models)
        == {
            "foreground",
            "foreground_effort",
            "background",
            "background_effort",
        }
        and all(type(item) is str and _LABEL.fullmatch(item) for item in models.values()),
        "models_values",
    )
    speech = value["speech"]
    require(
        type(speech) is dict
        and set(speech) - {"pronunciations"}
        == {
            "stt_provider",
            "stt_tier",
            "tts_provider",
            "tts_voice",
            "tts_threads",
            "tts_chunk_chars",
            "moonshine_version",
            "kokoro_version",
            "onnxruntime_version",
        },
        "speech_fields",
    )
    require(
        speech["stt_provider"] == "moonshine"
        and type(speech["stt_tier"]) is str
        and speech["stt_tier"] in {"tiny", "base", "small", "medium"}
        and speech["tts_provider"] == "kokoro"
        and type(speech["tts_voice"]) is str
        and _LABEL.fullmatch(speech["tts_voice"])
        and type(speech["tts_threads"]) is int
        and 1 <= speech["tts_threads"] <= 32
        and type(speech["tts_chunk_chars"]) is int
        and 32 <= speech["tts_chunk_chars"] <= 4096
        and all(
            type(speech[name]) is str and _LABEL.fullmatch(speech[name])
            for name in ("moonshine_version", "kokoro_version", "onnxruntime_version")
        ),
        "speech_values",
    )
    if "pronunciations" in speech:
        _validate_pronunciations(speech["pronunciations"])
    executables = value["executables"]
    require(
        type(executables) is dict
        and set(executables)
        == {
            "codex",
            "livekit",
            "host_python",
        },
        "executable_fields",
    )
    require(all(type(raw) is str for raw in executables.values()), "executable_path")
    host_options = value["host_options"]
    mcp_fields = {"kokoro_mcp_config", "kokoro_mcp_config_sha256"}
    require(
        type(host_options) is dict
        and set(host_options) - mcp_fields == {
            "allow_unsandboxed_tasks",
            "natural_work_tools",
            "task_start_policy",
            "conversation_profile",
        },
        "host_options_fields",
    )
    require(
        type(host_options["allow_unsandboxed_tasks"]) is bool
        and type(host_options["natural_work_tools"]) is bool
        and type(host_options["task_start_policy"]) is str
        and host_options["task_start_policy"] in {"confirm", "automatic"}
        and type(host_options["conversation_profile"]) is str
        and _LABEL.fullmatch(host_options["conversation_profile"]),
        "host_options_values",
    )
    _kokoro_mcp_config(host_options)
    output = abs_path(value["output"], "output")
    state_root = abs_path(value["state_root"], "state_root")
    # One conversation store outlives every run, so it is neither a run directory nor
    # inside one, and no run directory is inside it. A UNC or device path is refused here;
    # the volume itself is checked where the store is used.
    require(
        not value["state_root"].startswith(("\\\\", "//"))
        and not state_root.is_relative_to(output)
        and not output.is_relative_to(state_root),
        "state_root_path",
    )
    return PreviewPlanV1(
        output=output,
        state_root=state_root,
        realtime_source=abs_path(realtime["source"], "realtime_source"),
        realtime_revision=realtime["revision"],
        realtime_tree=realtime["tree"],
        wheel=abs_path(realtime["wheel"], "wheel"),
        wheel_sha256=realtime["wheel_sha256"],
        runtime_target=abs_path(realtime["runtime_target"], "runtime_target"),
        runtime_record_sha256=realtime["record_sha256"],
        git_executable=abs_path(realtime["git_executable"], "git_executable"),
        hermes_source=abs_path(hermes["source"], "hermes_source"),
        hermes_revision=hermes["revision"],
        hermes_tree=hermes["tree"],
        hermes_python=abs_path(hermes["python"], "hermes_python"),
        profile_source=abs_path(hermes["profile_source"], "profile_source"),
        native_status=native_status_value,
        speech_assets=speech_assets_value,
        policy_mode=value["profile_mode"],
        ports=dict(ports),
        models=dict(models),
        speech=dict(speech),
        executables={key: abs_path(raw, key) for key, raw in executables.items()},
        host_options=dict(host_options),
        readiness_policy=readiness_policy,
    )


def _validate_pronunciations(value: Any) -> None:
    require(type(value) is dict and len(value) <= 64, "speech_pronunciations")
    require(
        all(
            type(term) is str and type(spoken) is str
            and 0 < len(term) <= 64 and term == term.strip()
            and 0 < len(spoken) <= 128 and spoken == spoken.strip()
            and not any(unicodedata.category(char).startswith("C") for char in term + spoken)
            for term, spoken in value.items()
        ),
        "speech_pronunciations",
    )
    require(len({term.casefold() for term in value}) == len(value), "speech_pronunciations")


def _verify_host_pronunciations(plan: PreviewPlanV1, host: Any) -> None:
    if not plan.speech.get("pronunciations"):
        return
    require(
        "kokoro_pronunciations" in inspect.signature(host.build_local_host_launcher).parameters,
        "kokoro_pronunciations_host_unavailable",
    )


def verify_realtime_runtime(plan: PreviewPlanV1) -> dict[str, Any]:
    """Bind current source, wheel and installed payload through existing verifiers."""
    require(
        plan.realtime_source.resolve(strict=True) == ROOT.resolve(strict=True),
        "realtime_source_root",
    )
    from scripts import setup_lookup_backend as setup
    from scripts.real_gate_support import installed_hermes_identity
    from scripts.task13_artifact_orchestrator import verify_clean_tracked_candidate

    identity = verify_clean_tracked_candidate(plan.realtime_source)
    require(
        identity.candidate_head_oid == plan.realtime_revision
        and identity.candidate_tree_oid == plan.realtime_tree,
        "realtime_source_binding",
    )
    # DEV preview needs exact source/wheel/installed bytes, not the release
    # archive oracle's per-object Windows child traversal. CI owns that gate.
    measured = setup.verify_runtime(
        {
            "candidate": plan.realtime_revision,
            "tree": plan.realtime_tree,
            "hermes_source": plan.hermes_source,
            "wheel": plan.wheel,
            "wheel_sha256": plan.wheel_sha256,
            "runtime_target": plan.runtime_target,
        },
        source_root=plan.realtime_source,
        hermes_revision=plan.hermes_revision,
    )
    require(measured["recordSha256"] == plan.runtime_record_sha256, "runtime_record_binding")
    after = verify_clean_tracked_candidate(plan.realtime_source)
    require(
        after.candidate_head_oid == identity.candidate_head_oid
        and after.candidate_tree_oid == identity.candidate_tree_oid,
        "realtime_source_changed",
    )
    # The plan carries no upstream version; only the verified commit is used.
    # Reuse the all-tracked verifier's exact blob proof for Windows case aliases.
    hermes_identity = installed_hermes_identity("", plan.hermes_source)
    require(
        hermes_identity["commit"] == plan.hermes_revision
        and setup.git(plan.hermes_source, "rev-parse", "HEAD^{tree}") == plan.hermes_tree,
        "hermes_source_binding",
    )
    require(
        plan.hermes_python.is_file()
        and not plan.hermes_python.is_symlink()
        and plan.executables["host_python"].is_file()
        and plan.executables["codex"].is_file()
        and plan.executables["livekit"].is_file(),
        "preview_executable_missing",
    )
    return {
        "candidate": identity.candidate_head_oid,
        "tree": identity.candidate_tree_oid,
        "wheel_sha256": plan.wheel_sha256,
        "record_sha256": plan.runtime_record_sha256,
        "package_files": measured["packageFiles"],
    }


def _safe_profile_inventory(
    root: Path,
    *,
    max_files: int = _MAX_PROFILE_FILES,
    max_bytes: int = _MAX_PROFILE_BYTES,
) -> list[Path]:
    require(root.is_dir() and not root.is_symlink(), "profile_directory")
    entries = [root, *root.rglob("*")]
    require(
        not any(
            entry.is_symlink() or getattr(entry.lstat(), "st_file_attributes", 0) & 0x400
            for entry in entries
        ),
        "profile_link",
    )
    require(all(entry.is_file() or entry.is_dir() for entry in entries[1:]), "profile_entry_type")
    files = [entry for entry in entries if entry.is_file()]
    require(
        len(files) <= max_files and sum(entry.stat().st_size for entry in files) <= max_bytes,
        "profile_bound",
    )
    return files


def verify_profile(plan: PreviewPlanV1, home: Path) -> dict[str, Any]:
    files = _safe_profile_inventory(
        home,
        max_files=_MAX_PROFILE_FILES + _MAX_SPEECH_FILES,
        max_bytes=_MAX_PROFILE_BYTES + _MAX_SPEECH_TOTAL_BYTES,
    )
    config_path = home / "config.yaml"
    require(config_path.is_file() and config_path.stat().st_size <= _JSON_LIMIT, "profile_config")
    raw = _read(config_path, _JSON_LIMIT)
    config = _profile_config(raw)
    if plan.policy_mode == "lookup":
        from scripts.lookup_backend_gateway import require_interactive_policy_profile

        require_interactive_policy_profile(config, home)
    else:
        from scripts.native_work_profile import validate_native_work_profile

        require(plan.native_status is not None, "native_status_missing")
        _validate_native_model_binding(config, plan)
        validate_native_work_profile(config, plan.native_status)
    return {
        "profile_mode": plan.policy_mode,
        "config_sha256": digest(config_path),
        "file_count": len(files),
    }


def _kokoro_mcp_config(options: dict[str, Any]) -> Path | None:
    fields = {"kokoro_mcp_config", "kokoro_mcp_config_sha256"}
    if not fields.intersection(options):
        return None
    accepted = False
    try:
        require(fields.issubset(options), "kokoro_mcp_config_fields")
        raw, expected = options["kokoro_mcp_config"], options["kokoro_mcp_config_sha256"]
        require(type(raw) is str and 0 < len(raw) <= 2048, "kokoro_mcp_config_path")
        config = Path(raw)
        require(config.is_absolute() and ".." not in config.parts,
                "kokoro_mcp_config_path")
        require(type(expected) is str and _HEX64.fullmatch(expected) is not None,
                "kokoro_mcp_config_digest")
        require(config.is_file() and not config.is_symlink()
                and config.stat().st_size <= _JSON_LIMIT
                and digest(config) == expected, "kokoro_mcp_config_binding")
        accepted = True
        return config
    except OSError:
        raise PreviewRefusal("kokoro_mcp_config_binding") from None
    finally:
        if not accepted:
            print('[kokoro-mcp-preview-refused] {"category":"configuration_refused",'
                  '"version":1}', file=sys.stderr, flush=True)


def _bound_kokoro_mcp_config(plan: PreviewPlanV1) -> Path | None:
    return _kokoro_mcp_config(plan.host_options)


def _verify_managed_kokoro_assets(plan: PreviewPlanV1, home: Path) -> None:
    """Exercise the existing factory binding without starting a worker or MCP scope."""
    config = _bound_kokoro_mcp_config(plan)
    if config is None:
        return
    accepted = False
    try:
        model, voices = _kokoro_asset_pins(plan)
        prefix = Path(".cache") / "hermes-realtime" / "kokoro" / model.sha256
        expected = [
            (prefix / model.filename, model.sha256, model.size),
            (prefix / voices.filename, voices.sha256, voices.size),
        ]
        planned = [
            (relative, sha, size)
            for _, relative, sha, size in _speech_asset_manifest(plan)
            if relative.is_relative_to(Path(".cache") / "hermes-realtime" / "kokoro")
        ]
        require(sorted(planned) == sorted(expected), "kokoro_mcp_asset_binding")
        _runtime_modules(plan)
        managed = importlib.import_module("hermes_realtime.providers.kokoro_mcp")
        expected_module = plan.runtime_target / "hermes_realtime" / "providers" / "kokoro_mcp.py"
        require(managed.__file__ is not None
                and Path(managed.__file__).resolve() == expected_module.resolve(),
                "kokoro_mcp_asset_binding")
        factory = managed.KokoroMcpWorkerFactory.from_config(config)
        try:
            factory.create(
                model_path=(home / prefix / model.filename).resolve(),
                voices_path=(home / prefix / voices.filename).resolve(),
                expected_model_sha256=model.sha256,
                expected_voices_sha256=voices.sha256,
                language="en-gb", max_pcm_bytes=16 * 1024 * 1024,
                attestation_voice=plan.speech["tts_voice"],
            )
        finally:
            factory.close()
        accepted = True
    except Exception:
        raise PreviewRefusal("kokoro_mcp_asset_binding") from None
    finally:
        if not accepted:
            stream = sys.stderr
            if stream is not None:
                try:
                    print('[kokoro-mcp-preview-refused] {"category":"asset_binding_refused",'
                          '"version":1}', file=stream, flush=True)
                except Exception:
                    if sys.stderr is stream:
                        sys.stderr = None


def verify_cpu_speech(plan: PreviewPlanV1) -> None:
    code = (
        "import importlib.metadata as m,json,sys; "
        "expected=json.loads(sys.argv[1]); "
        "actual={'moonshine_version':m.version('moonshine-voice'),"
        "'kokoro_version':m.version('kokoro-onnx'),"
        "'onnxruntime_version':m.version('onnxruntime')}; "
        "gpu=False; "
        "\ntry: m.distribution('onnxruntime-gpu'); gpu=True\n"
        "except m.PackageNotFoundError: pass\n"
        "print(json.dumps({'actual':actual,'gpu':gpu},sort_keys=True))"
    )
    expected = {
        name: plan.speech[name]
        for name in (
            "moonshine_version",
            "kokoro_version",
            "onnxruntime_version",
        )
    }
    completed = subprocess.run(
        [
            str(plan.executables["host_python"]),
            "-I",
            "-B",
            "-c",
            code,
            json.dumps(expected, sort_keys=True),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
        check=False,
        timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    require(
        completed.returncode == 0 and len(completed.stdout) <= 2048 and completed.stderr == "",
        "cpu_speech_probe",
    )
    facts = _json(completed.stdout.encode("utf-8"))
    require(
        type(facts) is dict
        and set(facts) == {"actual", "gpu"}
        and facts["actual"] == expected
        and facts["gpu"] is False,
        "cpu_speech_binding",
    )


def _kokoro_asset_pins(plan: PreviewPlanV1) -> tuple[Any, Any]:
    _runtime_modules(plan)
    kokoro = importlib.import_module("hermes_realtime.providers.kokoro")
    expected_module = plan.runtime_target / "hermes_realtime" / "providers" / "kokoro.py"
    require(Path(kokoro.__file__).resolve() == expected_module.resolve(), "kokoro_import_origin")
    return kokoro._MODEL_ASSET, kokoro._VOICES_ASSET


def _speech_asset_manifest(plan: PreviewPlanV1) -> list[tuple[Path, Path, str, int]]:
    model_pin, voice_pin = _kokoro_asset_pins(plan)

    receipt_path = plan.speech_assets["receipt"]
    require(
        receipt_path.is_file()
        and not receipt_path.is_symlink()
        and receipt_path.stat().st_size <= _MAX_SPEECH_RECEIPT_BYTES,
        "speech_cache_receipt_missing",
    )
    receipt = _json(_read(receipt_path, _MAX_SPEECH_RECEIPT_BYTES))
    require(type(receipt) is dict, "speech_cache_receipt_shape")
    files = receipt.get("files")
    sizes = receipt.get("file_sizes")
    require(
        type(files) is dict
        and 0 < len(files) <= _MAX_SPEECH_FILES
        and type(sizes) is dict
        and set(files) == set(sizes),
        "speech_cache_receipt_files",
    )
    moonshine_root = plan.speech_assets["moonshine_cache"]
    kokoro_root = plan.speech_assets["kokoro_cache"]
    require(
        moonshine_root.is_dir()
        and not moonshine_root.is_symlink()
        and kokoro_root.is_dir()
        and not kokoro_root.is_symlink()
        and kokoro_root.name == model_pin.sha256,
        "speech_cache_roots",
    )
    moonshine_root = moonshine_root.resolve(strict=True)
    kokoro_root = kokoro_root.resolve(strict=True)
    require(
        receipt.get("moonshine_cache_root") == str(moonshine_root)
        and receipt.get("kokoro_cache_root") == str(kokoro_root),
        "speech_cache_root_binding",
    )
    require(
        type(receipt.get("version")) is int
        and receipt.get("version") == 1
        and receipt.get("moonshine_tier") == plan.speech["stt_tier"]
        and receipt.get("moonshine_package_version") == plan.speech["moonshine_version"]
        and receipt.get("kokoro_model_sha256") == model_pin.sha256
        and receipt.get("kokoro_model_bytes") == model_pin.size
        and receipt.get("kokoro_voice") == plan.speech["tts_voice"]
        and receipt.get("kokoro_voice_sha256") == voice_pin.sha256
        and receipt.get("kokoro_voice_bytes") == voice_pin.size,
        "speech_asset_binding",
    )

    cache_roots = (moonshine_root, kokoro_root)
    for root in cache_roots:
        require(
            not root.is_symlink() and not (getattr(root.lstat(), "st_file_attributes", 0) & 0x400),
            "speech_asset_link",
        )

    result: list[tuple[Path, Path, str, int]] = []
    found_kokoro: set[str] = set()
    total = 0
    for raw_path, expected_sha in files.items():
        require(
            type(raw_path) is str
            and 0 < len(raw_path) <= 2048
            and type(expected_sha) is str
            and _HEX64.fullmatch(expected_sha) is not None,
            "speech_asset_entry",
        )
        source = Path(raw_path)
        require(
            source.is_absolute() and source.is_file() and not source.is_symlink(),
            "speech_asset_missing",
        )
        source = source.resolve(strict=True)
        roots = [root for root in cache_roots if source.is_relative_to(root)]
        require(len(roots) == 1, "speech_asset_outside_cache")
        root = roots[0]
        size = sizes[raw_path]
        require(
            type(size) is int
            and 0 < size <= _MAX_SPEECH_FILE_BYTES
            and source.stat().st_size == size,
            "speech_asset_size",
        )
        total += size
        require(total <= _MAX_SPEECH_TOTAL_BYTES, "speech_assets_total_bound")
        require(digest(source) == expected_sha, "speech_cache_integrity")
        relative = source.relative_to(root)
        if root == moonshine_root:
            destination = Path(".cache") / "moonshine" / relative
        else:
            destination = (
                Path(".cache") / "hermes-realtime" / "kokoro" / model_pin.sha256 / relative
            )
            if source.name == model_pin.filename:
                require(
                    (expected_sha, size) == (model_pin.sha256, model_pin.size),
                    "kokoro_model_asset",
                )
                found_kokoro.add("model")
            elif source.name == voice_pin.filename:
                require(
                    (expected_sha, size) == (voice_pin.sha256, voice_pin.size),
                    "kokoro_voice_asset",
                )
                found_kokoro.add("voice")
            else:
                raise ValueError("kokoro_asset_unexpected")
        result.append((source, destination, expected_sha, size))
    # The receipt is the admitted catalog. Unrelated shared-cache files are
    # never read or staged; verify_speech_assets requires exact staged equality.
    require(found_kokoro == {"model", "voice"}, "speech_asset_inventory")
    return result


def _is_link(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) & 0x400)


def _moonshine_cache_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for directory, subdirectories, names in os.walk(root, followlinks=False):
        base = Path(directory)
        require(not any(_is_link(base / name) for name in subdirectories), "speech_asset_link")
        for name in names:
            path = base / name
            require(not _is_link(path) and path.is_file(), "speech_asset_link")
            found.append(path)
            require(len(found) <= _MAX_SPEECH_FILES, "speech_cache_receipt_files")
    return found


def make_speech_receipt(plan: PreviewPlanV1) -> dict[str, int | str]:
    """Write the receipt that `_speech_asset_manifest` admits, from existing caches only."""
    model_pin, voice_pin = _kokoro_asset_pins(plan)
    receipt_path = plan.speech_assets["receipt"]
    require(not receipt_path.exists() and not receipt_path.is_symlink(), "speech_receipt_exists")
    moonshine_root = plan.speech_assets["moonshine_cache"]
    kokoro_root = plan.speech_assets["kokoro_cache"]
    require(
        moonshine_root.is_dir()
        and not _is_link(moonshine_root)
        and kokoro_root.is_dir()
        and not _is_link(kokoro_root)
        and kokoro_root.name == model_pin.sha256,
        "speech_cache_roots",
    )
    moonshine_root = moonshine_root.resolve(strict=True)
    kokoro_root = kokoro_root.resolve(strict=True)
    # The consumer admits each file under exactly one root.
    require(
        not moonshine_root.is_relative_to(kokoro_root)
        and not kokoro_root.is_relative_to(moonshine_root),
        "speech_cache_roots",
    )

    pinned = (
        (kokoro_root / model_pin.filename, model_pin, "kokoro_model_asset"),
        (kokoro_root / voice_pin.filename, voice_pin, "kokoro_voice_asset"),
    )
    selected = [(path, None, "") for path in _moonshine_cache_files(moonshine_root)]
    require(bool(selected), "speech_cache_receipt_files")
    for path, pin, category in pinned:
        require(path.is_file() and not _is_link(path), category)
        selected.append((path, pin, category))
    require(0 < len(selected) <= _MAX_SPEECH_FILES, "speech_cache_receipt_files")

    files: dict[str, str] = {}
    sizes: dict[str, int] = {}
    total = 0
    for path, pin, category in selected:
        resolved = path.resolve(strict=True)
        require(0 < len(str(resolved)) <= 2048, "speech_asset_entry")
        require(
            resolved.is_relative_to(moonshine_root if pin is None else kokoro_root),
            "speech_asset_outside_cache",
        )
        # resolve() returns on-disk case; the consumer matches pinned names exactly.
        require(pin is None or resolved.name == pin.filename, category)
        size = resolved.stat().st_size
        require(0 < size <= _MAX_SPEECH_FILE_BYTES, "speech_asset_size")
        total += size
        require(total <= _MAX_SPEECH_TOTAL_BYTES, "speech_assets_total_bound")
        sha = digest(resolved)
        if pin is not None:
            require((sha, size) == (pin.sha256, pin.size), category)
        files[str(resolved)] = sha
        sizes[str(resolved)] = size

    encoded = json.dumps(
        {
            "version": 1,
            "moonshine_tier": plan.speech["stt_tier"],
            "moonshine_package_version": plan.speech["moonshine_version"],
            "moonshine_cache_root": str(moonshine_root),
            "kokoro_cache_root": str(kokoro_root),
            "kokoro_model_sha256": model_pin.sha256,
            "kokoro_model_bytes": model_pin.size,
            "kokoro_voice": plan.speech["tts_voice"],
            "kokoro_voice_sha256": voice_pin.sha256,
            "kokoro_voice_bytes": voice_pin.size,
            "files": files,
            "file_sizes": sizes,
        }
    ).encode("utf-8")
    require(len(encoded) <= _MAX_SPEECH_RECEIPT_BYTES, "speech_cache_receipt_bound")
    created = False
    try:
        with receipt_path.open("xb") as stream:
            created = True
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        raise PreviewRefusal("speech_receipt_exists") from None
    except BaseException:
        if created:
            receipt_path.unlink(missing_ok=True)
        raise
    return {"category": "speech_receipt_written", "files": len(files)}


def verify_speech_assets(plan: PreviewPlanV1, home: Path | None = None) -> dict[str, int | str]:
    assets = _speech_asset_manifest(plan)
    total = 0
    expected_staged: set[Path] = set()
    for _, relative, expected_sha, size in assets:
        total += size
        if home is not None:
            staged = home / relative
            expected_staged.add(staged.resolve())
            require(
                staged.is_file()
                and not staged.is_symlink()
                and staged.stat().st_size == size
                and digest(staged) == expected_sha,
                "speech_asset_stage_integrity",
            )
    if home is not None:
        roots = (
            home / ".cache" / "moonshine",
            home / ".cache" / "hermes-realtime" / "kokoro",
        )
        actual_staged: set[Path] = set()
        for root in roots:
            if not root.exists():
                continue
            require(root.is_dir() and not root.is_symlink(), "speech_asset_stage_root")
            entries = [root, *root.rglob("*")]
            require(
                all(
                    not entry.is_symlink()
                    and not (getattr(entry.lstat(), "st_file_attributes", 0) & 0x400)
                    for entry in entries
                ),
                "speech_asset_stage_link",
            )
            actual_staged.update(entry.resolve() for entry in entries if entry.is_file())
        require(actual_staged == expected_staged, "speech_asset_stage_inventory")
    return {
        "file_count": len(assets),
        "bytes": total,
        "receipt_sha256": digest(plan.speech_assets["receipt"]),
    }


def native_web_evidence_contract(config: dict[str, Any]) -> str | None:
    from scripts.native_work_profile import web_evidence_selected

    return "hermes.web-evidence/v1" if web_evidence_selected(config) else None


def _native_credential_python(plan: PreviewPlanV1) -> Path:
    """Resolve native Hermes's base interpreter, avoiding a Windows venv child."""
    try:
        completed = subprocess.run(
            [str(plan.hermes_python), "-I", "-B", "-S", "-c",
             "import json,sys; print(json.dumps({'base':sys._base_executable}))"],
            env=_base_environment(), stdin=subprocess.DEVNULL, capture_output=True,
            text=True, encoding="utf-8", timeout=15,
        )
        require(completed.returncode == 0 and completed.stderr == ""
                and len(completed.stdout) <= 4096,
                "native_credential_binding")
        value = _json(completed.stdout.encode("utf-8"))
        require(set(value) == {"base"} and type(value["base"]) is str,
                "native_credential_binding")
        base = Path(value["base"])
        require(base.is_absolute() and base.is_file(), "native_credential_binding")
        return base.resolve(strict=True)
    except Exception:
        raise PreviewRefusal("native_credential_binding") from None


def _verify_native_credentials(plan: PreviewPlanV1, config: dict[str, Any]) -> None:
    accepted = False
    try:
        module = importlib.import_module("hermes_realtime.integration.codex_access_credentials")
        expected = plan.runtime_target / "hermes_realtime/integration/codex_access_credentials.py"
        require(module.__file__ is not None
                and Path(module.__file__).resolve() == expected.resolve(),
                "native_credential_binding")
        module.validate_native_binding(config, _native_credential_python(plan), expected)
        accepted = True
    except Exception:
        raise PreviewRefusal("native_credential_binding") from None
    finally:
        if not accepted:
            print('[native-credential-refused] {"version":1,"category":"binding_refused"}',
                  file=sys.stderr, flush=True)


def _native_credential_packages(plan: PreviewPlanV1) -> Path:
    """Discover the matching native environment's purelib without loading a model."""
    try:
        completed = subprocess.run(
            [str(plan.hermes_python), "-I", "-B", "-c",
             "import json,sysconfig; "
             "print(json.dumps({'packages':sysconfig.get_path('purelib')}))"],
            env=_base_environment(), stdin=subprocess.DEVNULL, capture_output=True,
            text=True, encoding="utf-8", timeout=15,
        )
        require(completed.returncode == 0 and completed.stderr == ""
                and len(completed.stdout) <= 4096,
                "native_credential_binding")
        value = _json(completed.stdout.encode("utf-8"))
        require(set(value) == {"packages"} and type(value["packages"]) is str,
                "native_credential_binding")
        packages = Path(value["packages"])
        require(packages.is_absolute() and packages.is_dir(), "native_credential_binding")
        return packages.resolve(strict=True)
    except Exception:
        raise PreviewRefusal("native_credential_binding") from None


def _verify_native_credential_runtime(plan: PreviewPlanV1, home: Path) -> None:
    if plan.policy_mode != "native":
        return
    config_bytes = _read(home / "config.yaml", _JSON_LIMIT)
    config = _profile_config(config_bytes)
    settings = config.get("plugins", {}).get("entries", {}).get("hermes-realtime", {}).get(
        "settings", {})
    if "key_cmd_argv" not in settings.get("presentation", {}):
        return
    accepted = False
    try:
        require(home.resolve() == (plan.output / "input" / "home").resolve()
                and home.resolve() != plan.profile_source.resolve(),
                "native_credential_binding")
        module = importlib.import_module("hermes_realtime.integration.native_credential_probe")
        expected = plan.runtime_target / "hermes_realtime/integration/native_credential_probe.py"
        require(module.__file__ is not None
                and Path(module.__file__).resolve() == expected.resolve(),
                "native_credential_binding")
        provider = config["model"]["provider"]
        selected = config["providers"][provider.split(":", 1)[1]]
        env_file = _served_env_file(plan, home)
        scratch = Path(tempfile.mkdtemp(prefix="credential-probe-", dir=plan.output))
        require(scratch.parent.resolve() == plan.output.resolve()
                and scratch.is_dir() and not scratch.is_symlink()
                and not (getattr(scratch.lstat(), "st_file_attributes", 0) & 0x400),
                "native_credential_binding")
        copied = _copy_bounded_file(home / "config.yaml", scratch / "config.yaml", _JSON_LIMIT)
        require(copied == hashlib.sha256(config_bytes).hexdigest()
                and digest(scratch / "config.yaml") == copied, "native_credential_binding")
        # Native configuration/pool defaults stay in this retained private scratch
        # home, never the profile that finalize will copy into. Do not delete it.
        module.verify_native_credential_resolution(
            executable=_native_credential_python(plan), hermes_source=plan.hermes_source,
            native_site_packages=_native_credential_packages(plan),
            home=scratch, env_file=env_file, provider=provider, base_url=selected["base_url"],
            model=selected["default_model"], api_mode=selected["api_mode"],
            command=selected["key_cmd"],
            environment=_gateway_environment(scratch, plan.ports["api"]),
        )
        accepted = True
    except Exception:
        raise PreviewRefusal("native_credential_binding") from None
    finally:
        if not accepted:
            print('[native-credential-refused] {"version":1,"category":"runtime_refused"}',
                  file=sys.stderr, flush=True)


def verify_host_profile_mode(plan: PreviewPlanV1, home: Path | None = None) -> None:
    import importlib
    import inspect

    runtime_target = plan.runtime_target.resolve(strict=True)
    sys.path.insert(0, str(runtime_target))
    try:
        module = importlib.import_module("hermes_realtime.host_launcher")
        expected = plan.runtime_target / "hermes_realtime" / "host_launcher.py"
        require(Path(module.__file__).resolve() == expected.resolve(), "host_launcher_origin")
        parameters = inspect.signature(module.build_local_host_launcher).parameters
        _verify_host_pronunciations(plan, module)
        if plan.policy_mode == "native":
            require("hermes_discover_tools" in parameters, "native_discovery_unavailable")
            config = _profile_config(
                _read((home or plan.profile_source) / "config.yaml", _JSON_LIMIT))
            if native_web_evidence_contract(config) is not None:
                require(
                    "hermes_web_evidence_contract" in parameters,
                    "native_web_evidence_unavailable",
                )
                presentation = importlib.import_module(
                    "hermes_realtime.integration.presentation_transport"
                )
                expected_presentation = (
                    plan.runtime_target / "hermes_realtime/integration/presentation_transport.py"
                )
                require(
                    Path(presentation.__file__).resolve() == expected_presentation.resolve(),
                    "native_web_presentation_origin",
                )
                settings = config["plugins"]["entries"]["hermes-realtime"]["settings"]
                try:
                    presentation.Presentation(settings["presentation"])
                except (TypeError, ValueError):
                    raise PreviewRefusal("native_web_presentation_config") from None
                if "key_cmd_argv" in settings["presentation"]:
                    _verify_native_credentials(plan, config)
        else:
            require("hermes_lookup_policy" in parameters, "lookup_policy_unavailable")
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(str(runtime_target))


def _served_env_file(plan: PreviewPlanV1, home: Path) -> Path:
    """The .env the run will serve: prepare's staged home has none yet, and the handoff
    copies the source profile's."""
    env_file = home / ".env"
    return env_file if env_file.is_file() else plan.profile_source / ".env"


def _verify_companion_binding(plan: PreviewPlanV1, home: Path | None = None) -> None:
    """The gateway serves the companion on the port its profile's .env names, and serve
    waits for a listener on the plan's port, so a plan naming another port can never start.
    """
    env_file = _served_env_file(plan, home or plan.profile_source)
    require(env_file.is_file(), "profile_auth_missing")
    _, host = _runtime_modules(plan)
    try:
        companion = host._load_voice_companion(env_file, {})
    except ValueError:
        raise PreviewRefusal("companion_port_binding") from None
    require(
        companion is not None and companion.port == plan.ports["companion"],
        "companion_port_binding",
    )


def preflight(plan: PreviewPlanV1, home: Path | None = None) -> dict[str, Any]:
    verify_realtime_runtime(plan)
    verify_profile(plan, home or plan.profile_source)
    verify_cpu_speech(plan)
    verify_host_profile_mode(plan, home or plan.profile_source)
    _verify_companion_binding(plan, home or plan.profile_source)
    verify_speech_assets(plan, home or plan.profile_source)
    _verify_managed_kokoro_assets(plan, home or plan.profile_source)
    _verify_native_credential_runtime(plan, home or plan.profile_source)
    return {
        "category": "preflight_ready",
        "launch_authorized": False,
        "ports": _owned_ports(plan),
    }


def parse_preflight_result(completed: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    """Accept only one bounded supervisor status line and its matching exit code."""
    if type(completed) is not subprocess.CompletedProcess:
        raise ValueError("preflight_result_type")
    stdout = completed.stdout
    if type(stdout) is not str or not 0 < len(stdout.encode("utf-8")) <= _STATUS_LIMIT:
        raise ValueError("preflight_output_bound")
    if not stdout.endswith("\n") or stdout.count("\n") != 1 or not stdout.startswith(_PREFIX):
        raise ValueError("preflight_output_shape")
    raw = stdout[len(_PREFIX) : -1]

    def unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in items:
            if key in value:
                raise ValueError("preflight_duplicate_field")
            value[key] = item
        return value

    try:
        status = json.loads(raw, object_pairs_hook=unique)
    except (json.JSONDecodeError, ValueError) as error:
        if isinstance(error, ValueError) and error.args == ("preflight_duplicate_field",):
            raise
        raise ValueError("preflight_json_invalid") from None
    if type(status) is not dict or type(status.get("category")) is not str:
        raise ValueError("preflight_status_schema")
    if status["category"] == "preflight_ready":
        if set(status) != {"category", "launch_authorized", "ports"}:
            raise ValueError("preflight_ready_schema")
        ports = status.get("ports")
        if (
            type(status.get("launch_authorized")) is not bool
            or status["launch_authorized"]
            or type(ports) is not list
            or len(ports) > 8
            or any(type(port) is not int or not 1024 <= port <= 65535 for port in ports)
            or len(set(ports)) != len(ports)
        ):
            raise ValueError("preflight_ready_schema")
        if type(completed.returncode) is not int or completed.returncode != 0:
            raise ValueError("preflight_exit_mismatch")
    elif status["category"] == "refused":
        if set(status) != {"category", "failure_kind", "failure_category"}:
            raise ValueError("preflight_refused_schema")
        if (
            type(status["failure_kind"]) is not str
            or status["failure_kind"]
            not in {
                "RuntimeError",
                "ValueError",
                "OSError",
                "TimeoutError",
                "TypeError",
                "ImportError",
                "PermissionError",
                "other",
            }
            or type(status["failure_category"]) is not str
            or not _LABEL.fullmatch(status["failure_category"])
            or type(completed.returncode) is not int
            or completed.returncode == 0
        ):
            raise ValueError("preflight_exit_mismatch")
    else:
        raise ValueError("preflight_status_schema")
    return status


def record_prepared_after_preflight(
    plan: dict[str, Any], completed: subprocess.CompletedProcess[str], destination: Path
) -> dict[str, Any]:
    """Write a completion receipt only after a real successful supervisor preflight."""
    status = parse_preflight_result(completed)
    if status["category"] != "preflight_ready":
        raise ValueError("preflight_refused")
    if type(plan) is not dict or plan.get("version") != 1:
        raise ValueError("plan_schema")
    receipt = dict(plan)
    receipt["preflight"] = "accepted"
    encoded = json.dumps(receipt, sort_keys=True, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > 65536:
        raise ValueError("prepared_receipt_bound")
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    return receipt


def emit(status: Mapping[str, Any]) -> None:
    print(_PREFIX + json.dumps(dict(status), sort_keys=True, separators=(",", ":")), flush=True)


def _copy_bounded_file(source: Path, destination: Path, maximum: int) -> str:
    require(
        source.is_file()
        and not source.is_symlink()
        and not (getattr(source.lstat(), "st_file_attributes", 0) & 0x400)
        and source.stat().st_size <= maximum,
        "profile_file_refused",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, destination.open("xb") as writer:
        copied = 0
        hasher = hashlib.sha256()
        while True:
            block = reader.read(min(65536, maximum + 1 - copied))
            if not block:
                break
            copied += len(block)
            require(copied <= maximum, "profile_file_bound")
            hasher.update(block)
            writer.write(block)
        writer.flush()
        os.fsync(writer.fileno())
    require(copied == source.stat().st_size, "profile_copy_size")
    return hasher.hexdigest()


def _staged_config(config: dict[str, Any], skills: Path) -> str:
    """The config, naming the copy's own skills as a folder Hermes reads and never writes.

    The copy is served from a Hermes home that lasts, whose own skills folder belongs to
    Hermes: what it learned there must outlive this copy, and a copy's skills must not.
    """
    section = config.get("skills")
    section = {} if section is None else section
    require(type(section) is dict, "profile_skills")
    named = section.get("external_dirs")
    named = [] if named is None else [named] if type(named) is str else named
    require(type(named) is list and all(type(item) is str for item in named), "profile_skills")
    staged = config | {"skills": section | {"external_dirs": [str(skills), *named]}}
    try:
        return json.dumps(staged, sort_keys=True)
    except (TypeError, ValueError):
        raise PreviewRefusal("profile_config_parse") from None


def stage_preflight_profile(plan: PreviewPlanV1) -> Path:
    """Stage the config and verified speech assets; private profile data waits for handoff."""
    profile = plan.output / "input" / "home"
    require(
        plan.output.is_dir() and not plan.output.is_symlink() and not any(plan.output.iterdir()),
        "output_not_fresh",
    )
    profile.mkdir(parents=True)
    source_config = plan.profile_source / "config.yaml"
    config = _profile_config(_read(source_config, _JSON_LIMIT))
    if plan.policy_mode == "native":
        from scripts.native_work_profile import build_native_work_profile

        require(plan.native_status is not None, "native_status_missing")
        _validate_native_model_binding(config, plan)
        config = build_native_work_profile(
            config, plan.native_status, profile / "empty-working-folder"
        )
    (profile / "config.yaml").write_text(
        _staged_config(config, profile / "skills"), encoding="utf-8"
    )
    if plan.policy_mode == "lookup":
        from scripts.stage_lookup_policy import stage_lookup_policy

        stub = plan.output / "policy-stub"
        stub.mkdir()
        result = stage_lookup_policy(
            stub, ROOT / "tests" / "fixtures" / "plugin_generation_candidate"
        )
        require(result.get("policy") == _POLICY, "lookup_policy_revision")
        source_plugin = stub / "plugins" / _PLUGIN
        target_plugin = profile / "plugins" / _PLUGIN
        target_plugin.parent.mkdir()
        shutil.copytree(source_plugin, target_plugin)
        expected = result.get("files_sha256")
        require(
            type(expected) is dict and set(expected) == {p.name for p in target_plugin.iterdir()},
            "lookup_policy_shape",
        )
        for name, expected_sha in expected.items():
            require(digest(target_plugin / name) == expected_sha, "lookup_policy_copy")
    for source, relative, expected_sha, size in _speech_asset_manifest(plan):
        target = profile / relative
        _copy_bounded_file(source, target, min(size, _MAX_SPEECH_FILE_BYTES))
        require(digest(target) == expected_sha, "speech_asset_stage_copy")
    verify_speech_assets(plan, profile)
    return profile


def _memory_provider_config_inspection(plan: PreviewPlanV1, profile: Path) -> str | None:
    """The staged config's memory-provider category; configuration only, never a readback."""
    if plan.policy_mode != "native":
        return None
    from scripts.native_work_profile import memory_provider_inspection

    return memory_provider_inspection(
        _profile_config(_read(profile / "config.yaml", _JSON_LIMIT))
    )


def run_preflight(plan_path: Path, home: Path) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "-I",
        "-B",
        str(Path(__file__).resolve()),
        "preflight",
        "--plan",
        str(plan_path),
        "--home",
        str(home),
    ]
    return subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
        timeout=120,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def prepare(plan_path: Path) -> dict[str, Any]:
    raw_plan = _json(_read(plan_path))
    plan = load_plan(plan_path)
    require(not plan.output.exists() and not plan.output.is_symlink(), "output_already_exists")
    plan.output.mkdir(parents=False)
    try:
        profile = stage_preflight_profile(plan)
        staged_plan_path = plan.output / "plan.private.json"
        staged_plan_path.write_bytes(_read(plan_path))
        completed = run_preflight(staged_plan_path, profile)
        status = parse_preflight_result(completed)
    except ValueError as error:
        status = _failure_status(error) if _is_category_refusal(error) else {
            "category": "refused",
            "failure_kind": "RuntimeError",
            "failure_category": (
                "preflight_output_invalid"
                if error.args == ("preflight_output_shape",)
                else "preparation_failed"
            ),
        }
    except (OSError, subprocess.SubprocessError):
        status = {
            "category": "refused",
            "failure_kind": "OSError",
            "failure_category": "preparation_failed",
        }
    if status["category"] != "preflight_ready":
        refusal = {
            "version": 1,
            "category": "preparation_refused",
            "failure_kind": status.get("failure_kind", "RuntimeError"),
            "failure_category": status.get("failure_category", "preflight_refused"),
            "prepared": False,
        }
        with (plan.output / "preparation-refused.private.json").open(
            "x", encoding="utf-8"
        ) as stream:
            json.dump(refusal, stream, sort_keys=True)
        raise ValueError("preflight_refused")
    prepared_plan = {
        "version": 1,
        "plan": raw_plan,
        "plan_sha256": digest(plan_path),
        "profile": str(profile),
        "config_sha256": digest(profile / "config.yaml"),
        "source_config_sha256": digest(plan.profile_source / "config.yaml"),
        "speech_asset_receipt_sha256": digest(plan.speech_assets["receipt"]),
        "plugin_files_sha256": (
            {path.name: digest(path) for path in (profile / "plugins" / _PLUGIN).iterdir()}
            if plan.policy_mode == "lookup"
            else {}
        ),
        "output": str(plan.output),
        "policy_mode": plan.policy_mode,
        "memory_provider_config_inspection": _memory_provider_config_inspection(plan, profile),
        "profile_complete": False,
        "preflight": "accepted",
    }
    destination = plan.output / "prepared.private.json"
    record_prepared_after_preflight(prepared_plan, completed, destination)
    return {"category": "prepared", "profile_complete": False, "output": str(plan.output)}


def _read_json_file(path: Path, limit: int = _JSON_LIMIT) -> dict[str, Any]:
    require(
        path.is_file()
        and not path.is_symlink()
        and not (getattr(path.lstat(), "st_file_attributes", 0) & 0x400),
        "receipt_file",
    )
    value = _json(_read(path, limit))
    require(type(value) is dict, "receipt_shape")
    return value


def _listener_rows(port: int) -> list[tuple[str, int]]:
    from scripts.lookup_backend_task import listener_rows

    return listener_rows(port)


def _dev_readiness(plan: PreviewPlanV1) -> bool:
    return plan.readiness_policy == "dev_owned_services"


def _tcp_accepting(port: int) -> bool:
    from scripts.preview_readiness import tcp_accepting

    return tcp_accepting(port)


def _endpoint_snapshot(plan: PreviewPlanV1, ports: Any) -> dict[int, Any]:
    observe = _tcp_accepting if _dev_readiness(plan) else _listener_rows
    return {port: observe(port) for port in ports}


def _endpoint_count(plan: PreviewPlanV1, snapshot: dict[int, Any]) -> int:
    return sum(snapshot.values()) if _dev_readiness(plan) else sum(map(len, snapshot.values()))


def _require_host_http_ready(port: int) -> None:
    import http.client

    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        require(response.status == 200, "host_http_not_ready")
        response.close()
    finally:
        connection.close()


def _require_owned_endpoint_rows(
    rows: Any, expected_pid: int, members: set[int], expected_count: int,
    *, role_pids: set[int] | None = None,
) -> int:
    allowed = {expected_pid} if role_pids is None else role_pids
    require(
        type(expected_pid) is int
        and expected_pid > 0
        and expected_pid in members
        and type(allowed) is set
        and expected_pid in allowed
        and allowed <= members
        and type(rows) is list
        and len(rows) == expected_count
        and all(
            type(row) is tuple
            and len(row) == 2
            and row[0] == "127.0.0.1"
            and type(row[1]) is int
            and row[1] in allowed
            for row in rows
        ),
        "endpoint_owner",
    )
    owners = {row[1] for row in rows}
    require(len(owners) == 1, "endpoint_owner")
    return next(iter(owners))


def _owned_role_members(root_pid: int, members: set[int]) -> set[int]:
    from scripts.rehearse_desktop_mvp import descendants, process_table

    return descendants(process_table(), {root_pid}) & members


def _require_gateway_health_owner(health: Any, expected_pid: int, members: set[int]) -> None:
    require(
        type(health) is dict
        and type(health.get("pid")) is int
        and health["pid"] == expected_pid
        and health["pid"] in members,
        "gateway_health_owner",
    )


def _started_at(pid: int) -> int | None:
    from scripts.rehearse_desktop_mvp import ProcessUnobservable, started_at

    try:
        return started_at(pid)
    except ProcessUnobservable:
        # Not known to be dead. Only a process that is positively not running is absent.
        raise PreviewRefusal("previous_process_unobservable") from None


def _previous_dev_readiness(policy: Any, plan: PreviewPlanV1, category: str) -> bool:
    """The one pairing both stop categories enforce: a DEV run hands off only to a DEV plan."""
    require(
        type(policy) is str and policy in {"kernel_listeners", "dev_owned_services"}, category
    )
    previous_dev: bool = policy == "dev_owned_services"
    require(not previous_dev or _dev_readiness(plan), category)
    return previous_dev


_TAIL = "voice-tail-v1.json"
_DELETES = "voice-tail-v1.deletes.json"
_HOST_LOCKS = ("hermes-runs-v1.json.lock", _TAIL + ".lock")
# Present in a state root exactly while adopt_state owns its contents.
_ADOPTING = "adoption.private.json"
_ADOPTING_RECORD = b'{"category":"adopting","version":1}'
_MAX_STATE_ENTRIES = 4096
# Exactly the names run_record.write_run_record creates beside the three host records.
_STATE_TEMPORARY = re.compile(
    r"\.(?:hermes-runs-v1|voice-tail-v1|voice-tail-v1\.deletes)\.json\.[a-z0-9_]{8}\.tmp\Z"
)


def _state_temporaries(previous: Path) -> int:
    """Count, never read or remove, the plaintext temporaries a killed host writer left.

    Only a host that reopens a state directory removes them, and none reopens a previous run.
    """
    count = 0
    try:
        with os.scandir(previous / "state") as entries:
            for index, entry in enumerate(entries):
                require(index < _MAX_STATE_ENTRIES, "previous_state_bound")
                count += _STATE_TEMPORARY.fullmatch(entry.name) is not None
    except FileNotFoundError:
        return 0
    return count


def _drive_type(anchor: str) -> int:
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kind: int = kernel.GetDriveTypeW(ctypes.c_wchar_p(anchor))
    return kind


def _conversation_store(plan: PreviewPlanV1) -> Path:
    """The one voice tail every run of this state root opens. It is never in a run directory.

    The store's lock and its atomic replace are only dependable on a local fixed volume.
    """
    if sys.platform == "win32":
        kind = _drive_type(plan.state_root.anchor)
        require(type(kind) is int and kind == 3, "state_root_not_local")  # DRIVE_FIXED
    return plan.state_root / _TAIL


def _require_host_locks_free(
    state: Path, names: tuple[str, ...], file_category: str, held_category: str
) -> None:
    """Probe each existing host lock without creating or writing it; a held one refuses."""
    for name in names:
        lock_path = state / name
        if _absent(lock_path):
            continue
        require(
            lock_path.is_file()
            and not lock_path.is_symlink()
            and not (getattr(lock_path.lstat(), "st_file_attributes", 0) & 0x400),
            file_category,
        )
        require(not _host_lock_held(lock_path), held_category)


def _archive_home(plan: PreviewPlanV1) -> Path:
    """The one Hermes home every copy on this state root is served from.

    Hermes keeps the archived voice rows, their positions, learned skills and memory there,
    and the saved conversation beside it says which rows it holds. They stay together.
    """
    return plan.state_root / "hermes-home"


def _lock_archive_home(plan: PreviewPlanV1) -> int:
    """Own the home until this process ends, or refuse. Returns the handle that says so.

    The lock file is opened without sharing, so the lock is an open handle and not a byte
    range: another process can hold it on, as ``_home_keeper`` does.
    """
    import _winapi

    plan.state_root.mkdir(parents=True, exist_ok=True)
    home = _archive_home(plan)
    require(_absent(home) or (home.is_dir() and not _is_link(home)), "archive_home_directory")
    path = home.with_name(home.name + ".lock")
    require(_absent(path) or (path.is_file() and not _is_link(path)), "archive_home_lock_file")
    try:
        return _winapi.CreateFile(
            str(path), _winapi.GENERIC_READ | _winapi.GENERIC_WRITE,
            0, 0, 4, 0, 0,  # No sharing, default security, OPEN_ALWAYS.
        )
    except OSError as error:
        held = error.winerror == 32  # ERROR_SHARING_VIOLATION
        raise PreviewRefusal("archive_home_held" if held else "archive_home_lock") from None


def _start_home_keeper() -> subprocess.Popen[bytes]:
    """Start the keeper. Call it before the Job exists, or the keeper would end with it."""
    return subprocess.Popen(
        [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "home-keeper"],
        env=_base_environment(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )


def _keep_home_locked(keeper: subprocess.Popen[bytes], containment: Any, lock: int) -> None:
    """Hand the lock and the Job to the keeper; nothing may write to the home before this."""
    assert keeper.stdin is not None and keeper.stdout is not None
    try:
        keeper.stdin.write(f"{os.getpid()} {containment._job} {lock}\n".encode("ascii"))
        keeper.stdin.flush()
        answer = keeper.stdout.readline(16)
    except OSError:
        answer = b""
    require(answer.strip() == b"held", "archive_home_keeper")


def _home_keeper() -> int:
    """Hold the home's lock until its owner and everything the owner started are gone.

    An owner that is killed takes its own handles with it, and the Job then ends the gateway
    and its children a moment later. In that moment the next start could lock and write the
    home they still have open. This process stands outside the Job with a second handle on
    both: once the owner is gone it ends the Job, waits until no process is left in it, and
    only then exits, which gives the lock back. If this process dies first, the owner's own
    handles still hold the lock and still end the Job.
    """
    import _winapi
    import ctypes

    words = sys.stdin.buffer.readline(128).split()
    if len(words) != 3:
        return 1  # The owner ended before it handed anything over.
    pid, job_handle, lock_handle = (int(word) for word in words)
    # PROCESS_DUP_HANDLE and SYNCHRONIZE.
    owner = _winapi.OpenProcess(0x00100040, False, pid)
    job, _lock = (
        _winapi.DuplicateHandle(
            owner, handle, _winapi.GetCurrentProcess(), 0, False, _winapi.DUPLICATE_SAME_ACCESS)
        for handle in (job_handle, lock_handle)
    )
    print("held", flush=True)
    _winapi.WaitForSingleObject(owner, _winapi.INFINITE)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    accounting = (ctypes.c_uint32 * 12)()  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
    while True:
        kernel.TerminateJobObject(ctypes.c_void_p(job), 1)
        read = kernel.QueryInformationJobObject(
            ctypes.c_void_p(job), 1, accounting, ctypes.sizeof(accounting), None)
        if read and accounting[10] == 0:  # ActiveProcesses
            return 0
        time.sleep(0.02)


def _install_profile_inputs(profile: Path, home: Path, config_sha256: str) -> None:
    """Replace the inputs a copy supplies in ``home``; everything else there is Hermes's.

    They are removed first, so one this copy no longer supplies does not stay. A start that
    dies anywhere in here is completed by the next one, and none serves the home before.
    """
    home.mkdir(exist_ok=True)
    names = ("config.yaml", ".env", "SOUL.md", "hooks", "plugins")
    for name in names:
        installed = home / name
        if _absent(installed):
            continue
        require(not _is_link(installed), "archive_home_input")
        if installed.is_dir():
            shutil.rmtree(installed)
        else:
            installed.unlink()
    for name in names:
        supplied = profile / name
        if supplied.is_dir():
            _copy_tree(supplied, home / name)
        elif not _absent(supplied):
            _copy_bounded_file(supplied, home / name, _MAX_PROFILE_BYTES)
    require(digest(home / "config.yaml") == config_sha256, "profile_config_copy")


def _prepare_archive_home(plan: PreviewPlanV1, profile: Path, config_sha256: str) -> Path:
    """Make the locked home serve this copy, and settle what the saved conversation claims.

    The bound runtime reads the home and may change the saved conversation; whatever it
    answers, voice starts, and this one line is what says why an archive will refuse.
    """
    home = _archive_home(plan)
    _install_profile_inputs(profile, home, config_sha256)
    _runtime_modules(plan)
    archive_claim = importlib.import_module("hermes_realtime.archive_claim")
    expected = plan.runtime_target / "hermes_realtime" / "archive_claim.py"
    require(
        Path(str(archive_claim.__file__)).resolve() == expected.resolve(),
        "archive_claim_import_origin",
    )
    state = archive_claim.settle_archive_claim(_conversation_store(plan), home)
    emit({"category": "archive_claim", "state": state})
    return home


def _require_state_root_available(plan: PreviewPlanV1) -> None:
    """Refuse, before this run owns anything, a store its host could not open and restore.

    This only reads, and it is not what keeps two hosts off one conversation: the host
    itself takes the store's lock when it opens the tail and holds it until it closes.
    """
    _conversation_store(plan)
    root = plan.state_root
    if _absent(root):
        return  # Genesis: the first host creates the store.
    require(root.is_dir() and not _is_link(root), "state_root_directory")
    _require_host_locks_free(root, (_TAIL + ".lock",), "state_root_lock_file", "state_root_held")
    # Only an interrupted adoption refuses, and it says so itself: running it again
    # completes it. Nothing is inferred from which records exist. A host killed between
    # its two writes leaves a forget record without a tail, even on a first run, and the
    # next host opens that store and completes it.
    require(_absent(root / _ADOPTING), "state_root_incomplete")


def _voice_state_runtime(runtime_target: Path) -> tuple[int, int, Any]:
    """The tail and forget-record bounds and the store's own writer, from the bound runtime."""
    package_parent = runtime_target.resolve(strict=True)
    sys.path.insert(0, str(package_parent))
    try:
        import hermes_realtime.integration.run_record as run_record
        import hermes_realtime.integration.voice_deletes as voice_deletes
        import hermes_realtime.integration.voice_tail as voice_tail

        expected = runtime_target / "hermes_realtime" / "integration"
        require(
            all(
                Path(module.__file__).resolve() == (expected / name).resolve()
                for module, name in (
                    (voice_tail, "voice_tail.py"),
                    (voice_deletes, "voice_deletes.py"),
                    (run_record, "run_record.py"),
                )
            ),
            "voice_tail_import_origin",
        )
        return (
            voice_tail.max_voice_tail_bytes(32, 1024),
            voice_deletes.MAX_VOICE_DELETES_BYTES,
            run_record,
        )
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(str(package_parent))


def _read_state_file(path: Path, maximum: int, category: str) -> bytes:
    require(
        path.is_file()
        and not path.is_symlink()
        and not (getattr(path.lstat(), "st_file_attributes", 0) & 0x400)
        and path.stat().st_size <= maximum,
        category,
    )
    return _read(path, maximum)


def adopt_state(plan_path: Path, source: Path) -> dict[str, Any]:
    """Carry one stopped run's saved conversation into an empty state root, once.

    The source run is only read. Under the store's lock, a marker is written first and
    removed last; between the two the store is this command's and ``serve`` refuses it.
    The forget record is written before the tail, as the host writes them, each through
    the store's own temporary, fsync and atomic replace. A kill at any point leaves the
    source intact and a marked store that this command completes when run again. A store
    without the marker that holds anything but the finished adoption is refused.
    """
    plan = load_plan(plan_path)
    tail = _conversation_store(plan)
    root = plan.state_root
    deletes = root / _DELETES
    source_state = source / "state"
    maximum, deletes_maximum, run_record = _voice_state_runtime(plan.runtime_target)
    _require_host_locks_free(
        source_state, _HOST_LOCKS, "adopt_source_lock_file", "adopt_source_held"
    )
    source_tail = source_state / _TAIL
    source_deletes = source_state / _DELETES
    require(not _absent(source_tail), "adopt_source_tail_missing")
    raw = _read_state_file(source_tail, maximum, "adopt_source_tail")
    # The forget record decides which tail binding may be restored; a tail never moves
    # without it.
    deletes_raw = (
        None if _absent(source_deletes)
        else _read_state_file(source_deletes, deletes_maximum, "adopt_source_deletes")
    )
    require(_absent(root) or (root.is_dir() and not _is_link(root)), "state_root_directory")
    owner = run_record.lock_run_record(tail)
    require(owner is not None, "state_root_held")
    try:
        marker = root / _ADOPTING
        tail_sha256 = hashlib.sha256(raw).hexdigest()
        deletes_sha256 = None if deletes_raw is None else hashlib.sha256(deletes_raw).hexdigest()

        def holds(path: Path, data: bytes | None, maximum_bytes: int) -> bool:
            if data is None or _absent(path):
                return data is None and _absent(path)
            return _read_state_file(path, maximum_bytes, "state_root_not_empty") == data

        adopted = holds(tail, raw, maximum) and holds(deletes, deletes_raw, deletes_maximum)
        if _absent(marker):
            # Nothing here is this command's. A host leaves a forget record without a tail
            # when it is killed between its two writes, and completes it itself; that is a
            # store in use, like any tail. Only an empty store may be filled, and one that
            # already holds exactly the finished adoption is left as it is.
            require(adopted or (_absent(tail) and _absent(deletes)), "state_root_not_empty")
            if not adopted:
                run_record.write_run_record(marker, _ADOPTING_RECORD)
        # From the marker's first write to its removal the store is this command's alone:
        # serve refuses it, so no host has opened it since it was empty. Whatever an
        # earlier attempt left, from this source or another, may therefore be replaced.
        for path in (tail, deletes, marker):
            run_record.remove_orphaned_temporaries(path)
        if not adopted:
            if not holds(tail, raw, maximum):
                # A tail never stands beside a forget record that is not its own.
                tail.unlink(missing_ok=True)
            if deletes_raw is None:
                deletes.unlink(missing_ok=True)
            elif not holds(deletes, deletes_raw, deletes_maximum):
                run_record.write_run_record(deletes, deletes_raw)
            if _absent(tail):
                run_record.write_run_record(tail, raw)
        require(
            digest(tail) == tail_sha256
            and (_absent(deletes) if deletes_raw is None else digest(deletes) == deletes_sha256),
            "state_root_copy",
        )
        # A source that changed underneath was not a stopped run.
        require(
            digest(source_tail) == tail_sha256
            and (
                _absent(source_deletes) if deletes_raw is None
                else digest(source_deletes) == deletes_sha256
            ),
            "adopt_source_changed",
        )
        marker.unlink(missing_ok=True)
    finally:
        run_record.unlock_run_record(owner)
    return {
        "category": "state_adopted",
        "already_adopted": adopted,
        # This is printed. A digest or a length is derived from the conversation: it would
        # tie two outputs to the same one, and a short tail makes its digest guessable.
        "deletes_carried": deletes_raw is not None,
    }


def verify_normal_stop(previous: Path, plan: PreviewPlanV1) -> dict[str, Any]:
    result_path = previous / "result-receipt.private.json"
    result = _read_json_file(result_path)
    previous_dev = _previous_dev_readiness(
        result.get("readiness_policy", "kernel_listeners"), plan, "previous_normal_stop"
    )
    if previous_dev:
        require(
            result.get("listener_ownership") == "unavailable"
            and result.get("remaining_owned_listeners") is None
            and result.get("protected_listeners_unchanged") is None
            and type(result.get("remaining_accepting_endpoints")) is int
            and result["remaining_accepting_endpoints"] == 0
            and (result.get("protected_endpoints_unchanged") is None
                 or type(result["protected_endpoints_unchanged"]) is bool),
            "previous_normal_stop",
        )
    else:
        require(
            result.get("listener_ownership", "verified") == "verified"
            and type(result.get("remaining_owned_listeners")) is int
            and result["remaining_owned_listeners"] == 0
            and type(result.get("protected_listeners_unchanged")) is bool,
            "previous_normal_stop",
        )
    require(
        result.get("category") == "stopped"
        and result.get("cleanup_settled") is True
        and result.get("cleanup_failed") is False
        and type(result.get("owned_survivor_count")) is int
        and result["owned_survivor_count"] == 0,
        "previous_normal_stop",
    )
    previous_ports = result.get("ports")
    if "ports" not in result:
        # The existing persistent supervisor records these same four ports flat.
        previous_ports = [result.get(key) for key in (
            "api_port", "companion_port", "livekit_port", "browser_port",
        )]
    _require_previous_quiescent(
        previous,
        plan,
        previous_ports,
        journal_may_be_absent=False,
        previous_media=result.get("livekit_media_ports"),
    )
    return {
        "category": "normal_stop_verified",
        "receipt_sha256": digest(result_path),
        "processes_absent": True,
        "listeners_absent": None if _dev_readiness(plan) else True,
        "listener_ownership": "unavailable" if _dev_readiness(plan) else "verified",
        "endpoints_not_accepting": True if _dev_readiness(plan) else None,
        "work_journal_empty": True,
        "protected_listeners_unchanged": (
            None if _dev_readiness(plan) else result["protected_listeners_unchanged"]
        ),
        "state_temporaries": _state_temporaries(previous),
    }


def _absent(path: Path) -> bool:
    """Only a missing entry is absent; a link, junction or directory there is present."""
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    return False


def _host_lock_held(path: Path) -> bool:
    """Try the one-byte lock ``run_record.lock_run_record`` takes, without creating or writing.

    That helper opens with O_CREAT, which would write into the previous run, so the same
    non-blocking region lock is taken here on a read-only handle, then released.
    """
    descriptor = os.open(path, os.O_RDONLY)
    try:
        if sys.platform == "win32":
            import msvcrt

            try:
                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            except OSError:
                return True
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        return False
    finally:
        os.close(descriptor)


def verify_previous_stop(previous: Path, plan: PreviewPlanV1) -> dict[str, Any]:
    receipt_path = previous / "result-receipt.private.json"
    if not _absent(receipt_path):
        return verify_normal_stop(previous, plan)
    # An owner that died abruptly never wrote its receipt. Its ports come from the plan
    # its owner launched: active binds prepared and handoff, and prepared binds the plan.
    active = _read_json_file(previous / "active.private.json")
    prepared_path = previous / "prepared.private.json"
    prepared = _read_json_file(prepared_path)
    plan_path = previous / "plan.private.json"
    require(
        active.get("version") == 1
        and active.get("category") == "ready_to_launch"
        and type(active.get("prepared_sha256")) is str
        and digest(prepared_path) == active["prepared_sha256"]
        and type(active.get("handoff_sha256")) is str
        and digest(previous / "handoff.private.json") == active["handoff_sha256"]
        and prepared.get("version") == 1
        and prepared.get("preflight") == "accepted"
        and type(prepared.get("plan_sha256")) is str
        and digest(plan_path) == prepared["plan_sha256"],
        "previous_plan_binding",
    )
    previous_plan = _read_json_file(plan_path)
    ports: Any = previous_plan.get("ports")
    output = previous_plan.get("output")
    require(
        type(output) is str
        and output == prepared.get("output")
        and Path(output).resolve() == previous.resolve()
        and type(ports) is dict,
        "previous_plan_binding",
    )
    # A clean stop reads the policy from its receipt; here the hash-bound plan is the record.
    _previous_dev_readiness(
        previous_plan.get("readiness_policy", "kernel_listeners"),
        plan,
        "previous_readiness_policy",
    )
    journal_present = _require_previous_quiescent(
        previous,
        plan,
        [ports.get(name) for name in _OWNED_PORT_KEYS],
        journal_may_be_absent=True,
        previous_media=(
            [ports[name] for name in _MEDIA_PORT_KEYS] if _MEDIA_PORT_KEYS[0] in ports else None
        ),
    )
    # An owner that settled while these checks ran must not be read as abandoned.
    require(_absent(receipt_path), "previous_receipt_appeared")
    return {
        "category": "abandoned_stop_verified",
        "receipt_sha256": None,
        "plan_sha256": prepared["plan_sha256"],
        "processes_absent": True,
        "listeners_absent": None if _dev_readiness(plan) else True,
        # Only absence was observed; there was no owner whose listeners could be verified.
        "listener_ownership": "unavailable",
        "endpoints_not_accepting": True if _dev_readiness(plan) else None,
        "work_journal_empty": True if journal_present else None,
        "work_journal_absent": not journal_present,
        "protected_listeners_unchanged": None,
        "state_temporaries": _state_temporaries(previous),
    }


def _require_previous_quiescent(
    previous: Path,
    plan: PreviewPlanV1,
    previous_ports: Any,
    *,
    journal_may_be_absent: bool,
    previous_media: Any = None,
) -> bool:
    """Both stop categories: every owned process dead, no port listening, no unsettled work."""
    require(
        type(previous_ports) is list
        and len(previous_ports) == 4
        and all(type(port) is int and 1024 <= port <= 65535 for port in previous_ports)
        and len(set(previous_ports)) == 4,
        "previous_ports_shape",
    )
    pids = _read_json_file(previous / "pids.json")
    require(
        set(pids) == {"gateway", "livekit", "host"}
        and all(type(pid) is int and pid > 0 for pid in pids.values()),
        "previous_pid_shape",
    )
    supervisor_path = previous / "supervisor.pid.private.txt"
    require(
        supervisor_path.is_file()
        and not supervisor_path.is_symlink()
        and supervisor_path.stat().st_size <= 32,
        "previous_supervisor_pid_file",
    )
    supervisor_raw = _read(supervisor_path, 32).decode("ascii").strip()
    require(supervisor_raw.isdecimal() and int(supervisor_raw) > 0, "previous_supervisor_pid")
    require(
        all(_started_at(pid) is None for pid in (*pids.values(), int(supervisor_raw))),
        "previous_process_alive",
    )
    media = _previous_media_ports(previous_media)
    all_ports = sorted(
        set(previous_ports) | set(_checked_ports(plan)) | set(media[:1])
    )
    require(not any(_endpoint_snapshot(plan, all_ports).values()), "previous_listener_alive")
    require(
        _bound_udp_count(_checked_udp_ports(plan) + media[1:]) == 0, "previous_listener_alive"
    )
    _require_host_locks_free(
        previous / "state", _HOST_LOCKS, "previous_lock_file", "previous_lock_held"
    )
    journal_path = previous / "state" / "hermes-runs-v1.json"
    if journal_may_be_absent and _absent(journal_path):
        # The host writes its run record ahead of its first Hermes POST, and otherwise only
        # when settling an existing record or closing gracefully; none has run here.
        return False
    journal = _read_json_file(journal_path)
    require(
        set(journal) == {"version", "pending", "admitted"}
        and type(journal["version"]) is int
        and journal["version"] == 1
        and type(journal["pending"]) is list
        and journal["pending"] == []
        and type(journal["admitted"]) is list
        and journal["admitted"] == [],
        "previous_work_unsettled",
    )
    return True


def _copy_tree(source: Path, target: Path) -> tuple[int, int]:
    files = _safe_profile_inventory(source)
    require(not target.exists(), "profile_copy_collision")
    target.mkdir(parents=False)
    directories = sorted(
        (item for item in source.rglob("*") if item.is_dir()),
        key=lambda item: len(item.relative_to(source).parts),
    )
    for item in directories:
        (target / item.relative_to(source)).mkdir(parents=False)
    copied = 0
    total = 0
    for source_file in files:
        relative = source_file.relative_to(source)
        out = target / relative
        _copy_bounded_file(source_file, out, _MAX_PROFILE_BYTES)
        copied += 1
        total += out.stat().st_size
        require(copied <= _MAX_PROFILE_FILES and total <= _MAX_PROFILE_BYTES, "profile_copy_bound")
        require(digest(source_file) == digest(out), "profile_copy_hash")
    return copied, total


def _copy_profile_supplement(plan: PreviewPlanV1, prepared: dict[str, Any]) -> dict[str, Any]:
    home = Path(prepared["profile"])
    expected_config = prepared.get("config_sha256")
    expected_source_config = prepared.get("source_config_sha256")
    require(
        type(expected_config) is str
        and _HEX64.fullmatch(expected_config)
        and digest(home / "config.yaml") == expected_config,
        "prepared_config_drift",
    )
    require(
        type(expected_source_config) is str and _HEX64.fullmatch(expected_source_config),
        "source_config_binding",
    )
    expected_speech_receipt = prepared.get("speech_asset_receipt_sha256")
    require(
        type(expected_speech_receipt) is str
        and _HEX64.fullmatch(expected_speech_receipt)
        and digest(plan.speech_assets["receipt"]) == expected_speech_receipt,
        "prepared_speech_asset_receipt_drift",
    )
    if plan.policy_mode == "lookup":
        plugin = home / "plugins" / _PLUGIN
        expected_plugins = prepared.get("plugin_files_sha256")
        require(
            type(expected_plugins) is dict
            and expected_plugins
            and {path.name: digest(path) for path in plugin.iterdir() if path.is_file()}
            == expected_plugins,
            "prepared_policy_drift",
        )
    else:
        expected_plugins = {}

    source = plan.profile_source
    _safe_profile_inventory(source)
    allowed = {"config.yaml", ".env", "SOUL.md", "skills", "hooks", "plugins"}
    require(all(item.name in allowed for item in source.iterdir()), "profile_entry_not_allowed")
    counts = {"files": 0, "bytes": 0}

    def copy_file(source_file: Path, destination: Path, maximum: int) -> None:
        digest_source = _copy_bounded_file(source_file, destination, maximum)
        require(digest(destination) == digest_source, "profile_copy_hash")
        counts["files"] += 1
        counts["bytes"] += destination.stat().st_size

    for item in source.iterdir():
        if item.name == "config.yaml":
            require(digest(item) == expected_source_config, "profile_config_changed")
            continue
        if item.name == "plugins":
            require(item.is_dir() and not item.is_symlink(), "profile_plugins_shape")
            (home / "plugins").mkdir(exist_ok=True)
            for plugin_item in item.iterdir():
                if plugin_item.name == _PLUGIN:
                    continue
                destination = home / "plugins" / plugin_item.name
                if plugin_item.is_dir():
                    copied, total = _copy_tree(plugin_item, destination)
                    counts["files"] += copied
                    counts["bytes"] += total
                elif plugin_item.is_file():
                    copy_file(plugin_item, destination, _MAX_PROFILE_BYTES)
                else:
                    raise ValueError("profile_plugin_entry")
            continue
        destination = home / item.name
        if item.name == ".env":
            require(item.is_file() and item.stat().st_size <= 1024**2, "profile_auth_file")
            copy_file(item, destination, 1024**2)
        elif item.name == "SOUL.md":
            require(item.is_file(), "profile_soul_file")
            copy_file(item, destination, 2_000_000)
        else:
            require(item.is_dir(), "profile_tree_shape")
            copied, total = _copy_tree(item, destination)
            counts["files"] += copied
            counts["bytes"] += total

    require(any(item.name == ".env" for item in source.iterdir()), "profile_auth_missing")
    require(
        counts["files"] <= _MAX_PROFILE_FILES and counts["bytes"] <= _MAX_PROFILE_BYTES,
        "profile_copy_bound",
    )
    require(digest(home / "config.yaml") == expected_config, "profile_config_copy")
    if plan.policy_mode == "lookup":
        require(
            {path.name: digest(path) for path in plugin.iterdir() if path.is_file()}
            == expected_plugins,
            "profile_policy_copy",
        )
    verify_profile(plan, home)
    verify_speech_assets(plan, home)
    return {
        "config_sha256": expected_config,
        "plugin_files_sha256": expected_plugins,
        "copied_file_count": counts["files"],
        "copied_bytes": counts["bytes"],
        "auth_copied_opaque": True,
    }


def finalize(prepared_path: Path, previous: Path | None = None) -> dict[str, Any]:
    """Complete the staged profile and bind the launch. It carries no conversation state.

    The conversation lives in the plan's state root, which the host acquires by its lock
    when it starts, so a first run needs no predecessor. ``previous`` only adds evidence:
    when given, that run must have stopped, and the handoff records what was verified.
    """
    prepared = _read_json_file(prepared_path)
    require(
        prepared.get("version") == 1
        and prepared.get("preflight") == "accepted"
        and prepared.get("profile_complete") is False,
        "prepared_receipt_state",
    )
    output = Path(prepared.get("output", ""))
    require(
        prepared_path.resolve() == (output / "prepared.private.json").resolve(),
        "prepared_receipt_path",
    )
    plan_path = output / "plan.private.json"
    require(digest(plan_path) == prepared.get("plan_sha256"), "prepared_plan_drift")
    plan = load_plan(plan_path)
    stop = None if previous is None else verify_previous_stop(previous, plan)
    # A run of an earlier version kept the conversation in its own directory. Starting on
    # an empty store would begin a new one, and adoption only fills an empty store.
    require(
        previous is None
        or _absent(previous / "state" / _TAIL)
        or not _absent(plan.state_root / _TAIL),
        "previous_conversation_not_adopted",
    )
    supplemental = _copy_profile_supplement(plan, prepared)
    handoff = {
        "version": 1,
        "category": (
            "no_previous_handoff"
            if stop is None
            else "abandoned_stop_handoff_verified"
            if stop["category"] == "abandoned_stop_verified"
            else "normal_stop_handoff_verified"
        ),
        "previous_stop": stop,
        "profile": supplemental,
    }
    handoff_path = output / "handoff.private.json"
    with handoff_path.open("x", encoding="utf-8") as stream:
        json.dump(handoff, stream, sort_keys=True, separators=(",", ":"))
    active = {
        "version": 1,
        "category": "ready_to_launch",
        "prepared_sha256": digest(prepared_path),
        "handoff_sha256": digest(handoff_path),
        "profile_complete": True,
        "launch_authorized": False,
    }
    active_path = output / "active.private.json"
    with active_path.open("x", encoding="utf-8") as stream:
        json.dump(active, stream, sort_keys=True, separators=(",", ":"))
    return {
        "category": "ready_to_launch",
        "profile_complete": True,
        "launch_authorized": False,
        "output": str(output),
    }


def _active_plan(active_path: Path) -> tuple[PreviewPlanV1, dict[str, Any], Path]:
    active = _read_json_file(active_path)
    require(
        active.get("version") == 1
        and active.get("category") == "ready_to_launch"
        and active.get("profile_complete") is True
        and active.get("launch_authorized") is False,
        "active_receipt_state",
    )
    output = active_path.resolve().parent
    prepared_path = output / "prepared.private.json"
    handoff_path = output / "handoff.private.json"
    require(
        digest(prepared_path) == active.get("prepared_sha256")
        and digest(handoff_path) == active.get("handoff_sha256"),
        "active_receipt_binding",
    )
    prepared = _read_json_file(prepared_path)
    require(
        prepared.get("profile_complete") is False and prepared.get("preflight") == "accepted",
        "prepared_receipt_state",
    )
    plan_path = output / "plan.private.json"
    require(digest(plan_path) == prepared.get("plan_sha256"), "active_plan_binding")
    plan = load_plan(plan_path)
    profile = Path(prepared.get("profile", ""))
    require(
        profile.resolve() == (output / "input" / "home").resolve()
        and plan.output.resolve() == output,
        "active_path_binding",
    )
    require(
        prepared.get("speech_asset_receipt_sha256") == digest(plan.speech_assets["receipt"]),
        "active_speech_asset_receipt_binding",
    )
    return plan, prepared, profile


def _write_new(path: Path, value: Mapping[str, Any]) -> None:
    encoded = json.dumps(dict(value), sort_keys=True, separators=(",", ":")).encode("utf-8")
    require(
        len(encoded) <= _JSON_LIMIT and not path.exists() and not path.is_symlink(),
        "output_receipt_refused",
    )
    fd, temporary_name = tempfile.mkstemp(prefix=".receipt-", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        # Publish a complete inode without replacing a receipt another writer owns.
        try:
            os.link(temporary, path)
        except FileExistsError:
            raise PreviewRefusal("output_receipt_refused") from None
    finally:
        temporary.unlink(missing_ok=True)


def _runtime_modules(plan: PreviewPlanV1) -> tuple[Any, Any]:
    runtime_target = plan.runtime_target.resolve(strict=True)
    sys.path.insert(0, str(runtime_target))
    sys.path.insert(1, str(plan.hermes_source))
    try:
        realtime = importlib.import_module("hermes_realtime")
        host = importlib.import_module("hermes_realtime.host_launcher")
        expected = plan.runtime_target / "hermes_realtime" / "__init__.py"
        require(Path(realtime.__file__).resolve() == expected.resolve(), "runtime_import_origin")
        return realtime, host
    except BaseException:
        with contextlib.suppress(ValueError):
            sys.path.remove(str(runtime_target))
            sys.path.remove(str(plan.hermes_source))
        raise


def _gateway_child(active_path: Path) -> int:
    plan, _, profile = _active_plan(active_path)
    _runtime_modules(plan)
    sys.path[:0] = [str(plan.hermes_source), str(plan.runtime_target)]
    cli = importlib.import_module("hermes_cli.main")
    expected_prefix = plan.hermes_source.resolve()
    require(
        Path(cli.__file__).resolve().is_relative_to(expected_prefix), "hermes_cli_import_origin"
    )
    sys.argv = ["hermes", "gateway", "run"]
    result = cli.main()
    return result if type(result) is int else 0


def _livekit_command(
    executable: Path, port: int, *, rtc_ports: tuple[int, int] | None = None
) -> list[str]:
    from scripts import local_livekit

    if rtc_ports is None:
        return local_livekit.server_command(executable) + ["--port", str(port)]
    return local_livekit.server_command(executable, port=port, rtc_ports=rtc_ports)


def _emit_host_failure(facts: dict[str, str], error: BaseException) -> None:
    stream = sys.stderr
    if stream is not None:
        try:
            print("[voice-preview-host-failure] " + json.dumps({
                "version": 1, "stage": facts["stage"],
                "failure_kind": _failure_status(error)["failure_kind"],
            }, separators=(",", ":")), file=stream, flush=True)
        except Exception:
            if sys.stderr is stream:
                sys.stderr = None


async def _host_child(active_path: Path) -> int:
    facts = {"stage": "configuration"}
    failure: BaseException | None = None
    try:
        return await _run_host_child(active_path, facts)
    except BaseException as error:
        failure = error
        raise
    finally:
        if failure is not None:
            _emit_host_failure(facts, failure)


async def _run_host_child(active_path: Path, facts: dict[str, str]) -> int:
    plan, _, profile = _active_plan(active_path)
    _, host = _runtime_modules(plan)
    env_file = profile / ".env"
    bearer = host._load_api_bearer(env_file)
    companion = host._load_voice_companion(env_file, os.environ)
    if companion is not None:
        require(companion.port == plan.ports["companion"], "companion_port_binding")
    options = dict(plan.host_options)
    parameters = inspect.signature(host.build_local_host_launcher).parameters
    if plan.policy_mode == "native":
        require("hermes_discover_tools" in parameters, "native_discovery_unavailable")
        discover = True
        lookup_policy = None
    else:
        discover = False
        lookup_policy = _POLICY
    kwargs: dict[str, Any] = {
        "hermes_api_bearer": bearer,
        "hermes_api_url": f"http://127.0.0.1:{plan.ports['api']}",
        "hermes_model_source": "gateway",
        "hermes_lookup_policy": lookup_policy,
        "livekit_url": f"ws://127.0.0.1:{plan.ports['livekit']}",
        "room_name": "hermes-preview-" + hashlib.sha256(str(active_path).encode()).hexdigest()[:16],
        "worker_identity": "worker_preview_"
        + hashlib.sha256(str(active_path).encode()).hexdigest()[:16],
        "browser_host": "127.0.0.1",
        "browser_port": plan.ports["host"],
        "inference_provider": "codex",
        "codex_model": plan.models["foreground"],
        "codex_effort": plan.models["foreground_effort"],
        "codex_executable": str(plan.executables["codex"]),
        "stt_provider": plan.speech["stt_provider"],
        "moonshine_model_tier": plan.speech["stt_tier"],
        "tts_provider": plan.speech["tts_provider"],
        "kokoro_voice": plan.speech["tts_voice"],
        "kokoro_intra_op_threads": plan.speech["tts_threads"],
        "kokoro_stream_chunk_chars": plan.speech["tts_chunk_chars"],
        "allow_unsandboxed_tasks": options["allow_unsandboxed_tasks"],
        "natural_work_tools": options["natural_work_tools"],
        "task_start_policy": options["task_start_policy"],
        "conversation_profile": options["conversation_profile"],
        "loopback_authorizer": host.LoopbackPeerAuthorizer(),
        "hermes_run_record": plan.output / "state" / "hermes-runs-v1.json",
        # The conversation is the state root's, acquired by its lock. This run owns only
        # its own run record: a task never outlives the run that started it, so no later
        # run may find one here to settle, although both are served from one Hermes home.
        "voice_tail": _conversation_store(plan),
        "voice_companion": companion,
    }
    if plan.policy_mode == "native":
        config = _profile_config(_read(profile / "config.yaml", _JSON_LIMIT))
        contract = native_web_evidence_contract(config)
        if contract is not None:
            require("hermes_web_evidence_contract" in parameters, "native_web_evidence_unavailable")
            kwargs["hermes_web_evidence_contract"] = contract
    if "hermes_discover_tools" in parameters:
        kwargs["hermes_discover_tools"] = discover
    mcp_config = _bound_kokoro_mcp_config(plan)
    if mcp_config is not None:
        require("kokoro_mcp_config" in parameters, "kokoro_mcp_host_unavailable")
        kwargs["kokoro_mcp_config"] = mcp_config
    _verify_host_pronunciations(plan, host)
    if plan.speech.get("pronunciations"):
        kwargs["kokoro_pronunciations"] = dict(plan.speech["pronunciations"])
    facts["stage"] = "host_construction"
    launcher = host.build_local_host_launcher(**kwargs)
    ready = plan.output / "host-ready.private.json"
    try:
        facts["stage"] = "host_start"
        await launcher.start()
        _write_new(ready, {"version": 1, "ready": True, "pid": os.getpid()})
        facts["stage"] = "serving"
        while not (plan.output / "host.stop").exists():
            await asyncio.sleep(_STOP_POLL_SECONDS)
    finally:
        try:
            await launcher.close()
        except BaseException:
            facts["stage"] = "host_close"
            raise
    return 0


def _base_environment() -> dict[str, str]:
    names = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PROGRAMFILES")
    return {name: os.environ[name] for name in names if os.environ.get(name)}


def _gateway_environment(profile: Path, api_port: int) -> dict[str, str]:
    env = _base_environment()
    env.update(
        {
            "HOME": str(profile),
            "USERPROFILE": str(profile),
            "APPDATA": str(profile),
            "LOCALAPPDATA": str(profile),
            "HERMES_HOME": str(profile),
            "CODEX_HOME": str(profile),
            "API_SERVER_HOST": "127.0.0.1",
            "API_SERVER_PORT": str(api_port),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "HERMES_DISABLE_LAZY_INSTALLS": "1",
        }
    )
    return env


def _host_environment(plan: PreviewPlanV1, profile: Path) -> dict[str, str]:
    _, host = _runtime_modules(plan)
    from hermes_realtime.providers.codex_app_server import _subscription_environment

    env = _subscription_environment(os.environ)
    env.update(_base_environment())
    env.update(
        {
            "HERMES_HOME": str(profile),
            "HOME": str(profile),
            "USERPROFILE": str(profile),
            "MOONSHINE_VOICE_CACHE": str(profile / ".cache" / "moonshine"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "HERMES_DISABLE_LAZY_INSTALLS": "1",
        }
    )
    original_home = os.environ.get("USERPROFILE") or os.environ.get("HOME")
    if "CODEX_HOME" not in env and original_home is not None:
        env["CODEX_HOME"] = str(Path(original_home) / ".codex")
    return env


def _gateway_manifest(plan: PreviewPlanV1) -> Path:
    path = plan.output / "gateway-manifest.private.json"
    require(not path.exists(), "gateway_manifest_exists")
    records = list(plan.runtime_target.glob("*.dist-info/RECORD"))
    require(len(records) == 1, "runtime_record_set")
    payload = {
        "objective": "Interactive voice preview",
        "hermes_source": str(plan.hermes_source),
        "hermes_python": str(plan.hermes_python),
        "runtime_target": str(plan.runtime_target),
        "packageRoot": str(plan.runtime_target / "hermes_realtime"),
        "recordPath": str(records[0]),
        "recordSha256": plan.runtime_record_sha256,
        "baseUrl": f"http://127.0.0.1:{plan.ports['api']}",
        "api_port": plan.ports["api"],
        "companion_port": plan.ports["companion"],
    }
    _write_new(path, payload)
    return path


def launch_preview(active_path: Path) -> dict[str, Any]:
    """Request an independent owner; readiness remains the owner's receipt."""
    require(sys.platform == "win32", "windows_required")
    active_path = active_path.resolve()
    plan, _, _ = _active_plan(active_path)
    from scripts.preview_owner_launch import PreviewOwnerLaunchRefusal, launch_preview_owner

    try:
        launch_preview_owner(
            interpreter=plan.executables["host_python"], active=active_path, output=plan.output
        )
    except PreviewOwnerLaunchRefusal as error:
        raise PreviewRefusal(error.category) from None
    return {"category": "launch_requested", "launch_authorized": True, "ready": False}


# How often one owner run replaces a host that ended itself. A fixed count, never refilled
# by time: a refill would need a stored judgement that the host had "served well".
_HOST_RESTART_BUDGET = 3
_HOST_RESTART_SETTLE_SECONDS = 15.0


# One sample is a snapshot of every process on the machine: about 26 ms with some 900
# processes where this was measured. Taken at every half-second poll that would be about
# five percent of one core beside realtime speech; at this cadence it is about half a
# percent. The set of processes below a host changes rarely.
_HOST_TREE_SAMPLE_SECONDS = 5.0
# A host runs a handful of processes below it. More than this is not a tree this owner
# will end on its own judgement, so the restart is refused instead.
_HOST_TREE_LIMIT = 64


class _HostTree:
    """What runs below one host, remembered only so that it can be ended after the host.

    Sampled on its own slow cadence while the host lives, and once more when it has exited:
    its direct children still name it as their parent then, so a child started after the
    last sample is found too. What is not found is a process whose own parent ended before
    any sample saw it. The host port and the two host locks are the backstop for that.

    A process seen earlier is kept only while it is still that same running process. One
    that ended is forgotten. One whose parent ended stays, because it can no longer be
    reached from the host and is exactly what must not be left behind.
    """

    def __init__(self) -> None:
        self.seen: dict[int, int] = {}
        self.unbounded = False
        self.unobservable = False
        self._due = 0.0

    def sample(self, host_pid: int, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now < self._due:
            return
        self._due = now + _HOST_TREE_SAMPLE_SECONDS
        from scripts import rehearse_desktop_mvp as owner

        table = owner.process_table()
        below: set[int] = set()
        frontier = {host_pid}
        while frontier:
            frontier = {
                pid for pid, (parent, _) in table.items() if parent in frontier
            } - below - {host_pid}
            below |= frontier
        # A process that cannot be observed is not known to be gone. It is never recorded
        # as a new identity and never forgotten, and the sample says it was incomplete.
        merged: dict[int, int] = {}
        unobservable = False
        for pid in below:
            try:
                started = owner.started_at(pid)
            except owner.ProcessUnobservable:
                unobservable = True
                continue
            if started is not None:
                merged[pid] = started
        for pid, when in self.seen.items():
            if pid in merged or pid not in table:
                continue
            try:
                same = owner.started_at(pid) == when
            except owner.ProcessUnobservable:
                same = unobservable = True
            # Reached only for one that is no longer below the host, or cannot be observed.
            if same:
                merged[pid] = when
        self.unobservable = unobservable
        if len(merged) > _HOST_TREE_LIMIT:
            self.unbounded = True
            return
        self.seen = merged


def _settle_exited_host(
    plan: PreviewPlanV1, left_running: Mapping[int, int], members: Any
) -> None:
    """Refuse a successor until nothing of the exited host remains.

    A host that ended itself ran none of its close paths, so its children outlive it. Only
    processes that were seen below it, are still that same process and are inside this
    owner's Job are ended, by process ID and never by name. Then its port must be quiet
    and both of its locks free: the lock, not a process ID, says the store can be opened.
    """
    from scripts import rehearse_desktop_mvp as owner

    def remaining() -> list[int]:
        owned = members()
        found = []
        for pid, started in sorted(left_running.items()):
            if pid not in owned:
                continue
            try:
                same = owner.started_at(pid) == started
            except owner.ProcessUnobservable:
                # Not known to be gone: a successor must not start beside it.
                raise PreviewRefusal("host_restart_process_unobservable") from None
            if same:
                found.append(pid)
        return found

    deadline = time.monotonic() + _HOST_RESTART_SETTLE_SECONDS
    for pid in remaining():
        owner._kill_tree(pid)
    while remaining():
        require(time.monotonic() < deadline, "host_restart_survivors")
        time.sleep(_STOP_POLL_SECONDS)
    while any(_endpoint_snapshot(plan, [plan.ports["host"]]).values()):
        require(time.monotonic() < deadline, "host_restart_port_held")
        time.sleep(_STOP_POLL_SECONDS)
    _require_host_locks_free(
        plan.state_root, (_TAIL + ".lock",), "state_root_lock_file", "host_restart_store_held"
    )
    _require_host_locks_free(
        plan.output / "state", ("hermes-runs-v1.json.lock",),
        "previous_lock_file", "host_restart_record_held",
    )


def _supervise_owned_children(
    *,
    stop_requested: Any,
    roots: Any,
    restart_host: Any,
    reserved_status: int | None,
    restarts: list[str],
    budget: int = _HOST_RESTART_BUDGET,
) -> None:
    """Watch the owned roots until a stop is requested.

    Any root exiting ends the run, as before, with one exception: a host that exited with
    the reserved status ended itself after a host-wide fault and saved the conversation
    first. It is replaced in place, against the same run directory, gateway and LiveKit,
    so its successor settles the same run record and tells the user what was stopped.
    Each replacement leaves one line, whatever its outcome, and the budget is final.
    """
    tree = _HostTree()
    while not stop_requested():
        current = roots()
        exited = {name for name, process in current.items() if process.poll() is not None}
        if not exited:
            host = current.get("host")
            if host is not None and reserved_status is not None:
                tree.sample(host.pid)
            time.sleep(_STOP_POLL_SECONDS)
            continue
        status = current["host"].poll() if exited == {"host"} else None
        require(
            reserved_status is not None and type(status) is int and status == reserved_status,
            "owned_child_exited",
        )
        outcome = "refused"
        try:
            if len(restarts) >= budget:
                outcome = "budget_spent"
                raise PreviewRefusal("host_restart_budget_spent")
            tree.sample(current["host"].pid, force=True)
            require(not tree.unbounded, "host_restart_tree_unbounded")
            require(not tree.unobservable, "host_restart_process_unobservable")
            restart_host(tree.seen)
            tree = _HostTree()
            outcome = "restarted"
            restarts.append(outcome)
        finally:
            emit({
                "category": "host_restart",
                "outcome": outcome,
                "restarts": len(restarts),
                "remaining": budget - len(restarts),
            })


def serve(active_path: Path) -> int:
    require(sys.platform == "win32", "windows_required")
    plan, prepared, profile = _active_plan(active_path)
    preflight(plan, profile)
    output = plan.output
    for name in (
        "stop.request",
        "host.stop",
        "ready-receipt.private.json",
        "result-receipt.private.json",
        "pids.json",
        "supervisor.pid.private.txt",
        "gateway-witness.private.json",
    ):
        require(not (output / name).exists(), "run_artifact_exists")
    _require_state_root_available(plan)
    ports = _owned_ports(plan)
    from scripts.lookup_backend_task import request_json

    require(
        not any(_endpoint_snapshot(plan, _checked_ports(plan)).values()), "selected_port_occupied"
    )
    require(_bound_udp_count(_checked_udp_ports(plan)) == 0, "selected_port_occupied")
    try:
        protected_before = _endpoint_snapshot(plan, plan.ports["protected"])
    except BaseException:
        protected_before = None
    # Never closed here: it is given back when this process ends, and the keeper has its own.
    home_lock = _lock_archive_home(plan)
    with (output / "supervisor.pid.private.txt").open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()) + "\n")
    from scripts import local_livekit
    from scripts.lookup_backend_logs import CappedProcesses
    from scripts.rehearse_desktop_mvp import Containment, Processes

    containment = None
    owned = None
    processes = None
    result: dict[str, Any] = {
        "category": "starting", "ready": False, "readiness_policy": plan.readiness_policy,
        "listener_ownership": "unavailable" if _dev_readiness(plan) else "not_established",
    }
    startup_error: str | None = None
    startup_kind: str | None = None
    host_restarts: list[str] = []
    gateway_manifest = None
    try:
        from scripts.preview_owner_launch import (
            PreviewOwnerLaunchRefusal,
            assert_independent_owner,
        )

        try:
            assert_independent_owner(interpreter=plan.executables["host_python"])
        except PreviewOwnerLaunchRefusal as error:
            raise PreviewRefusal(error.category) from None
        keeper = _start_home_keeper()
        containment = Containment()
        _keep_home_locked(keeper, containment, home_lock)
        gateway_home = _prepare_archive_home(plan, profile, prepared["config_sha256"])
        owned = Processes(output)
        processes = CappedProcesses(owned, output)
        if plan.policy_mode == "lookup":
            gateway_manifest = _gateway_manifest(plan)
            gateway_command = [
                str(plan.hermes_python),
                "-I",
                "-B",
                str(ROOT / "scripts" / "lookup_backend_gateway.py"),
                str(gateway_manifest),
                "--transport-profile",
                "interactive",
            ]
        else:
            gateway_command = [
                str(plan.hermes_python),
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "gateway-child",
                "--active",
                str(active_path),
            ]
        if processes is None:
            raise ValueError("process_owner_unavailable")
        gateway_process = processes.spawn(
            "gateway",
            gateway_command,
            env=_gateway_environment(gateway_home, plan.ports["api"]),
            cwd=plan.hermes_source,
            log=Path(os.devnull),
        )
        livekit_path = local_livekit.verified_server()
        require(
            livekit_path.resolve() == plan.executables["livekit"].resolve(), "livekit_path_binding"
        )
        livekit_env = _base_environment() | {"LIVEKIT_KEYS": local_livekit.DEVELOPMENT_KEYS}
        livekit_process = processes.spawn(
            "livekit",
            _planned_livekit_command(plan, livekit_path),
            env=livekit_env,
            cwd=livekit_path.parent,
            log=Path(os.devnull),
        )
        host_command = [
            str(plan.executables["host_python"]),
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            "host-child",
            "--active",
            str(active_path),
        ]
        base_url = f"http://127.0.0.1:{plan.ports['api']}"
        token = None
        _, host_module = _runtime_modules(plan)
        token = host_module._load_api_bearer(profile / ".env")
        deadline = time.monotonic() + 900
        gateway_ready = False
        while time.monotonic() < deadline:
            require(not (output / "stop.request").exists(), "stop_requested_during_start")
            require(
                all(processes.roots[name].poll() is None for name in ("gateway", "livekit")),
                "child_exited_during_start",
            )
            if _dev_readiness(plan):
                if all(_endpoint_snapshot(plan, [plan.ports[name] for name in
                                                ("api", "companion", "livekit")]).values()):
                    from urllib.error import HTTPError

                    from scripts.preview_readiness import require_gateway_health_owner

                    members = containment.members()
                    require(livekit_process.pid in members, "livekit_process_owner")
                    try:
                        health = request_json(base_url + "/health/detailed", token, timeout=3)
                    except HTTPError as error:
                        if error.code not in {502, 503, 504}:
                            raise PreviewRefusal("gateway_health_refused") from None
                    except ValueError:
                        raise PreviewRefusal("gateway_health_invalid") from None
                    except (OSError, TimeoutError):
                        pass
                    else:
                        require_gateway_health_owner(
                            health, root_pid=gateway_process.pid, members=members,
                        )
                        gateway_ready = True
                        break
            else:
                api_rows = _listener_rows(plan.ports["api"])
                companion_rows = _listener_rows(plan.ports["companion"])
                livekit_rows = _listener_rows(plan.ports["livekit"])
                if api_rows and companion_rows and livekit_rows:
                    members = containment.members()
                    from scripts.lookup_backend_task import require_owned_listeners

                    gateway_rows = api_rows + companion_rows
                    require_owned_listeners(gateway_rows, members)
                    gateway_pid = _require_owned_endpoint_rows(
                        gateway_rows, gateway_process.pid, members, 2,
                        role_pids=_owned_role_members(gateway_process.pid, members),
                    )
                    _require_owned_endpoint_rows(livekit_rows, livekit_process.pid, members, 1)
                    try:
                        health = request_json(base_url + "/health/detailed", token, timeout=3)
                    except (OSError, ValueError, TimeoutError):
                        pass
                    else:
                        _require_gateway_health_owner(health, gateway_pid, members)
                        gateway_ready = True
                        break
            time.sleep(_STOP_POLL_SECONDS)
        require(gateway_ready, "gateway_start_timeout")
        host_ready_path = output / "host-ready.private.json"

        def await_host(host_process: Any) -> None:
            """Establish one host incarnation's readiness, the same way for each."""
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline and not host_ready_path.exists():
                require(not (output / "stop.request").exists(), "stop_requested_during_start")
                require(processes.roots["host"].poll() is None, "host_exited_during_start")
                time.sleep(_STOP_POLL_SECONDS)
            require(host_ready_path.is_file(), "host_start_timeout")
            members = containment.members()
            host_ready = _read_json_file(host_ready_path)
            if _dev_readiness(plan):
                from scripts.preview_readiness import require_host_readiness

                require(livekit_process.poll() is None and livekit_process.pid in members,
                        "livekit_process_owner")
                require_host_readiness(host_ready, root_pid=host_process.pid, members=members)
                _require_host_http_ready(plan.ports["host"])
            else:
                host_pid = _require_owned_endpoint_rows(
                    _listener_rows(plan.ports["host"]), host_process.pid, members, 1,
                    role_pids=_owned_role_members(host_process.pid, members),
                )
                require(
                    host_ready == {"version": 1, "ready": True, "pid": host_pid},
                    "host_ready_receipt",
                )

        def restart_host(left_running: Mapping[int, int]) -> None:
            """Replace a host that ended itself, once nothing of it remains."""
            _settle_exited_host(plan, left_running, containment.members)
            # The exited host wrote this for itself; its successor writes its own.
            host_ready_path.unlink()
            await_host(processes.respawn(
                "host",
                host_command,
                env=_host_environment(plan, profile),
                cwd=plan.hermes_source,
                log=Path(os.devnull),
            ))

        await_host(processes.spawn(
            "host",
            host_command,
            env=_host_environment(plan, profile),
            cwd=plan.hermes_source,
            log=Path(os.devnull),
        ))
        result.update(category="ready", ready=True, ports=ports,
                      listener_ownership="unavailable" if _dev_readiness(plan) else "verified")
        _write_new(output / "ready-receipt.private.json", result)
        emit({"category": "ready", "launch_authorized": True, "ports": ports})
        _supervise_owned_children(
            stop_requested=(output / "stop.request").exists,
            roots=lambda: processes.roots,
            restart_host=restart_host,
            # A runtime without the reserved status never ends itself this way.
            reserved_status=getattr(host_module, "HOST_FATAL_EXIT_STATUS", None),
            restarts=host_restarts,
        )
        startup_error = None
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt):
            startup_error = None if result.get("ready") is True else "operator_stop"
        else:
            failure = _failure_status(error)
            startup_error = failure["failure_category"]
            # The allowlisted class name only; never the exception's message.
            startup_kind = failure["failure_kind"]
        if isinstance(error, KeyboardInterrupt) and result.get("ready") is True:
            with contextlib.suppress(FileExistsError):
                (output / "stop.request").open("x").close()
        result.update(category="refused", failure_category=startup_error)
    finally:
        with contextlib.suppress(FileExistsError):
            (output / "host.stop").open("x").close()
        host_process = processes.roots.get("host") if processes is not None else None
        host_stop_timed_out = False
        host_exit_code: int | None = None
        if host_process is not None:
            try:
                host_process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                host_stop_timed_out = True
            try:
                code = host_process.poll()  # The host's own exit, read before stop_all kills.
            except Exception:
                code = None  # Diagnostic uncertainty cannot change settlement authority.
            if type(code) is int and -(2**31) <= code <= 2**32 - 1:
                host_exit_code = code
        cleanup_failed = False
        child_facts = {}
        survivors = {}
        if processes is not None and owned is not None:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    processes.stop_all(containment)
            except BaseException:
                cleanup_failed = True
            try:
                child_facts = processes.finish()
            except BaseException:
                cleanup_failed = True
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    survivors = owned.survivors(containment)
            except BaseException:
                cleanup_failed = True
                survivors = {"<unknown>": 1}
        survivor_count = sum(survivors.values())
        remaining: int | None
        try:
            remaining = _endpoint_count(
                plan, _endpoint_snapshot(plan, _checked_ports(plan))
            ) + _bound_udp_count(_checked_udp_ports(plan))
        except BaseException:
            cleanup_failed = True
            remaining = None if _dev_readiness(plan) else max(
                1, len(_checked_ports(plan)) + len(_checked_udp_ports(plan))
            )
        try:
            protected_after = _endpoint_snapshot(plan, plan.ports["protected"])
            protected_unchanged = (
                None if protected_before is None and _dev_readiness(plan) else
                protected_before is not None and protected_after == protected_before
            )
        except BaseException:
            protected_unchanged = None if _dev_readiness(plan) else False
        journal_path = output / "state" / "hermes-runs-v1.json"
        try:
            journal = _read_json_file(journal_path)
            journal_empty = (
                set(journal) == {"version", "pending", "admitted"}
                and type(journal["version"]) is int
                and journal["version"] == 1
                and journal["pending"] == []
                and journal["admitted"] == []
            )
        except (OSError, ValueError, json.JSONDecodeError):
            journal_empty = False
        settled = not cleanup_failed and survivor_count == 0 and remaining == 0
        stopped = (
            result.get("ready") is True and startup_error is None and settled and journal_empty
        )
        receipt = {
            "version": 1,
            "category": "stopped" if stopped else "refused",
            "cleanup_settled": settled,
            "cleanup_failed": cleanup_failed,
            "owned_survivor_count": survivor_count,
            "readiness_policy": plan.readiness_policy,
            "listener_ownership": "unavailable" if _dev_readiness(plan) else "verified",
            "remaining_owned_listeners": None if _dev_readiness(plan) else remaining,
            "protected_listeners_unchanged": None if _dev_readiness(plan) else protected_unchanged,
            "remaining_accepting_endpoints": remaining if _dev_readiness(plan) else None,
            "protected_endpoints_unchanged": protected_unchanged if _dev_readiness(plan) else None,
            "run_journal_empty": journal_empty,
            "ports": ports,
            **(
                {"livekit_media_ports": list(media_ports)}
                if (media_ports := _livekit_media_ports(plan)) is not None
                else {}
            ),
            "child_output_metadata": child_facts,
            "host_graceful_stop_timed_out": host_stop_timed_out,
            "host_exit_code": host_exit_code,
            "host_restarts": len(host_restarts),
            "failure_category": (
                None if stopped
                else startup_error if startup_error is not None
                else "host_graceful_stop_timeout" if host_stop_timed_out
                else None
            ),
            # Null unless an exception ended the run; an allowlisted class name, never a message.
            "failure_kind": None if stopped else startup_kind,
        }
        _write_new(output / "result-receipt.private.json", receipt)
        for name in (
            "gateway.private.log", "livekit.private.log", "host.private.log",
            *(f"host.restart{index}.private.log" for index in range(1, _HOST_RESTART_BUDGET + 1)),
        ):
            with contextlib.suppress(FileNotFoundError):
                (output / name).unlink()
        if stopped:
            emit({"category": "stopped", "launch_authorized": False, "ports": ports})
        else:
            emit({"category": "refused", "launch_authorized": False, "ports": ports})
    return 0 if stopped else 1


def stop_preview(output: Path, timeout: float = 180.0) -> dict[str, Any]:
    require(output.is_dir() and not output.is_symlink(), "run_directory")
    result_path = output / "result-receipt.private.json"
    if result_path.is_file():
        result = _read_json_file(result_path)
        require(
            result.get("category") == "stopped" and result.get("cleanup_settled") is True,
            "run_not_cleanly_stopped",
        )
        return {"category": "stopped", "launch_authorized": False, "ports": result.get("ports", [])}
    marker = output / "stop.request"
    require(not marker.is_symlink(), "stop_marker_link")
    if not marker.exists():
        with marker.open("x") as stream:
            stream.write("")
    else:
        require(marker.is_file() and marker.stat().st_size == 0, "stop_marker_shape")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result_path.is_file():
            result = _read_json_file(result_path)
            require(
                result.get("category") == "stopped"
                and result.get("cleanup_settled") is True
                and result.get("cleanup_failed") is False,
                "run_not_cleanly_stopped",
            )
            return {
                "category": "stopped",
                "launch_authorized": False,
                "ports": result.get("ports", []),
            }
        time.sleep(_STOP_POLL_SECONDS)
    raise TimeoutError("stop_timeout")


def _is_category_refusal(error: BaseException) -> bool:
    """Only these exact types carry a fixed category that is safe to retain verbatim."""
    from scripts.native_work_profile import NativeProfileRefusal
    from scripts.preview_readiness import PreviewReadinessRefusal

    return type(error) in (PreviewRefusal, PreviewReadinessRefusal, NativeProfileRefusal)


def _failure_status(error: BaseException) -> dict[str, str]:
    known = {
        "ValueError",
        "RuntimeError",
        "OSError",
        "TimeoutError",
        "TypeError",
        "ImportError",
        "PermissionError",
    }
    refusal = _is_category_refusal(error)
    kind = "ValueError" if refusal else type(error).__name__
    kind = kind if kind in known else "other"
    category = "preflight_failed"
    if (refusal and len(error.args) == 1
            and type(error.args[0]) is str and _LABEL.fullmatch(error.args[0])):
        category = error.args[0]
    return {"category": "refused", "failure_kind": kind, "failure_category": category}


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--plan", type=Path, required=True)
    preflight_parser = commands.add_parser("preflight")
    preflight_parser.add_argument("--plan", type=Path, required=True)
    preflight_parser.add_argument("--home", type=Path, required=True)
    receipt_parser = commands.add_parser("make-speech-receipt")
    receipt_parser.add_argument("--plan", type=Path, required=True)
    finalize_parser = commands.add_parser("finalize")
    finalize_parser.add_argument("--prepared", type=Path, required=True)
    finalize_parser.add_argument("--previous", type=Path)
    adopt_parser = commands.add_parser("adopt-state")
    adopt_parser.add_argument("--plan", type=Path, required=True)
    adopt_parser.add_argument("--source", type=Path, required=True)
    serve_parser = commands.add_parser("serve")
    serve_parser.add_argument("--active", type=Path, required=True)
    launch_parser = commands.add_parser("launch")
    launch_parser.add_argument("--active", type=Path, required=True)
    stop_parser = commands.add_parser("stop")
    stop_parser.add_argument("--output", type=Path, required=True)
    host_child_parser = commands.add_parser("host-child", help=argparse.SUPPRESS)
    host_child_parser.add_argument("--active", type=Path, required=True)
    gateway_child_parser = commands.add_parser("gateway-child", help=argparse.SUPPRESS)
    gateway_child_parser.add_argument("--active", type=Path, required=True)
    commands.add_parser("home-keeper", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.command == "preflight":
            plan = load_plan(args.plan)
            status = preflight(plan, args.home)
            emit(status)
            return 0
        if args.command == "prepare":
            result = prepare(args.plan)
            plan = load_plan(args.plan)
            emit(
                {
                    "category": result["category"],
                    "launch_authorized": False,
                    "ports": _owned_ports(plan),
                }
            )
            return 0
        if args.command == "make-speech-receipt":
            emit(make_speech_receipt(load_plan(args.plan)))
            return 0
        if args.command == "adopt-state":
            emit(adopt_state(args.plan, args.source))
            return 0
        if args.command == "finalize":
            result = finalize(args.prepared, args.previous)
            plan = load_plan(Path(result["output"]) / "plan.private.json")
            emit(
                {
                    "category": result["category"],
                    "launch_authorized": False,
                    "ports": _owned_ports(plan),
                }
            )
            return 0
        if args.command == "serve":
            return serve(args.active)
        if args.command == "launch":
            emit(launch_preview(args.active))
            return 0
        if args.command == "stop":
            emit(stop_preview(args.output))
            return 0
        if args.command == "home-keeper":
            return _home_keeper()
        if args.command == "gateway-child":
            return _gateway_child(args.active)
        if args.command == "host-child":
            return asyncio.run(_host_child(args.active))
        raise ValueError("command_unavailable")
    except BaseException as error:
        emit(_failure_status(error))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
