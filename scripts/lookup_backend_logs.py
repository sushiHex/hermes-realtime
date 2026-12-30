"""Bounded private child output; delegates all process ownership to Processes."""

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate diagnostic field")
    return value


def _foreground_failure_category(raw: bytes) -> str:
    value = json.loads(raw, object_pairs_hook=_unique_fields)
    if (
        type(value) is not dict
        or set(value) != {"version", "stage", "failure_kind", "text_phase"}
        or type(value["version"]) is not int
        or value["version"] != 1
        or type(value["stage"]) is not str
        or value["stage"] not in {"producer", "consumer"}
        or type(value["failure_kind"]) is not str
        or value["failure_kind"]
        not in {"value", "type", "runtime", "timeout", "group", "refused", "other"}
        or type(value["text_phase"]) is not str
    ):
        raise ValueError("invalid foreground diagnostic")
    phases = (
        {"before_text", "after_text"} if value["stage"] == "producer"
        else {"before_publication", "after_publication"}
    )
    if value["text_phase"] not in phases:
        raise ValueError("invalid foreground diagnostic")
    return f"foreground_{value['stage']}_{value['failure_kind']}_{value['text_phase']}"


_HOST_STAGES = {"configuration", "host_construction", "host_start", "serving", "host_close"}
# A parity test binds these to the error types preview_cutover may name.
_FAILURE_KINDS = {"ValueError", "RuntimeError", "OSError", "TimeoutError", "TypeError",
                  "ImportError", "PermissionError", "TimeoutExpired", "other"}
_MCP_CATEGORIES = {
    "cleanup_unknown", "client_binding", "closed", "configuration_invalid",
    "interpreter_binding", "launch_attempted", "load_refused", "load_unknown",
    "profile_binding", "same_thread", "source_binding", "status_unknown",
    "transport_unavailable", "unsupported_force", "unsupported_platform",
}
_CREDENTIAL_MARKERS = {
    b"[native-credential-refused] ":
        ("native_credential_", {"binding_refused", "runtime_refused"}),
    b"[presentation-credential-refused] ":
        ("presentation_credential_", {"credential", "cleanup_unknown"}),
}
# Wire contract mirrored without importing the application during launcher startup.
# A parity test binds this exactly to MODEL_OUTPUT_REFUSAL_CATEGORIES.
_CODEX_OUTPUT_REFUSALS = frozenset({
    "call_imitation", "unverified_claim", "unverified_lookup_claim", "unexpected_native_calls",
    "unadvertised", "duplicate_keys", "decision_json", "decision_schema",
    "reply_type", "reply_blank", "reply_length", "reply_unicode",
    "objective_type", "objective_blank", "objective_length", "objective_unicode",
})


_PROPOSAL_MARKERS = {
    b"[task-proposal] ": ("task_proposal_", "count", "category", frozenset({
        "binding_changed", "binding_closed", "media_changed", "stale_readback_completion",
        "readback_not_exact", "cancel_readback_not_exact", "intervening_speech",
        "intervening_input", "cancel_confirmation_not_clean", "cancel_target_ineligible",
        "stale_confirmation_input", "expired", "use_confirmation_card",
        "spoken_confirmation_not_ready", "cancel_unfrozen_confirmation", "automatic_unavailable",
        "invalid_cancel_question", "no_binding", "pending_proposal", "identity_capacity",
        "cancel_offered", "invalid_proposal", "offered", "automatic_selected", "binding_refused",
        "cancel_consumed", "automatic_consumed", "consumed", "declined",
    })),
    b"[codex-output-refusal] ": (
        "codex_output_refusal_", "version", "refusal", _CODEX_OUTPUT_REFUSALS,
    ),
    b"[codex-start-refusal] ": ("codex_start_refusal_", "version", "refusal", frozenset({
        "shape", "type", "empty", "length", "private_reference", "unavailable",
    })),
}


def _marker_category(raw: bytes, unit: str, field: str, allowed: frozenset[str]) -> str:
    value = json.loads(raw, object_pairs_hook=_unique_fields)
    if (type(value) is not dict or set(value) != {unit, field}
            or type(value[unit]) is not int or value[unit] != 1
            or type(value[field]) is not str
            or value[field] not in allowed):
        raise ValueError("invalid category diagnostic")
    return str(value[field])


def _codex_turn_route(raw: bytes) -> dict[str, Any]:
    value = json.loads(raw, object_pairs_hook=_unique_fields)
    counts = {"hostStatusRequests", "hostCancelRequests", "hostProposals",
              "textSegments", "suppressedDeltas"}
    flags = {"statusReady", "terminalObserved", "cancelled"}
    if (type(value) is not dict or set(value) != counts | flags | {"version", "selection"}
            or type(value["version"]) is not int or value["version"] != 1
            or type(value["selection"]) is not str
            or value["selection"] not in {"none", "task_status", "cancel_work", "start_work"}
            or any(type(value[key]) is not bool for key in flags)
            or any(type(value[key]) is not int or not 0 <= value[key] <= 65535
                   for key in counts)):
        raise ValueError("invalid Codex turn route diagnostic")
    return value


def _startup_failure_category(raw: bytes, host: bool) -> str:
    value = json.loads(raw, object_pairs_hook=_unique_fields)
    fields = {"version", "stage", "failure_kind"} if host else {"version", "category"}
    if (type(value) is not dict or set(value) != fields
            or type(value["version"]) is not int or value["version"] != 1):
        raise ValueError("invalid startup diagnostic")
    if host:
        if (type(value["stage"]) is not str or value["stage"] not in _HOST_STAGES
                or type(value["failure_kind"]) is not str
                or value["failure_kind"] not in _FAILURE_KINDS):
            raise ValueError("invalid host diagnostic")
        return f"{value['stage']}_{value['failure_kind']}"
    if type(value["category"]) is not str or value["category"] not in _MCP_CATEGORIES:
        raise ValueError("invalid managed speech diagnostic")
    return "kokoro_mcp_" + value["category"]


class CappedCapture:
    def __init__(self, path: Any, limit: Any = 1048576) -> None:
        self.stream = Path(path).open("xb")  # noqa: SIM115 -- retained through owned settlement.
        self.limit, self.stored, self.seen = limit, 0, 0
        self.overflow = self.read_failed = self.line_overflow = False
        self._pending = bytearray()
        self._dropping = False
        self.categories: dict[str, Any] = {}
        self.codex_turn_routes: list[dict[str, Any]] = []
        self.codex_turn_routes_dropped = 0
        self.first_bytes_ns: int | None = None
        self.last_bytes_ns: int | None = None

    def feed(self, chunk: Any) -> Any:
        now = time.monotonic_ns()
        self.first_bytes_ns = self.first_bytes_ns or now
        self.last_bytes_ns = now
        self.seen = min(self.seen + len(chunk), self.limit + 1)
        kept = chunk[: max(0, self.limit - self.stored)]
        self.overflow |= len(kept) != len(chunk)
        try:
            # The operator reads this file while the child runs, and the owner deletes
            # it at stop, so every kept byte must reach the OS before feed returns.
            self.stream.write(kept)
            self.stream.flush()
            self.stored += len(kept)
        except OSError:
            self.read_failed = True
        # Scalar observations remain useful after the raw-storage cap. Line
        # buffering and category cardinality stay bounded independently.
        for byte in chunk:
            if byte == 10:
                if not self._dropping:
                    self._line(bytes(self._pending), now)
                self._pending.clear()
                self._dropping = False
            elif not self._dropping:
                if len(self._pending) < 8192:
                    self._pending.append(byte)
                else:
                    self.line_overflow = self._dropping = True
                    self._pending.clear()

    def _line(self, raw: Any, now: Any) -> Any:
        route_prefix = b"[codex-turn-route] "
        if raw.startswith(route_prefix):
            try:
                route = _codex_turn_route(raw[len(route_prefix):])
            except (ValueError, TypeError, RecursionError):
                name = "codex_turn_route_invalid"
                item = self.categories.setdefault(name, {"count": 0, "first_ns": now,
                                                         "last_ns": now})
                item["count"] = min(1000000, item["count"] + 1)
                item["last_ns"] = now
            else:
                if len(self.codex_turn_routes) < 12:
                    self.codex_turn_routes.append(route)
                else:
                    self.codex_turn_routes_dropped = min(
                        1000000, self.codex_turn_routes_dropped + 1)
            return
        for prefix, (label, allowed) in _CREDENTIAL_MARKERS.items():
            if raw.startswith(prefix):
                name = "credential_failure_invalid"
                try:
                    value = json.loads(raw[len(prefix):], object_pairs_hook=_unique_fields)
                    if (type(value) is dict and set(value) == {"version", "category"}
                            and type(value["version"]) is int and value["version"] == 1
                            and type(value["category"]) is str and value["category"] in allowed):
                        name = label + value["category"]
                except (ValueError, TypeError, RecursionError):
                    pass
                item = self.categories.setdefault(
                    name, {"count": 0, "first_ns": now, "last_ns": now},
                )
                item["count"] = min(1000000, item["count"] + 1)
                item["last_ns"] = now
                return
        for prefix, host, invalid in (
            (b"[voice-preview-host-failure] ", True, "host_failure_invalid"),
            (b"[kokoro-mcp-refused] ", False, "kokoro_mcp_failure_invalid"),
        ):
            if raw.startswith(prefix):
                try:
                    name = _startup_failure_category(raw[len(prefix):], host)
                except (ValueError, TypeError, RecursionError):
                    name = invalid
                item = self.categories.setdefault(
                    name, {"count": 0, "first_ns": now, "last_ns": now},
                )
                item["count"] = min(1000000, item["count"] + 1)
                item["last_ns"] = now
                return
        for prefix, (label, unit, field, reasons) in _PROPOSAL_MARKERS.items():
            if not raw.startswith(prefix):
                continue
            try:
                name = label + _marker_category(raw[len(prefix):], unit, field, reasons)
            except (ValueError, TypeError, RecursionError):
                name = label + "invalid"
            item = self.categories.setdefault(name, {"count": 0, "first_ns": now, "last_ns": now})
            item["count"] = min(1000000, item["count"] + 1)
            item["last_ns"] = now
            return
        prefix = b"[foreground-failure] "
        if raw.startswith(prefix):
            try:
                name = _foreground_failure_category(raw[len(prefix):])
            except (ValueError, TypeError, RecursionError):
                name = "foreground_failure_invalid"
            item = self.categories.setdefault(name, {"count": 0, "first_ns": now, "last_ns": now})
            item["count"] = min(1000000, item["count"] + 1)
            item["last_ns"] = now
            return
        for name, pattern in (
            ("listening", rb"listening on"),
            ("load_start", rb"loading model|starting llama server|starting runner|load request"),
            ("load_ready", rb"runner started in|model loaded|load model complete"),
            ("out_of_memory", rb"out of memory|memory allocation failed"),
            ("load_failed", rb"failed to load model|error loading model"),
            ("http_chat_completed", rb"\[GIN\].*POST.*(?:/v1/chat/completions|/api/chat)"),
            ("cancelled", rb"context cancel|request cancel"),
            ("shutdown", rb"shutting down|server closed"),
        ):
            if re.search(pattern, raw, re.I):
                item = self.categories.setdefault(
                    name, {"count": 0, "first_ns": now, "last_ns": now}
                )
                item["count"] = min(1000000, item["count"] + 1)
                item["last_ns"] = now

    def finish(self) -> Any:
        if self._pending and not self._dropping:
            self._line(bytes(self._pending), self.last_bytes_ns or time.monotonic_ns())
        self._pending.clear()
        try:
            self.stream.close()
        except OSError:
            self.read_failed = True
        return {
            "limit_bytes": self.limit,
            "stored_bytes": self.stored,
            "seen_capped": self.seen,
            "overflow": self.overflow,
            "read_failed": self.read_failed,
            "line_overflow": self.line_overflow,
            "categories": self.categories,
            "first_bytes_ns": self.first_bytes_ns,
            "last_bytes_ns": self.last_bytes_ns,
            "timestamps_are_drain_observations": True,
            **({"codex_turn_routes": self.codex_turn_routes,
                "codex_turn_routes_dropped": self.codex_turn_routes_dropped}
               if self.codex_turn_routes or self.codex_turn_routes_dropped else {}),
        }


class CappedProcesses:
    """Delegate ownership to Processes; each owned child gets its own bounded pipe."""

    def __init__(self, owner: Any, directory: Any) -> None:
        self.owner = owner
        self.directory = Path(directory)
        self.captures: dict[str, Any] = {}
        self.roots = owner.roots
        self._drainers: list[Any] = []
        self._pipes: list[Any] = []
        self._exited: dict[str, Any] = {}

    def __getattr__(self, name: Any) -> Any:
        return getattr(self.owner, name)

    def spawn(self, name: Any, argv: Any, *, env: Any, cwd: Any = None, log: Any,
              inherit: Any = None) -> Any:
        """Start one owned root. It alone is given the open handle ``inherit``."""
        witness = CappedCapture(self.directory / (name + ".private.log"))
        self.captures[name] = witness
        if name in self.owner.roots:
            raise RuntimeError("owned launch already attempted")
        return self._launch(name, argv, env, cwd, witness, inherit)

    def respawn(self, name: Any, argv: Any, *, env: Any, cwd: Any = None, log: Any) -> Any:
        """Start the successor of an owned root that has exited; anything else is refused.

        The earlier launch keeps its capture under ``<name>.exited<n>`` and stays in the
        pipes this owner closes. Only the newest launch is the root of that name.
        """
        previous = self.owner.roots.get(name)
        if previous is None or previous.poll() is None:
            raise RuntimeError("owned root has not exited")
        earlier = sum(1 for key in self.captures if key.startswith(name + ".exited"))
        witness = CappedCapture(self.directory / f"{name}.restart{earlier + 1}.private.log")
        self.captures[f"{name}.exited{earlier + 1}"] = self.captures.pop(name)
        self._exited[f"{name}.exited{earlier + 1}"] = previous
        self.captures[name] = witness
        del self.owner.roots[name]
        return self._launch(name, argv, env, cwd, witness)

    def _launch(self, name: Any, argv: Any, env: Any, cwd: Any, witness: Any,
                inherit: Any = None) -> Any:
        startup = None
        if inherit is not None:
            startup = subprocess.STARTUPINFO(lpAttributeList={"handle_list": [inherit]})
            os.set_handle_inheritable(inherit, True)
        try:
            process = subprocess.Popen(
                argv,
                env=dict(env),
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                startupinfo=startup,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        finally:
            if inherit is not None:
                os.set_handle_inheritable(inherit, False)
        self.owner.roots[name] = process
        self._pipes.append(process)
        self.owner._record()

        def drain() -> Any:
            try:
                while True:
                    pipe: Any = process.stdout
                    chunk = pipe.read1(4096)
                    if not chunk:
                        break
                    witness.feed(chunk)
            except BaseException:
                witness.read_failed = True

        thread = threading.Thread(target=drain, daemon=True, name="lookup-output-drain")
        self._drainers.append(thread)
        thread.start()
        return process

    def stop_all(self, containment: Any = None) -> Any:
        try:
            self.owner.stop_all(containment)
        finally:
            for thread in self._drainers:
                thread.join(timeout=5)
                if thread.is_alive():
                    for capture in self.captures.values():
                        capture.read_failed = True
                    raise RuntimeError("numeric log drain did not settle")
            for process in self._pipes:
                process.stdout.close()

    def finish(self) -> Any:
        facts = {}
        for name, capture in self.captures.items():
            item = capture.finish()
            process = self.roots.get(name) or self._exited.get(name)
            try:
                code = process.poll() if process is not None else None
            except Exception:
                code = None  # Diagnostic uncertainty cannot change settlement authority.
            item["exit_code"] = (code if type(code) is int and -(2**31) <= code <= 2**32 - 1
                                 else None)
            facts[name] = item
        return facts
