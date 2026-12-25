"""Owned native-policy gateway; no provider/model action before main invocation.

Native plugin lifecycle owns tool policy. Harness binds Exa native search/extract
requests, independent transport counts, returned sources and response bounds.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
from contextlib import redirect_stdout, suppress
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent
INSTALL: Path = ROOT

_DIAGNOSTIC_ENUMS = {
    "category": {"refused", "presented"},
    "stage": {
        "native-response", "source", "retrieval", "catalog", "route", "worker-loop",
        "provider", "response-envelope", "json", "fields", "content", "source-selection",
        "source-id-type", "source-id-range", "source-id-unique", "inline-links",
        "terminal-contract", "publication", "catalog-publication", "complete",
    },
    "rejection": {
        "native-policy-error", "generation-unavailable", "budget-unavailable", "budget-replaced",
        "batch-envelope", "call-envelope", "search-arguments", "url-membership", "batch-budget",
        "call-json", "retrieval-required", "other",
    },
    "failure_kind": {
        "ValueError", "RuntimeError", "JSONDecodeError", "TimeoutError", "CancelledError",
        "APIConnectionError", "APITimeoutError", "APIStatusError", "BadRequestError",
        "AuthenticationError", "PermissionDeniedError", "RateLimitError", "InternalServerError",
        "other",
    },
}
_DIAGNOSTIC_COUNTS = {
    "calls", "wire_requests", "catalog_count", "selected_source_count", "rendered_detail_length",
    # Present only after a rate limit, when the other counts describe the second attempt alone.
    "attempts",
}
_DIAGNOSTIC_FLAGS = {"local_http_settled"}
_MAX_TRANSPORT_RESPONSES = 16
_MAX_WITNESS_COUNT = 1000000000
_STDOUT_KINDS = ("tee", "routing-proxy-tee", "routing-proxy-other", "other")
for _prefix in ("source", "response"):
    for _name in ("kind", "reasoning_content_kind", "reasoning_kind"):
        _DIAGNOSTIC_ENUMS[f"{_prefix}_{_name}"] = {"string", "none", "other"}
    _DIAGNOSTIC_ENUMS[f"{_prefix}_finish_reason"] = {
        "stop", "length", "tool_calls", "content_filter", "function_call", "missing", "other",
    }
    _DIAGNOSTIC_COUNTS.update(f"{_prefix}_{name}" for name in (
        "choices_count", "length", "reasoning_content_length", "reasoning_length",
    ))
    _DIAGNOSTIC_FLAGS.update(f"{_prefix}_{name}" for name in (
        "tool_calls", "refusal", "parsed_present",
    ))


def _policy_diagnostic(value: Any) -> Any:
    """Project fixed scalar facts, never arbitrary native output or exception text."""
    if type(value) is not dict or not {"category", "stage"} <= value.keys():
        raise ValueError("diagnostic_schema")
    result = {}
    for key, allowed in _DIAGNOSTIC_ENUMS.items():
        if key not in value:
            continue
        item = value[key]
        if type(item) is not str:
            raise ValueError("diagnostic_schema")
        if item not in allowed:
            if key not in {"failure_kind", "rejection"}:
                raise ValueError("diagnostic_schema")
            item = "other"
        result[key] = item
    for key in _DIAGNOSTIC_COUNTS & value.keys():
        item = value[key]
        if type(item) is not int or not 0 <= item <= 1000000000:
            raise ValueError("diagnostic_schema")
        result[key] = item
    for key in _DIAGNOSTIC_FLAGS & value.keys():
        if type(value[key]) is not bool:
            raise ValueError("diagnostic_schema")
        result[key] = value[key]
    return result


def _diagnostic_pairs(items: Any) -> Any:
    value = dict(items)
    if len(value) != len(items):
        raise ValueError("diagnostic_duplicate_key")
    return value


class PolicyDiagnosticTee:
    """Retain at most sixteen scalar native markers; delegate ordinary stream behavior."""

    def __init__(self, delegate: Any, witness: Any, save: Any) -> None:
        self._delegate, self._save = delegate, save
        self._lock = threading.RLock()
        self._lines = threading.local()
        # Fixed keys, pre-populated so a concurrent witness save never sees a dict resize.
        self._stdout_writes = dict.fromkeys(_STDOUT_KINDS, 0)
        self._marker_lines = {
            f"{position}:{kind}": 0
            for position in ("line-start", "after-text") for kind in _STDOUT_KINDS
        }
        self._facts = {"version": 2, "events": [], "observed": 0, "invalid": 0,
                       "oversized": 0, "truncated": 0, "saveFailures": 0,
                       "stdoutWrites": self._stdout_writes, "markerLines": self._marker_lines}
        witness["policyDiagnostics"] = self._facts

    def __getattr__(self, name: Any) -> Any:
        return getattr(self._delegate, name)

    def _increment(self, key: str) -> None:
        self._facts[key] = min(1000000, self._facts[key] + 1)

    def _stdout_kind(self) -> str:
        """Name what ``sys.stdout`` is while this write runs; never its content."""
        current = sys.stdout
        if current is self:
            return "tee"
        # Hermes agent/thread_scoped_output.py installs this proxy over the then-current
        # sys.stdout (inside the gateway, this tee) on first thread_scoped_silence().
        if type(current).__name__ == "_ThreadRoutingStream":
            fields = getattr(current, "__dict__", None)
            if type(fields) is dict and fields.get("_passthrough") is self:
                return "routing-proxy-tee"
            return "routing-proxy-other"
        return "other"

    def _persist(self) -> None:
        try:
            self._save()
        except Exception:
            self._increment("saveFailures")

    def _line(self, line: str, kind: str) -> None:
        prefix = "[lookup-presentation] "
        index = line.find(prefix)
        if index == -1:
            return
        key = f"{'line-start' if index == 0 else 'after-text'}:{kind}"
        self._marker_lines[key] = min(1000000, self._marker_lines[key] + 1)
        if index != 0:
            self._persist()
            return
        try:
            event = _policy_diagnostic(json.loads(
                line[len(prefix):], object_pairs_hook=_diagnostic_pairs,
            ))
        except (ValueError, TypeError, RecursionError):
            self._increment("invalid")
        else:
            self._increment("observed")
            if len(self._facts["events"]) < 16:
                self._facts["events"].append(event)
            else:
                self._increment("truncated")
        self._persist()

    def write(self, text: str) -> Any:
        with self._lock:
            result = self._delegate.write(text)
            kind = self._stdout_kind()
            seen = self._stdout_writes[kind]
            self._stdout_writes[kind] = min(1000000, seen + 1)
            if seen == 0:
                self._persist()
            if type(result) is not int or not 0 <= result <= len(text):
                return result
            pending = getattr(self._lines, "pending", "")
            dropping = getattr(self._lines, "dropping", False)
            start = 0
            while start < result:
                end = text.find("\n", start, result)
                newline = end != -1
                if not newline:
                    end = result
                if not dropping:
                    if len(pending) + end - start > 8192:
                        pending, dropping = "", True
                        self._increment("oversized")
                        self._persist()
                    else:
                        pending += text[start:end]
                if newline:
                    if not dropping:
                        self._line(pending, kind)
                    pending, dropping = "", False
                start = end + 1
            self._lines.pending, self._lines.dropping = pending, dropping
            return result

    def flush(self) -> Any:
        with self._lock:
            return self._delegate.flush()


def read_bounded_decoded_response(response: Any) -> Any:
    try:
        body = response.raw.read(65537, decode_content=True)
    finally:
        response.close()
    if len(body) <= 65536:
        response._content = body
        response._content_consumed = True
    return body


def denial_caller_category() -> Any:
    """Bounded diagnostic frame labels only; never permission to forward a request."""
    categories = {
        str(INSTALL / "agent/model_metadata.py")
        .replace("\\", "/")
        .casefold(): "metadata_frame_seen",
        str(INSTALL / "agent/usage_pricing.py").replace("\\", "/").casefold(): "pricing_frame_seen",
        str(INSTALL / "hermes_cli/models.py").replace("\\", "/").casefold(): "pricing_frame_seen",
        str(INSTALL / "plugins/web/keyless_mcp.py")
        .replace("\\", "/")
        .casefold(): "native_web_frame_seen",
    }
    frame: Any = sys._getframe(1)
    for _ in range(16):
        if frame is None:
            break
        category = categories.get(frame.f_code.co_filename.replace("\\", "/").casefold())
        if category is not None:
            return category
        frame = frame.f_back
    return "unknown"


def metadata_urls_from_config(config: Any) -> Any:
    """Only the already selected native/presentation model route can supply metadata."""
    from urllib.parse import urlsplit

    model = config["model"]
    presentation = config["plugins"]["entries"]["ordinary-lookup-experimental"]["settings"][
        "presentation"
    ]
    base = model["base_url"]
    mode = model.get("api_mode", "chat_completions")
    if (
        model.get("provider") != "custom"
        or presentation.get("provider") != model["provider"]
        or presentation.get("model") != model["default"]
        or presentation.get("base_url") != base
        or presentation.get("api_mode", "chat_completions") != mode
    ):
        raise RuntimeError("metadata_route_mismatch")
    if mode == "codex_responses" and base == "https://chatgpt.com/backend-api/codex":
        # Native custom-route pricing discovery probes these two exact paths.
        # Keep the existing bounded GET lane; no broader cloud traffic is admitted.
        return frozenset((base + "/models", base + "/v1/models"))
    if mode != "chat_completions":
        raise RuntimeError("metadata_route_refused")
    parsed = urlsplit(base)
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.port is None
        or not 1 <= parsed.port <= 65535
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise RuntimeError("metadata_route_refused")
    normalized = base.rstrip("/")
    alternate = normalized[:-3].rstrip("/") if normalized.endswith("/v1") else normalized + "/v1"
    return frozenset((normalized + "/models", alternate + "/models"))


def bounded_exa_send(
    original: Any,
    witness: Any,
    allowed_urls: Any,
    save: Any,
    state: Any,
    metadata_urls: Any = frozenset(),
    frozen_replay: bool = False,
    proof_caps: bool = True,
) -> Any:
    if type(proof_caps) is not bool:
        raise ValueError("transport_profile_invalid")
    lock = threading.RLock()

    def send(session: Any, request: Any, **kwargs: Any) -> Any:
        receipt: dict[str, Any] = {}
        forwarded = False
        phase = "request_decode"
        refusal: dict[str, Any] | None = None
        try:
            if frozen_replay and request.url not in metadata_urls:
                raise RuntimeError("frozen_web_transport_refused")
            # Unknown traffic still refuses. This separate read-only lane is never active
            # within a provider invocation and never accepts the Exa endpoint itself.
            if (
                getattr(state, "search", None) is None
                and getattr(state, "extract", None) is None
                and request.url != "https://mcp.exa.ai/mcp"
            ):
                phase = "metadata_binding"
                with lock:
                    if (
                        request.url not in metadata_urls
                        or request.method != "GET"
                        or request.body is not None
                        or (proof_caps and witness.get("metadataRequests", 0) >= 2)
                    ):
                        raise RuntimeError("metadata_request_refused")
                    adapter = session.get_adapter(request.url)
                    if adapter.max_retries.total != 0:
                        raise RuntimeError("metadata_retry_refused")
                    witness["metadataRequests"] = min(
                        _MAX_WITNESS_COUNT, witness.get("metadataRequests", 0) + 1,
                    )
                    receipt["phase"] = "metadata"
                    forwarded = True
                kwargs.update(allow_redirects=False, stream=True, timeout=(5, 10), proxies={})
                phase = "metadata_send"
                response = original(session, request, **kwargs)
                phase = "metadata_read"
                raw = read_bounded_decoded_response(response)
                receipt.update(responseBytes=len(raw), httpStatus=response.status_code)
                if len(raw) > 65536:
                    raise RuntimeError("metadata_response_bound")
                if 300 <= response.status_code < 400:
                    raise RuntimeError("metadata_redirect_refused")
                return response
            body = json.loads(request.body)
            phase = "request_binding"
            params = body.get("params") or {}
            args = params.get("arguments") or {}
            with lock:
                search = getattr(state, "search", None)
                extract = getattr(state, "extract", None)
                if (
                    request.method != "POST"
                    or request.url != "https://mcp.exa.ai/mcp"
                    or body.get("jsonrpc") != "2.0"
                    or body.get("id") != 1
                    or body.get("method") != "tools/call"
                    or kwargs.get("timeout") != 30
                ):
                    raise RuntimeError("exa_request_binding_refused")
                if params.get("name") == "web_search_exa":
                    if (
                        search is None
                        or search["spent"]
                        or (proof_caps and witness["searchRequests"] >= 5)
                        or args != {"query": search["query"], "numResults": search["limit"]}
                    ):
                        raise RuntimeError("exa_search_binding_refused")
                    search["spent"] = True
                    witness["searchRequests"] = min(
                        _MAX_WITNESS_COUNT, witness["searchRequests"] + 1,
                    )
                    receipt["phase"] = "search"
                elif params.get("name") == "web_fetch_exa":
                    urls = args.get("urls")
                    if (
                        extract is None
                        or (proof_caps and witness["extractRequests"] >= 3)
                        or type(urls) is not list
                        or len(urls) != 1
                        or type(urls[0]) is not str
                        or args != {"urls": urls}
                        or (proof_caps and urls[0] not in allowed_urls)
                        or urls[0] not in extract["urls"]
                        or urls[0] in extract["spent"]
                    ):
                        raise RuntimeError("exa_extract_binding_refused")
                    extract["spent"].add(urls[0])
                    witness["extractRequests"] = min(
                        _MAX_WITNESS_COUNT, witness["extractRequests"] + 1,
                    )
                    receipt["phase"] = "extract"
                else:
                    raise RuntimeError("exa_request_binding_refused")
                forwarded = True
            kwargs.update(allow_redirects=False, stream=True)
            phase = "transport_send"
            response = original(session, request, **kwargs)
            phase = "response_read"
            raw = read_bounded_decoded_response(response)
            phase = "response_classify"
            receipt.update(responseBytes=len(raw), httpStatus=response.status_code)
            phase = "response_bound"
            if len(raw) > 65536:
                raise RuntimeError("exa_response_bound")
            phase = "response_status"
            if not 200 <= response.status_code < 300:
                raise RuntimeError("exa_http_refused")
            # MCP JSON-RPC bodies are UTF-8 (RFC 8259). Exa answers text/event-stream
            # without a charset, which requests decodes as ISO-8859-1 for native .text.
            response.encoding = "utf-8"
            return response
        except BaseException as error:
            with lock:
                witness["transportRefused"] = True
                witness["transportDenialCount"] = min(9, witness.get("transportDenialCount", 0) + 1)
                denials = witness.setdefault("transportDenials", [])
                witness.setdefault("transportDenialsTruncated", False)
                if len(denials) < 8:
                    fixed = {
                        "exa_request_binding_refused",
                        "exa_search_binding_refused",
                        "exa_extract_binding_refused",
                        "exa_response_bound",
                        "exa_http_refused",
                        "metadata_request_refused",
                        "frozen_web_transport_refused",
                        "metadata_retry_refused",
                        "metadata_response_bound",
                        "metadata_redirect_refused",
                    }
                    category = (
                        str(error)
                        if type(error) is RuntimeError and str(error) in fixed
                        else "request_decode_error"
                        if phase == "request_decode"
                        else "transport_operation_error"
                    )
                    refusal = {
                        "phase": phase,
                        "category": category,
                        "callerCategory": denial_caller_category(),
                    }
                    denials.append(refusal)
                else:
                    witness["transportDenialsTruncated"] = True
                    refusal = {
                        "phase": phase,
                        "category": "denial_overflow",
                        "callerCategory": "unknown",
                    }
            raise
        finally:
            with lock:
                if forwarded:
                    if len(witness["transportResponses"]) < _MAX_TRANSPORT_RESPONSES:
                        witness["transportResponses"].append(receipt)
                    else:
                        witness["transportResponsesTruncated"] = True
                    witness["transportResponseCount"] = min(
                        _MAX_WITNESS_COUNT, witness.get("transportResponseCount", 0) + 1,
                    )
                try:
                    save()
                finally:
                    if refusal is not None:
                        marker = {
                            **refusal,
                            "denialCount": witness["transportDenialCount"],
                            "searchRequests": witness["searchRequests"],
                            "extractRequests": witness["extractRequests"],
                            "metadataRequests": witness.get("metadataRequests", 0),
                            "forwarded": forwarded,
                        }
                        with suppress(OSError):
                            print(
                                "[lookup-transport-refusal] "
                                + json.dumps(marker, separators=(",", ":"), sort_keys=True),
                                flush=True,
                            )

    return send


def _load_sibling(module_name: str, filename: str, unavailable: str) -> Any:
    """Load an adjacent verified helper even under the gateway's -I launch."""
    spec = importlib.util.spec_from_file_location(module_name, ROOT / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(unavailable)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model_capture_module() -> Any:
    return _load_sibling(
        "owned_model_capture", "lookup_model_capture.py", "capture_helper_unavailable",
    )


def _frozen_search_module() -> Any:
    return _load_sibling(
        "owned_frozen_search", "lookup_frozen_search.py", "frozen_search_helper_unavailable",
    )


def _stage_lookup_policy_module() -> Any:
    return _load_sibling(
        "owned_stage_lookup_policy", "stage_lookup_policy.py", "lookup_policy_stage_unavailable",
    )


def require_interactive_policy_profile(config: Any, home: Path) -> None:
    """Require the explicitly enabled, reviewed plugin that owns per-run admission."""
    stage = _stage_lookup_policy_module()
    plugins = config.get("plugins") if type(config) is dict else None
    enabled = plugins.get("enabled") if type(plugins) is dict else None
    entries = plugins.get("entries") if type(plugins) is dict else None
    entry = entries.get(stage.PLUGIN) if type(entries) is dict else None
    if not (
        type(enabled) is list
        and enabled.count(stage.PLUGIN) == 1
        and type(entry) is dict
        and entry.get("allow_tool_override") is True
    ):
        raise RuntimeError("interactive_policy_profile_refused")

    root = home / "plugins" / stage.PLUGIN
    expected = {
        **stage.REVIEWED_SOURCES,
        "__init__.py": hashlib.sha256(stage.BOOTSTRAP).hexdigest(),
        "plugin.yaml": hashlib.sha256(stage.MANIFEST).hexdigest(),
    }
    try:
        if (
            home.is_symlink()
            or (home / "plugins").is_symlink()
            or root.is_symlink()
            or not root.is_dir()
        ):
            raise RuntimeError("interactive_policy_profile_refused")
        root.resolve(strict=True).relative_to(home.resolve(strict=True))
        if {path.name for path in root.iterdir()} != set(expected):
            raise RuntimeError("interactive_policy_profile_refused")
        for name, sha256 in expected.items():
            path = root / name
            if path.is_symlink() or not path.is_file():
                raise RuntimeError("interactive_policy_profile_refused")
            with path.open("rb") as stream:
                payload = stream.read(100001)
            if len(payload) > 100000 or hashlib.sha256(payload).hexdigest() != sha256:
                raise RuntimeError("interactive_policy_profile_refused")
    except (OSError, ValueError):
        raise RuntimeError("interactive_policy_profile_refused") from None


def proof_caps_enabled(profile: Any) -> bool:
    if type(profile) is not str or profile not in {"proof", "interactive"}:
        raise ValueError("transport_profile_invalid")
    return profile == "proof"


def main() -> Any:
    global INSTALL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--model-response-capture", default="off",
                        choices=("off", "metadata", "controlled-public"))
    parser.add_argument("--frozen-search-fixture")
    parser.add_argument("--frozen-search-sha256")
    parser.add_argument("--transport-profile", default="proof", choices=("proof", "interactive"))
    args = parser.parse_args()
    proof_caps = proof_caps_enabled(args.transport_profile)
    if args.transport_profile == "interactive" and (
        args.frozen_search_fixture is not None or args.frozen_search_sha256 is not None
    ):
        raise RuntimeError("interactive_frozen_replay_refused")
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    replay = _frozen_search_module().load_frozen_search(
        args.frozen_search_fixture, args.frozen_search_sha256, manifest["objective"],
    )
    INSTALL = Path(manifest["hermes_source"]).resolve()
    output = manifest_path.parent
    package = Path(manifest["packageRoot"]).resolve()
    if package != (Path(manifest["runtime_target"]) / "hermes_realtime").resolve():
        raise RuntimeError("separate_payload_required")
    record = Path(manifest["recordPath"])
    if hashlib.sha256(record.read_bytes()).hexdigest() != manifest["recordSha256"]:
        raise RuntimeError("record_drift")
    sys.path[:0] = [str(package.parent), str(INSTALL)]
    import hermes_realtime

    if Path(hermes_realtime.__file__).resolve().parent != package:
        raise RuntimeError("import_origin_mismatch")
    sys.argv = ["hermes", "gateway", "run"]
    import tools.web_tools as web  # type: ignore[import-not-found]
    from agent.web_search_registry import get_provider  # type: ignore[import-not-found]
    from hermes_cli.main import main as gateway_main  # type: ignore[import-not-found]
    from plugins.web import keyless_mcp  # type: ignore[import-not-found]

    witness: dict[str, Any] = {
        "harnessToolBudgetEnforcement": False,
        "nativePolicyRequested": True,
        "transportProfile": args.transport_profile,
        "searchRequests": 0,
        "extractRequests": 0,
        "transportResponses": [],
        "transportRefused": False,
        "globalPopenUnchanged": True,
    }
    if replay is not None:
        witness["frozenSearchReplay"] = replay.summary()
    target = output / "gateway-witness.private.json"
    save_lock = threading.Lock()
    original = subprocess.Popen

    def save() -> Any:
        with save_lock:
            target.write_text(json.dumps(witness), encoding="utf-8")

    web._ensure_web_plugins_loaded()
    search, extract = get_provider("exa"), get_provider("exa")
    if not (
        web._get_search_backend() == "exa"
        and search
        and search.supports_search()
        and search.is_keyless_available()
        and web._get_extract_backend() == "exa"
        and extract
        and extract.supports_extract()
        and extract.is_keyless_available()
        and keyless_mcp.use_keyless("exa", "")
        and keyless_mcp._ring_order("exa") == ["exa"]
        and not web._keyless_rescue_enabled()
        and web._load_web_config().get("cache_enabled") is False
    ):
        raise RuntimeError("web_config_refused")
    # Passive provider projections support the unchanged wire-level source binding.
    # No query count, tool call count or extraction batch policy is enforced here.
    import yaml  # type: ignore[import-untyped]

    config_path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    with config_path.open("rb") as stream:
        config_raw = stream.read(65537)
    if len(config_raw) > 65536:
        raise RuntimeError("metadata_config_bound")
    config = yaml.safe_load(config_raw)
    if args.transport_profile == "interactive":
        require_interactive_policy_profile(config, Path(os.environ["HERMES_HOME"]))
    metadata_urls = metadata_urls_from_config(config)
    # Off still reports token counts; the observer itself keeps it numbers-only.
    capture_module = _model_capture_module()

    def capture_updated(summary: Any) -> None:
        witness["modelResponseCapture"] = summary
        save()

    recorder = capture_module.ModelResponseCapture(
        output, args.model_response_capture, manifest, config, on_update=capture_updated,
    )
    capture_context = recorder.installed()
    returned_urls: set[str] = set()
    allowed_urls: set[str] = set()
    projection_lock = threading.Lock()
    original_search, original_extract = search.search, extract.extract
    wire_state = threading.local()

    def observe_search(query: Any, limit: Any = 5) -> Any:
        wire_state.search = {"query": query, "limit": max(1, int(limit)), "spent": False}
        try:
            result = (replay.search(query, limit) if replay is not None
                      else original_search(query, limit))
        finally:
            wire_state.search = None
            if replay is not None:
                witness["frozenSearchReplay"] = replay.summary()
                save()
        if type(result) is dict and result.get("success") is True:
            data = result.get("data")
            rows = data.get("web") if type(data) is dict else None
            if type(rows) is list and args.transport_profile == "proof":
                with projection_lock:
                    returned_urls.update(
                        row["url"]
                        for row in rows
                        if type(row) is dict and type(row.get("url")) is str
                    )
        return result

    def observe_extract(urls: Any, **kwargs: Any) -> Any:
        if replay is not None:
            try:
                return replay.extract()
            finally:
                witness["frozenSearchReplay"] = replay.summary()
                save()
        if type(urls) is list and args.transport_profile == "proof":
            with projection_lock:
                allowed_urls.update(
                    url for url in urls if type(url) is str and url in returned_urls
                )
        wire_state.extract = {"urls": set(urls), "spent": set()}
        try:
            return original_extract(urls, **kwargs)
        finally:
            wire_state.extract = None

    search.search, extract.extract = observe_search, observe_extract
    import requests  # type: ignore[import-untyped]

    requests.sessions.Session.send = bounded_exa_send(
        requests.sessions.Session.send, witness, allowed_urls, save, wire_state, metadata_urls,
        frozen_replay=replay is not None,
        proof_caps=proof_caps,
    )
    witness.update(
        searchProviderReady=True,
        extractProviderReady=True,
        interpreterExact=Path(sys.executable).resolve()
        == Path(manifest["hermes_python"]).resolve(),
        packageExact=Path(hermes_realtime.__file__).resolve().parent == package,
        recordSha256=hashlib.sha256(record.read_bytes()).hexdigest(),
        configSha256=hashlib.sha256(
            (Path(os.environ["HERMES_HOME"]) / "config.yaml").read_bytes()
        ).hexdigest(),
        globalPopenUnchanged=subprocess.Popen is original,
    )
    diagnostics = PolicyDiagnosticTee(sys.stdout, witness, save)
    save()
    with redirect_stdout(diagnostics), capture_context:
        gateway_main()


if __name__ == "__main__":
    main()
