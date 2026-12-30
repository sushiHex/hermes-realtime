from __future__ import annotations

import errno
import json
import socket
import subprocess
import types
from urllib.error import HTTPError

import pytest

from scripts import preview_cutover
from tests.test_preview_cutover import _plan, _tree_snapshot


class _FakeProcess:
    def __init__(self, pid: int, returncode: int | None = None):
        self.pid = pid
        self.returncode = returncode
        self.hang = False
        self.exit_code = 0
        self.poll_error = False
        self.waited = False

    def poll(self):
        if self.poll_error and self.waited:
            raise OSError("SYNTHETIC_PRIVATE_VALUE")
        return self.returncode

    def wait(self, timeout=None):
        self.waited = True
        if self.hang:
            raise subprocess.TimeoutExpired("synthetic-host", timeout)
        self.returncode = self.exit_code
        return self.exit_code


_STATES = {"exited": 0, "running_or_terminating": 0, "identity_changed": 0, "unknown": 0}
_LEFT_IN_JOB = {
    "tracked": _STATES, "job_only": _STATES | {"running_or_terminating": 3, "unknown": 1},
    "observation_failed": 0, "stop_failed": 0,
}


def _read_receipt(output, name: str):
    return json.loads((output / name).read_text(encoding="utf-8"))


@pytest.fixture
def dev_service_case(tmp_path, monkeypatch):
    plan_path, profile = _plan(tmp_path)
    raw_plan = json.loads(plan_path.read_text(encoding="utf-8"))
    raw_plan["readiness_policy"] = "dev_owned_services"
    plan_path.write_text(json.dumps(raw_plan), encoding="utf-8")
    plan = preview_cutover.load_plan(plan_path)
    plan.output.mkdir()
    (plan.output / "state").mkdir()
    (plan.output / "state" / "hermes-runs-v1.json").write_text(
        json.dumps({"version": 1, "pending": [], "admitted": []}), encoding="utf-8"
    )

    watched_ports = [
        plan.ports[name] for name in ("api", "companion", "livekit", "host")
    ] + list(plan.ports["protected"])
    state = {
        "fault": None,
        "tcp": {port: False for port in watched_ports},
        "pids": {},
        "table": {},
        "listener_calls": 0,
        "health_calls": 0,
        "host_http_calls": 0,
        "spawned": [],
        "inherited": {},
        "host_stop": {"hang": False, "exit_code": 0, "poll_error": False},
        "binds": [],
        "bind_errors": {},
        "probes": [],
    }

    def bind(probe, address):
        """Answer every bind here: no test may open the plan's real ports."""
        assert all(earlier.fileno() == -1 for earlier in state["probes"])
        assert probe.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR) == 0
        state["probes"].append(probe)
        state["binds"].append((probe.type, *address))
        if state["binds"][-1] in state["bind_errors"]:
            raise state["bind_errors"][state["binds"][-1]]

    monkeypatch.setattr(socket.socket, "bind", bind)
    pids = {"gateway": 41001, "livekit": 41002, "host": 41003}
    for port in plan.ports["protected"]:
        state["tcp"][port] = False

    monkeypatch.setattr(preview_cutover.sys, "platform", "win32")
    prepared = {"config_sha256": preview_cutover.digest(profile / "config.yaml")}
    monkeypatch.setattr(preview_cutover, "_active_plan", lambda _path: (plan, prepared, profile))
    monkeypatch.setattr(preview_cutover, "preflight", lambda *_args: None)

    def tcp_accepting(port: int) -> bool:
        if port in plan.ports["protected"] and state["fault"] == "protected_tcp_unknown":
            raise OSError("synthetic protected probe unavailable")
        if (state["fault"] == "owned_tcp_unknown_after_stop"
                and state.get("processes_stopped") is True
                and port in [plan.ports[name] for name in ("api", "companion", "livekit", "host")]):
            raise OSError("synthetic owned probe unavailable")
        return state["tcp"].get(port, False)

    monkeypatch.setattr(preview_cutover, "_tcp_accepting", tcp_accepting)

    def kernel_listener_reader(_port):
        state["listener_calls"] += 1
        raise OSError("synthetic kernel listener reader unavailable")

    import scripts.local_livekit as local_livekit
    import scripts.lookup_backend_logs as lookup_backend_logs
    import scripts.lookup_backend_task as lookup_backend_task
    import scripts.port_table as port_table
    import scripts.preview_owner_launch as owner_launch
    import scripts.rehearse_desktop_mvp as owner

    monkeypatch.setattr(port_table, "listener_rows", kernel_listener_reader)
    monkeypatch.setattr(preview_cutover, "_listener_rows", kernel_listener_reader)
    monkeypatch.setattr(owner_launch, "assert_independent_owner", lambda **_kwargs: None)

    class FakeOwnerRefusal(RuntimeError):
        pass

    monkeypatch.setattr(owner_launch, "PreviewOwnerLaunchRefusal", FakeOwnerRefusal)
    monkeypatch.setattr(local_livekit, "verified_server", lambda: plan.executables["livekit"])
    monkeypatch.setattr(local_livekit, "server_command", lambda executable: [str(executable)])

    def livekit_command(executable, port, **_media):
        return [str(executable), str(port)]

    monkeypatch.setattr(preview_cutover, "_livekit_command", livekit_command)
    # tests/test_preview_archive_home.py runs the real one.
    monkeypatch.setattr(preview_cutover, "_prepare_archive_home", lambda *_args: profile)
    monkeypatch.setattr(preview_cutover, "_gateway_environment", lambda *_args: {})
    monkeypatch.setattr(preview_cutover, "_host_environment", lambda *_args: {})
    monkeypatch.setattr(
        preview_cutover,
        "_runtime_modules",
        lambda _plan: (None, types.SimpleNamespace(
            _load_api_bearer=lambda _env: "synthetic-bearer"
        )),
    )

    class FakeContainment:
        def members(self):
            members = set(state["table"])
            if state["fault"] == "livekit_outside_job":
                members.discard(pids["livekit"])
            return members

    class FakeOwned:
        first_cleanup_refusal = None
        ended_through_job = 2

        def __init__(self, _directory):
            self.processes = {}

        def survivors(self, _containment):
            if state["fault"] != "job_members_left":
                return {}
            self.first_cleanup_refusal = _LEFT_IN_JOB
            return {"private-image.exe": 3, "<unknown>": 1}

    class FakeCappedProcesses:
        def __init__(self, owned, _directory):
            self.owned = owned
            self.roots = {}

        def spawn(self, name, _argv, *, env, cwd=None, log=None, inherit=None):
            assert name in pids
            state["inherited"][name] = inherit
            assert type(env) is dict
            pid = pids[name]
            process = _FakeProcess(pid)
            self.roots[name] = process
            self.owned.processes[name] = process
            state["pids"][name] = pid
            state["table"][pid] = (1, name)
            state["spawned"].append(name)
            if name == "gateway":
                state["tcp"][plan.ports["api"]] = True
                state["tcp"][plan.ports["companion"]] = True
            elif name == "livekit":
                state["tcp"][plan.ports["livekit"]] = True
            elif name == "host":
                process.hang = state["host_stop"]["hang"]
                process.exit_code = state["host_stop"]["exit_code"]
                process.poll_error = state["host_stop"]["poll_error"]
                if state["fault"] == "host_auth_failure":
                    process.returncode = 1
                else:
                    state["tcp"][plan.ports["host"]] = True
                    receipt = {"version": 1, "ready": True, "pid": pid}
                    if state["fault"] == "malformed_host_receipt":
                        receipt["ready"] = "true"
                    elif state["fault"] == "wrong_host_pid":
                        receipt["pid"] = 41999
                    (plan.output / "host-ready.private.json").write_text(
                        json.dumps(receipt), encoding="utf-8"
                    )
            return process

        def stop_all(self, _containment):
            state["processes_stopped"] = True
            for process in self.roots.values():
                process.returncode = 0
            for port in state["tcp"]:
                state["tcp"][port] = False

        def finish(self):
            return {}

    monkeypatch.setattr(owner, "Containment", FakeContainment)
    monkeypatch.setattr(owner, "Processes", FakeOwned)
    monkeypatch.setattr(owner, "process_table", lambda: state["table"])
    monkeypatch.setattr(lookup_backend_logs, "CappedProcesses", FakeCappedProcesses)

    def request_json(url, token, timeout=5):
        state["health_calls"] += 1
        assert url == f"http://127.0.0.1:{plan.ports['api']}/health/detailed"
        assert token == "synthetic-bearer"
        assert timeout == 3
        if state["fault"] == "gateway_auth_failure":
            raise HTTPError(url, 401, "Unauthorized", {}, None)
        if state["fault"] == "gateway_transient" and state["health_calls"] == 1:
            raise HTTPError(url, 503, "Starting", {}, None)
        return {"pid": 41999 if state["fault"] == "wrong_gateway_pid" else pids["gateway"]}

    monkeypatch.setattr(lookup_backend_task, "request_json", request_json)

    def host_http_ready(port):
        state["host_http_calls"] += 1
        assert port == plan.ports["host"]
        assert state["tcp"][port] is True
        if state["fault"] == "host_http_failure":
            raise preview_cutover.PreviewRefusal("host_http_not_ready")

    monkeypatch.setattr(preview_cutover, "_require_host_http_ready", host_http_ready)

    original_emit = preview_cutover.emit

    def emit_and_stop(event):
        original_emit(event)
        if event.get("category") == "ready":
            (plan.output / "stop.request").write_text("", encoding="utf-8")

    monkeypatch.setattr(preview_cutover, "emit", emit_and_stop)
    return types.SimpleNamespace(plan=plan, profile=profile, state=state, pids=pids)


def test_stop_receipt_says_what_kind_of_process_was_left(dev_service_case):
    case = dev_service_case
    case.state["fault"] = "job_members_left"
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 1

    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert stopped["category"] == "refused"
    assert stopped["cleanup_settled"] is False
    assert stopped["owned_survivor_count"] == 4
    assert stopped["owned_survivor_states"] == _LEFT_IN_JOB
    assert stopped["ended_through_job"] == 2
    assert "private-image" not in json.dumps(stopped)


def test_dev_serve_starts_ready_and_settles_without_kernel_listener_reads(dev_service_case):
    case = dev_service_case
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 0

    ready = _read_receipt(case.plan.output, "ready-receipt.private.json")
    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert ready["ready"] is True
    assert ready["readiness_policy"] == "dev_owned_services"
    assert ready["listener_ownership"] == "unavailable"
    assert stopped["category"] == "stopped"
    assert stopped["cleanup_settled"] is True
    assert stopped["remaining_accepting_endpoints"] == 0
    assert stopped["listener_ownership"] == "unavailable"
    # What outlived the host was ended by the owner: a clean stop that still says so.
    assert stopped["ended_through_job"] == 2
    assert stopped["owned_survivor_states"] is None
    assert case.state["listener_calls"] == 0
    assert case.state["spawned"] == ["gateway", "livekit", "host"]
    assert case.state["health_calls"] == 1
    assert case.state["host_http_calls"] == 1


# ---- #705: a port that Windows will not let a program open --------------------------------

_TCP, _UDP = socket.SOCK_STREAM, socket.SOCK_DGRAM
_CHILDREN_OPEN = {
    "api": (_TCP, "127.0.0.1", 59876),
    "companion": (_TCP, "127.0.0.1", 59877),
    "livekit": (_TCP, "127.0.0.1", 17880),
    "host": (_TCP, "127.0.0.1", 28765),
    "livekit_rtc_tcp": (_TCP, "0.0.0.0", 17881),
    "livekit_rtc_udp": (_UDP, "127.0.0.1", 17882),
}


def _serve_with_media_ports(case, monkeypatch, capsys) -> str:
    """Run the owner's own command on a plan with media ports; return why it refused."""
    case.plan.ports.update({role: port for role, (_, _, port) in _CHILDREN_OPEN.items()})
    monkeypatch.setattr(preview_cutover, "_bound_udp_count", lambda _ports: 0)
    capsys.readouterr()
    active = str(case.plan.output / "active.private.json")
    assert preview_cutover.main(["serve", "--active", active]) == 1
    status = json.loads(capsys.readouterr().out.removeprefix("[voice-preview] "))
    assert status["category"] == "refused"
    return status["failure_category"]


@pytest.mark.parametrize("role", _CHILDREN_OPEN)
def test_a_port_windows_will_not_give_us_refuses_the_start_before_it_owns_anything(
    dev_service_case, monkeypatch, capsys, tmp_path, role
):
    case = dev_service_case
    # What Windows answers for a port in a range it reserved; nothing listens there.
    case.state["bind_errors"][_CHILDREN_OPEN[role]] = PermissionError(errno.EACCES, "synthetic")
    before = _tree_snapshot(tmp_path)

    category = _serve_with_media_ports(case, monkeypatch, capsys)

    assert category == "selected_port_unavailable"
    tried = list(_CHILDREN_OPEN.values())
    assert case.state["binds"] == tried[:list(_CHILDREN_OPEN).index(role) + 1]
    assert all(probe.fileno() == -1 for probe in case.state["probes"])
    assert case.state["spawned"] == []
    # No lock, process ID file, receipt or log: the run directory is as it was.
    assert _tree_snapshot(tmp_path) == before


@pytest.mark.parametrize("listening", [True, False])
def test_the_port_probe_still_says_occupied_for_a_port_in_use(
    dev_service_case, monkeypatch, capsys, tmp_path, listening
):
    case = dev_service_case
    if listening:
        case.state["tcp"][59877] = True
    else:
        case.state["bind_errors"][_CHILDREN_OPEN["companion"]] = OSError(
            errno.EADDRINUSE, "synthetic")
    before = _tree_snapshot(tmp_path)

    category = _serve_with_media_ports(case, monkeypatch, capsys)

    assert category == "selected_port_occupied"
    # A port that something listens on is refused as before, without trying to open it.
    assert len(case.state["binds"]) == (0 if listening else 2)
    assert case.state["spawned"] == []
    assert _tree_snapshot(tmp_path) == before


def test_the_port_probe_tries_only_what_the_children_open_and_releases_it(dev_service_case):
    case = dev_service_case

    assert preview_cutover.serve(case.plan.output / "active.private.json") == 0

    # Without media ports in the plan LiveKit opens its own two.
    assert case.state["binds"] == [
        (_TCP, "127.0.0.1", 59876), (_TCP, "127.0.0.1", 59877), (_TCP, "127.0.0.1", 7880),
        (_TCP, "127.0.0.1", 28765), (_TCP, "0.0.0.0", 7881), (_UDP, "127.0.0.1", 7882),
    ]
    assert all(probe.fileno() == -1 for probe in case.state["probes"])


def test_dev_serve_retries_transient_health_without_bypassing_ownership(dev_service_case):
    case = dev_service_case
    case.state["fault"] = "gateway_transient"
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 0
    assert case.state["health_calls"] == 2
    assert _read_receipt(case.plan.output, "ready-receipt.private.json")["ready"] is True


@pytest.mark.parametrize(
    ("fault", "failure_category", "spawned"),
    [
        ("wrong_gateway_pid", "gateway_health_owner", ["gateway", "livekit"]),
        ("gateway_auth_failure", "gateway_health_refused", ["gateway", "livekit"]),
        ("livekit_outside_job", "livekit_process_owner", ["gateway", "livekit"]),
        ("malformed_host_receipt", "host_ready_receipt", ["gateway", "livekit", "host"]),
        ("wrong_host_pid", "host_ready_owner", ["gateway", "livekit", "host"]),
        ("host_auth_failure", "host_exited_during_start", ["gateway", "livekit", "host"]),
        ("host_http_failure", "host_http_not_ready", ["gateway", "livekit", "host"]),
    ],
)
def test_dev_serve_refuses_unowned_or_unauthenticated_readiness_before_ready(
    dev_service_case, fault, failure_category, spawned
):
    case = dev_service_case
    case.state["fault"] = fault
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 1

    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert stopped["category"] == "refused"
    assert stopped["failure_category"] == failure_category
    assert stopped["cleanup_settled"] is True
    assert case.state["spawned"] == spawned
    assert not (case.plan.output / "ready-receipt.private.json").exists()
    assert case.state["listener_calls"] == 0


def test_dev_cleanup_tcp_unknown_is_unsettled_but_not_misreported_as_absent(dev_service_case):
    case = dev_service_case
    case.state["fault"] = "owned_tcp_unknown_after_stop"
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 1

    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert stopped["category"] == "refused"
    assert stopped["cleanup_failed"] is True
    assert stopped["cleanup_settled"] is False
    assert stopped["remaining_accepting_endpoints"] is None
    assert stopped["owned_survivor_count"] == 0
    assert case.state["listener_calls"] == 0


def test_protected_tcp_unknown_is_optional_metadata_and_does_not_block_dev_readiness(
    dev_service_case,
):
    case = dev_service_case
    case.state["fault"] = "protected_tcp_unknown"
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 0

    ready = _read_receipt(case.plan.output, "ready-receipt.private.json")
    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert ready["ready"] is True
    assert stopped["category"] == "stopped"
    assert stopped["cleanup_settled"] is True
    assert stopped["protected_endpoints_unchanged"] is None
    assert stopped["remaining_accepting_endpoints"] == 0
    assert case.state["listener_calls"] == 0


def _leave_pending_run(plan) -> None:
    (plan.output / "state" / "hermes-runs-v1.json").write_text(
        json.dumps({"version": 1, "pending": [{"run": 1}], "admitted": []}), encoding="utf-8"
    )


def test_host_graceful_stop_timeout_names_a_shutdown_only_refusal(dev_service_case):
    case = dev_service_case
    case.state["host_stop"]["hang"] = True
    _leave_pending_run(case.plan)
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 1

    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert stopped["category"] == "refused"
    assert stopped["cleanup_settled"] is True
    assert stopped["host_graceful_stop_timed_out"] is True
    assert stopped["host_exit_code"] is None
    assert stopped["failure_category"] == "host_graceful_stop_timeout"


def test_host_clean_exit_records_neither_timeout_nor_category(dev_service_case):
    case = dev_service_case
    _leave_pending_run(case.plan)
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 1

    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert stopped["category"] == "refused"
    assert stopped["host_graceful_stop_timed_out"] is False
    assert stopped["host_exit_code"] == 0
    assert stopped["failure_category"] is None


def test_host_clean_stop_receipt_carries_exit_without_timeout(dev_service_case):
    case = dev_service_case
    case.state["host_stop"]["exit_code"] = 3
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 0

    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert stopped["category"] == "stopped"
    assert stopped["host_graceful_stop_timed_out"] is False
    assert stopped["host_exit_code"] == 3
    assert stopped["failure_category"] is None


def test_host_graceful_stop_timeout_keeps_existing_settlement_authority(dev_service_case):
    case = dev_service_case
    case.state["host_stop"]["hang"] = True
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 0

    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert stopped["category"] == "stopped"
    assert stopped["host_graceful_stop_timed_out"] is True
    assert stopped["host_exit_code"] is None
    assert stopped["failure_category"] is None


def test_startup_failure_outranks_host_graceful_stop_timeout(dev_service_case):
    case = dev_service_case
    case.state["fault"] = "host_http_failure"
    case.state["host_stop"]["hang"] = True
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 1

    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert stopped["host_graceful_stop_timed_out"] is True
    assert stopped["failure_category"] == "host_http_not_ready"


def test_unclassified_supervisor_failure_records_its_kind_and_no_message(
    dev_service_case, monkeypatch
):
    case = dev_service_case

    def supervise(**_kwargs):
        raise OSError("SYNTHETIC_PRIVATE_VALUE")

    monkeypatch.setattr(preview_cutover, "_supervise_owned_children", supervise)
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 1

    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert stopped["category"] == "refused"
    assert stopped["failure_category"] == "preflight_failed"
    assert stopped["failure_kind"] == "OSError"
    assert "SYNTHETIC_PRIVATE_VALUE" not in json.dumps(stopped)


def test_unknown_exception_class_is_recorded_as_other(dev_service_case, monkeypatch):
    case = dev_service_case

    class Private(Exception):
        pass

    def supervise(**_kwargs):
        raise Private("x")

    monkeypatch.setattr(preview_cutover, "_supervise_owned_children", supervise)
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 1
    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert stopped["failure_kind"] == "other"


def test_clean_stop_records_a_null_failure_kind(dev_service_case):
    case = dev_service_case
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 0
    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert "failure_kind" in stopped and stopped["failure_kind"] is None


def test_host_graceful_stop_timeout_records_no_failure_kind(dev_service_case):
    case = dev_service_case
    case.state["host_stop"]["hang"] = True
    _leave_pending_run(case.plan)
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 1
    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert stopped["failure_category"] == "host_graceful_stop_timeout"
    assert stopped["failure_kind"] is None


@pytest.mark.parametrize("code", [True, -(2**31) - 1, 2**32])
def test_host_exit_code_rejects_noninteger_or_out_of_range(dev_service_case, code):
    case = dev_service_case
    case.state["host_stop"]["exit_code"] = code
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 0
    assert _read_receipt(case.plan.output, "result-receipt.private.json")["host_exit_code"] is None


def test_host_exit_observation_failure_is_null_and_keeps_cleanup(dev_service_case):
    case = dev_service_case
    case.state["host_stop"]["poll_error"] = True
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 0

    stopped = _read_receipt(case.plan.output, "result-receipt.private.json")
    assert stopped["category"] == "stopped"
    assert stopped["host_exit_code"] is None
    assert "SYNTHETIC_PRIVATE_VALUE" not in json.dumps(stopped)
