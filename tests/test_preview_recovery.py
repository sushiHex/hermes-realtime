import json

import pytest

from scripts import preview_cutover as cutover
from scripts import preview_recovery as recovery
from tests.test_preview_cutover import (
    _abandoned_previous,
    _fixture_kokoro_pins,  # noqa: F401 -- fixture applies synthetic model pins
    _plan,
    _tree_snapshot,
)


@pytest.fixture
def case(tmp_path, monkeypatch):
    path, _ = _plan(tmp_path)
    old = _abandoned_previous(tmp_path, path)
    (old / "ready-receipt.private.json").write_text('{"category":"ready","ready":true}')
    plan = cutover.load_plan(old / "plan.private.json")
    prepared = {"plan": json.loads((old / "plan.private.json").read_text())}
    monkeypatch.setattr(cutover, "_active_plan", lambda _: (plan, prepared, old))
    monkeypatch.setattr(cutover, "_started_at", lambda _: None)
    monkeypatch.setattr(cutover, "_listener_rows", lambda _: [])
    events = []

    def prepare(path):
        staged = cutover.load_plan(path)
        assert staged.state_root == plan.state_root
        assert staged.output == tmp_path / "recovered"
        events.append("prepare")

    monkeypatch.setattr(cutover, "prepare", prepare)
    monkeypatch.setattr(cutover, "finalize", lambda *_: events.append("finalize"))
    monkeypatch.setattr(cutover, "launch_preview", lambda _: events.append("launch"))
    monkeypatch.setattr(
        recovery,
        "_await_ready",
        lambda _: (
            events.append("ready")
            or {"category": "ready", "ready": True, "listener_ownership": "verified"}
        ),
    )
    plan.state_root.mkdir()
    (plan.state_root / "voice-tail-v1.json").write_bytes(b'{"synthetic":true}')
    return old, plan, tmp_path / "recovered", events


def test_reboot_recovery_preserves_saved_state_and_waits_for_readiness(case):
    old, plan, output, events = case
    before = _tree_snapshot(old), _tree_snapshot(plan.state_root)
    assert recovery.restart(old, output) == {
        "category": "ready",
        "ready": True,
        "listener_ownership": "verified",
    }
    assert events == ["prepare", "finalize", "launch", "ready"]
    assert (_tree_snapshot(old), _tree_snapshot(plan.state_root)) == before


@pytest.mark.parametrize("fault", ["listener", "work", "unobservable", "live_owner", "output"])
def test_ambiguous_recovery_never_prepares_or_launches(case, monkeypatch, fault):
    old, _, output, events = case
    if fault == "listener":
        monkeypatch.setattr(cutover, "_listener_rows", lambda _: [("127.0.0.1", 999)])
    elif fault == "work":
        (old / "state/hermes-runs-v1.json").write_text(
            json.dumps({"version": 1, "pending": [], "admitted": ["run_synthetic"]})
        )
    elif fault == "unobservable":

        def refuse(_):
            raise cutover.PreviewRefusal("previous_process_unobservable")

        monkeypatch.setattr(cutover, "_started_at", refuse)
    elif fault == "live_owner":
        monkeypatch.setattr(cutover, "_started_at", lambda _: 1)
    else:
        output.mkdir()
    before = _tree_snapshot(old)
    with pytest.raises(cutover.PreviewRefusal):
        recovery.restart(old, output)
    assert events == []
    assert _tree_snapshot(old) == before


def test_stale_ready_receipt_does_not_hide_dead_owner(case):
    old, _, _, _ = case
    (old / "ready-receipt.private.json").write_text('{"ready":true}')
    assert recovery.status(old) == {"category": "owner_absent", "ready": False}


def test_unverified_endpoint_never_reports_healthy(case, monkeypatch, capsys):
    old, _, _, _ = case
    monkeypatch.setattr(cutover, "_started_at", lambda _: 1)

    def refuse(_):
        raise cutover.PreviewRefusal("recovery_role_owner")

    monkeypatch.setattr(recovery, "_live_health", refuse)
    assert recovery.main(["status", "--output", str(old)]) == 1
    assert "recovery_role_owner" in capsys.readouterr().out


@pytest.mark.parametrize("fault", [None, "ended", "dead", "malformed", "timeout"])
def test_wait_ready_requires_live_owner_and_valid_receipt(tmp_path, monkeypatch, fault):
    if fault != "timeout":
        (tmp_path / "ready-receipt.private.json").write_text(
            json.dumps({"category": "ready", "ready": fault != "malformed"})
        )
    if fault == "ended":
        (tmp_path / "result-receipt.private.json").write_text("{}")
    monkeypatch.setattr(recovery, "_owner_running", lambda _: fault != "dead")

    def health(_):
        cutover.require(fault != "dead", "recovery_owner_absent")
        return "verified"

    monkeypatch.setattr(recovery, "_live_health", health)
    if fault is None:
        assert recovery._await_ready(tmp_path) == {
            "category": "ready",
            "ready": True,
            "listener_ownership": "verified",
        }
    else:
        with pytest.raises(cutover.PreviewRefusal):
            recovery._await_ready(tmp_path, timeout=0 if fault == "timeout" else 1)


def test_post_reboot_runs_real_prepare_finalize_and_ready_wait(tmp_path, monkeypatch):
    import subprocess

    path, profile = _plan(tmp_path)
    (profile / ".env").write_bytes(b"synthetic-auth")
    old = _abandoned_previous(tmp_path, path)
    plan = cutover.load_plan(old / "plan.private.json")
    prepared = {"plan": json.loads((old / "plan.private.json").read_text())}
    monkeypatch.setattr(cutover, "_active_plan", lambda _: (plan, prepared, old))
    monkeypatch.setattr(cutover, "_started_at", lambda pid: 1 if pid == 999 else None)
    monkeypatch.setattr(cutover, "_listener_rows", lambda _: [])
    monkeypatch.setattr(
        cutover,
        "run_preflight",
        lambda *_: subprocess.CompletedProcess(
            ["synthetic"],
            0,
            stdout=(
                '[voice-preview] {"category":"preflight_ready","launch_authorized":false,'
                '"ports":[59876,59877,7880,28765]}\n'
            ),
            stderr="",
        ),
    )
    output = tmp_path / "recovered"

    def launch(active):
        assert active == output / "active.private.json"
        (output / "supervisor.pid.private.txt").write_text("999")
        (output / "ready-receipt.private.json").write_text('{"category":"ready","ready":true}')
        return {"category": "launch_requested"}

    monkeypatch.setattr(cutover, "launch_preview", launch)
    monkeypatch.setattr(recovery, "_live_health", lambda _: "verified")
    plan.state_root.mkdir()
    tail = plan.state_root / "voice-tail-v1.json"
    tail.write_bytes(b'{"synthetic":true}')
    before = tail.read_bytes()
    assert recovery.restart(old, output) == {
        "category": "ready",
        "ready": True,
        "listener_ownership": "verified",
    }
    bound = cutover.load_plan(output / "plan.private.json")
    assert bound.state_root == plan.state_root
    assert bound.output == output
    assert tail.read_bytes() == before
    handoff = json.loads((output / "handoff.private.json").read_text())
    assert handoff["category"] == "abandoned_stop_handoff_verified"


def test_live_owner_refused_before_any_verification_or_preparation(case, monkeypatch):
    old, _, output, events = case
    monkeypatch.setattr(cutover, "_started_at", lambda _: 1)
    monkeypatch.setattr(cutover, "verify_previous_stop", lambda *_: events.append("verified"))
    with pytest.raises(cutover.PreviewRefusal, match="recovery_owner_running"):
        recovery.restart(old, output)
    assert events == []


def test_status_reports_healthy_only_after_live_health_proof(case, monkeypatch):
    old, _, _, _ = case
    monkeypatch.setattr(cutover, "_started_at", lambda _: 1)
    checks = []
    monkeypatch.setattr(recovery, "_live_health", lambda _: checks.append("verified") or "verified")
    assert recovery.status(old) == {
        "category": "ready",
        "ready": True,
        "listener_ownership": "verified",
    }
    assert checks == ["verified"]


@pytest.mark.parametrize("fault", [
    None, "foreign_host", "wrong_gateway", "dead_role", "missing_ready", "split_gateway",
    "stop_during_probe", "result_during_probe", "missing_api_duplicate_companion",
    "livekit_descendant", "host_descendant",
])
def test_live_health_binds_listeners_and_host_to_owner_tree(case, monkeypatch, fault):
    from scripts import rehearse_desktop_mvp

    old, _, _, _ = case
    monkeypatch.setattr(cutover, "_started_at", lambda _: 1)
    table = {104: (0, "owner"), 101: (104, "gateway"), 102: (104, "host"), 103: (104, "livekit")}
    if fault == "dead_role":
        del table[103]
    if fault == "split_gateway":
        table[105] = (101, "gateway-child")
    if fault == "livekit_descendant":
        table[105] = (103, "livekit-child")
    if fault == "host_descendant":
        table[105] = (102, "host-child")
    if fault == "missing_ready":
        (old / "ready-receipt.private.json").unlink()
    monkeypatch.setattr(rehearse_desktop_mvp, "process_table", lambda: table)
    plan = cutover.load_plan(old / "plan.private.json")

    def listeners(port):
        if fault == "missing_api_duplicate_companion":
            if port == plan.ports["api"]:
                return []
            if port == plan.ports["companion"]:
                return [("127.0.0.1", 101), ("127.0.0.1", 101)]
        role = {
            plan.ports["api"]: 101,
            plan.ports["companion"]: 101,
            plan.ports["livekit"]: 103,
            plan.ports["host"]: 102,
        }[port]
        if fault == "wrong_gateway" and port == plan.ports["api"]:
            role = 999
        if fault == "foreign_host" and port == plan.ports["host"]:
            role = 999
        if fault == "split_gateway" and port == plan.ports["companion"]:
            role = 105
        if fault == "livekit_descendant" and port == plan.ports["livekit"]:
            role = 105
        if fault == "host_descendant" and port == plan.ports["host"]:
            role = 105
        return [("127.0.0.1", role)]

    monkeypatch.setattr(cutover, "_listener_rows", listeners)
    http_checks = []
    def probe(_):
        http_checks.append("http")
        if fault == "stop_during_probe":
            (old / "stop.request").touch()
        if fault == "result_during_probe":
            (old / "result-receipt.private.json").write_text("{}")

    monkeypatch.setattr(cutover, "_require_host_http_ready", probe)
    (old / "host-ready.private.json").write_text('{"version":1,"ready":true,"pid":102}')
    if fault:
        category = {
            "dead_role": "recovery_role_owner",
            "missing_ready": "receipt_file",
            "stop_during_probe": "recovery_owner_stopping",
            "result_during_probe": "recovery_owner_stopping",
        }.get(fault, "endpoint_owner")
        with pytest.raises(ValueError, match=category):
            recovery._live_health(old)
        assert http_checks == (["http"] if fault.endswith("during_probe") else [])
    else:
        recovery._live_health(old)
        assert http_checks == ["http"]


@pytest.mark.parametrize("marker", ["result-receipt.private.json", "stop.request"])
def test_terminal_or_stop_marker_beats_stale_readiness(case, monkeypatch, marker):
    old, _, _, _ = case
    (old / marker).write_text("{}" if marker.endswith("json") else "")
    monkeypatch.setattr(cutover, "_started_at", lambda _: 1)
    with pytest.raises(cutover.PreviewRefusal, match="recovery_owner_stopping"):
        recovery._live_health(old)


@pytest.mark.parametrize(
    "observe", [recovery.status, recovery._await_ready], ids=["status", "restart-wait"]
)
@pytest.mark.parametrize("missing", [None, "api", "companion", "livekit"])
def test_dev_readiness_requires_all_endpoints(case, monkeypatch, observe, missing):
    from dataclasses import replace

    from scripts import rehearse_desktop_mvp

    old, plan, _, _ = case
    dev = replace(plan, readiness_policy="dev_owned_services")
    monkeypatch.setattr(cutover, "_active_plan", lambda _: (dev, {}, old))
    monkeypatch.setattr(cutover, "_started_at", lambda _: 1)
    monkeypatch.setattr(
        rehearse_desktop_mvp,
        "process_table",
        lambda: {
            104: (0, "owner"),
            101: (104, "gateway"),
            102: (104, "host"),
            103: (104, "livekit"),
        },
    )

    def no_listener(_):
        pytest.fail("DEV must not claim kernel listener ownership")

    monkeypatch.setattr(cutover, "_listener_rows", no_listener)
    accepting = {plan.ports[role] for role in ("api", "companion", "livekit") if role != missing}
    monkeypatch.setattr(cutover, "_tcp_accepting", accepting.__contains__)
    monkeypatch.setattr(cutover, "_require_host_http_ready", lambda _: None)
    (old / "host-ready.private.json").write_text('{"version":1,"ready":true,"pid":102}')
    if missing is None:
        assert observe(old) == {
            "category": "ready",
            "ready": True,
            "listener_ownership": "unavailable",
        }
    else:
        with pytest.raises(cutover.PreviewRefusal, match="recovery_endpoint_not_accepting"):
            observe(old)


def test_derived_plan_must_equal_bound_snapshot_except_output(case, monkeypatch):
    old, _, output, events = case
    plan, prepared, profile = cutover._active_plan(old / "active.private.json")
    prepared["plan"]["ports"]["host"] += 10
    monkeypatch.setattr(cutover, "verify_previous_stop", lambda *_: events.append("verified"))
    with pytest.raises(cutover.PreviewRefusal, match="recovery_plan_drift"):
        recovery.restart(old, output)
    assert events == []
