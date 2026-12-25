"""The one Hermes home every preview copy serves: who owns it, and what a start puts in it.

A copy keeps its own inputs. The home they are served from lives beside the saved
conversation and lasts, so archived voice rows, learned skills and memory outlive an update.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from hermes_realtime.archive_claim import settle_archive_claim
from hermes_realtime.integration.voice_tail import parse_voice_tail
from scripts import preview_cutover
from tests.test_preview_cutover import (  # noqa: F401 -- the autouse fixture
    _TAIL,
    _fixture_kokoro_pins,
    _plan,
    _say,
    _state_plan,
    _tree_snapshot,
)
from tests.test_preview_dev_services import dev_service_case  # noqa: F401 -- used by name

_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Windows handles and Jobs")
_SCRIPT = Path(preview_cutover.__file__).resolve()


def _copy(root: Path, name: str, **files: str) -> tuple[Path, str]:
    """One copy's finished home, and the digest its receipt binds the config to."""
    profile = root / name / "input" / "home"
    profile.mkdir(parents=True)
    contents = {
        "config.yaml": json.dumps({"copy": name}), ".env": "API_SERVER_KEY=synthetic",
        "skills/operator/SKILL.md": "operator skill", "plugins/hermes-realtime/plugin.yaml": name,
        ".cache/moonshine/model.bin": "speech asset", "empty-working-folder/": "",
    } | {key.replace("__", "/"): value for key, value in files.items()}
    for relative, text in contents.items():
        path = profile / relative
        if relative.endswith("/"):
            path.mkdir()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return profile, hashlib.sha256((profile / "config.yaml").read_bytes()).hexdigest()


def _contents(home: Path) -> dict[str, str]:
    return {
        path.relative_to(home).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(home.rglob("*")) if path.is_file()
    }


# --- what a start puts in the home -----------------------------------------------------------


def test_a_start_replaces_the_copys_inputs_and_keeps_what_hermes_wrote(tmp_path):
    home = tmp_path / "state" / "hermes-home"
    home.parent.mkdir()
    first, digest = _copy(tmp_path, "one", **{
        "SOUL.md": "first soul", "hooks__old__HOOK.yaml": "dropped later",
        "plugins__dropped__plugin.yaml": "dropped later",
    })
    preview_cutover._install_profile_inputs(first, home, digest)
    assert _contents(home) == {
        ".env": "API_SERVER_KEY=synthetic",
        "SOUL.md": "first soul",
        "config.yaml": '{"copy": "one"}',
        "hooks/old/HOOK.yaml": "dropped later",
        "plugins/dropped/plugin.yaml": "dropped later",
        "plugins/hermes-realtime/plugin.yaml": "one",
    }
    kept = {
        "skills/learned/SKILL.md": "learned", "skills/.usage.json": '{"learned": {}}',
        "memories/MEMORY.md": "remembered", "state.db": "sessions",
        "plugin-data/hermes-realtime/voice-companion.db": "positions",
    }
    # Hermes's own notes about the keys an earlier copy supplied go with them.
    (home / "auth.json").write_text('{"credential_pool": {}}', encoding="utf-8")
    for relative, text in kept.items():
        (home / relative).parent.mkdir(parents=True, exist_ok=True)
        (home / relative).write_text(text, encoding="utf-8")

    second, digest = _copy(tmp_path, "two")
    before = _tree_snapshot(second)
    preview_cutover._install_profile_inputs(second, home, digest)
    assert _contents(home) == kept | {
        ".env": "API_SERVER_KEY=synthetic",
        "config.yaml": '{"copy": "two"}',
        "plugins/hermes-realtime/plugin.yaml": "two",
    }
    assert _tree_snapshot(second) == before


@pytest.mark.parametrize("operation", ["_copy_tree", "_copy_bounded_file", "rmtree"])
@pytest.mark.parametrize("nth", [1, 2, 3])
def test_a_start_killed_while_installing_is_completed_by_the_next(
    tmp_path, monkeypatch, operation, nth
):
    home = tmp_path / "state" / "hermes-home"
    home.parent.mkdir()
    old, digest = _copy(tmp_path, "one", **{"hooks__old__HOOK.yaml": "old", "SOUL.md": "old"})
    preview_cutover._install_profile_inputs(old, home, digest)
    (home / "state.db").write_text("sessions", encoding="utf-8")
    new, digest = _copy(tmp_path, "two", **{"hooks__new__HOOK.yaml": "new"})

    calls = []
    holder: Any = shutil if operation == "rmtree" else preview_cutover
    real = getattr(holder, operation)

    def dies(*arguments: Any, **options: Any) -> Any:
        calls.append(arguments)
        if len(calls) == nth:
            raise KeyboardInterrupt
        return real(*arguments, **options)

    with monkeypatch.context() as patch:
        patch.setattr(holder, operation, dies)
        # A run with fewer of these operations simply finishes.
        with pytest.raises(KeyboardInterrupt) if nth <= (
            {"rmtree": 2, "_copy_tree": 2, "_copy_bounded_file": 4}[operation]
        ) else contextlib.nullcontext():
            preview_cutover._install_profile_inputs(new, home, digest)
    preview_cutover._install_profile_inputs(new, home, digest)
    assert _contents(home) == {
        ".env": "API_SERVER_KEY=synthetic",
        "config.yaml": '{"copy": "two"}',
        "hooks/new/HOOK.yaml": "new",
        "plugins/hermes-realtime/plugin.yaml": "two",
        "state.db": "sessions",
    }


def test_the_installed_config_must_be_the_one_the_run_was_prepared_with(tmp_path):
    home = tmp_path / "hermes-home"
    profile, _ = _copy(tmp_path, "one")
    with pytest.raises(preview_cutover.PreviewRefusal, match="profile_config_copy"):
        preview_cutover._install_profile_inputs(profile, home, "0" * 64)


@_WINDOWS
@pytest.mark.parametrize("name", ["plugins", "hooks"])
def test_a_linked_input_folder_is_refused_and_never_followed(tmp_path, name):
    home = tmp_path / "hermes-home"
    home.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.txt").write_text("kept", encoding="utf-8")
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(home / name), str(outside)],
        check=True, capture_output=True,
    )
    profile, digest = _copy(tmp_path, "one")
    with pytest.raises(preview_cutover.PreviewRefusal, match="archive_home_input"):
        preview_cutover._install_profile_inputs(profile, home, digest)
    assert (outside / "precious.txt").read_text(encoding="utf-8") == "kept"


# --- the copy's skills -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("skills", "others"),
    [
        (None, []), ({}, []), ({"external_dirs": None}, []),
        ({"external_dirs": "C:/shared"}, ["C:/shared"]),
        ({"external_dirs": ["C:/one", "C:/two"], "inline_shell": False}, ["C:/one", "C:/two"]),
    ],
)
def test_native_staging_names_the_copys_skills_as_a_folder_hermes_only_reads(
    tmp_path, skills, others
):
    plan_path, source = _plan(tmp_path)
    config = json.loads((source / "config.yaml").read_text(encoding="utf-8"))
    if skills is not None:
        config["skills"] = skills
    (source / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    plan = preview_cutover.load_plan(plan_path)
    plan.output.mkdir()
    staged = preview_cutover.stage_preflight_profile(plan)
    written = json.loads((staged / "config.yaml").read_text(encoding="utf-8"))["skills"]
    assert written == (skills or {}) | {"external_dirs": [str(staged / "skills"), *others]}
    preview_cutover.verify_profile(plan, staged)


def test_a_copy_may_stand_in_a_folder_named_like_a_runtime_that_is_refused(tmp_path):
    """The staged path is not an operator's choice of runtime; see _operator_values."""
    root = tmp_path / "copilot-acp"
    root.mkdir()
    plan_path, _ = _plan(root)
    plan = preview_cutover.load_plan(plan_path)
    plan.output.mkdir()
    preview_cutover.verify_profile(plan, preview_cutover.stage_preflight_profile(plan))


def test_lookup_staging_names_them_too_and_changes_nothing_else(tmp_path):
    plan_path, source = _plan(tmp_path)
    plan = replace(preview_cutover.load_plan(plan_path), policy_mode="lookup")
    plan.output.mkdir()
    staged = preview_cutover.stage_preflight_profile(plan)
    written = json.loads((staged / "config.yaml").read_text(encoding="utf-8"))
    assert written.pop("skills") == {"external_dirs": [str(staged / "skills")]}
    assert written == json.loads((source / "config.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("skills", [[], "x", {"external_dirs": 3}, {"external_dirs": ["a", 1]}])
def test_a_skills_section_that_cannot_be_read_is_refused(skills):
    with pytest.raises(preview_cutover.PreviewRefusal, match="profile_skills"):
        preview_cutover._staged_config({"skills": skills}, Path("C:/copy/skills"))


def test_a_config_that_json_cannot_hold_is_refused():
    with pytest.raises(preview_cutover.PreviewRefusal, match="profile_config_parse"):
        preview_cutover._staged_config({"when": object()}, Path("C:/copy/skills"))


# --- the claim, settled by the bound runtime -------------------------------------------------


@pytest.mark.asyncio
async def test_each_start_installs_settles_and_says_so_in_one_line(tmp_path, capsys):
    """Two copies in a row through the launcher's own step, over the real bound runtime."""
    one = preview_cutover.load_plan(_state_plan(tmp_path, "one"))
    two = preview_cutover.load_plan(_state_plan(tmp_path, "two"))
    assert one.state_root == two.state_root
    tail = one.state_root / _TAIL
    lasting = one.state_root / "hermes-home"
    one.state_root.mkdir()

    def lines() -> list[dict[str, Any]]:
        return [
            json.loads(line.removeprefix("[voice-preview] "))
            for line in capsys.readouterr().out.splitlines()
        ]

    first, digest = _copy(tmp_path, "one")
    assert preview_cutover._prepare_archive_home(one, first, digest) == lasting
    assert lines() == [{"category": "archive_claim", "state": "no_claim"}]

    # The tail claims a row an earlier copy's own home archived; this home is new.
    await _say(tail, "heard")
    parsed = parse_voice_tail(tail.read_bytes(), max_messages=32, max_item_chars=1024)
    assert parsed is not None and parsed.archive is not None
    document = json.loads(tail.read_bytes())
    document["archive"] |= {"cursor": 0, "outbox": [], "frozen": 0}
    tail.write_text(json.dumps(document), encoding="utf-8")
    second, digest = _copy(tmp_path, "two")
    assert preview_cutover._prepare_archive_home(two, second, digest) == lasting
    assert lines() == [{"category": "archive_claim", "state": "released"}]
    assert (lasting / "config.yaml").read_text(encoding="utf-8") == '{"copy": "two"}'
    assert settle_archive_claim(tail, lasting) == "no_claim"

    # A home nobody can read stops nothing.
    tail.write_text(json.dumps(document), encoding="utf-8")
    (lasting / "state.db").write_text("not a database", encoding="utf-8")
    assert preview_cutover._prepare_archive_home(two, second, digest) == lasting
    assert lines() == [{"category": "archive_claim", "state": "store_missing"}]


def test_the_claim_is_settled_only_by_the_plans_own_runtime(tmp_path, monkeypatch):
    plan = preview_cutover.load_plan(_state_plan(tmp_path))
    plan.state_root.mkdir()
    profile, digest = _copy(tmp_path, "one")
    monkeypatch.setattr(preview_cutover, "_runtime_modules", lambda _plan: (None, None))
    with pytest.raises(preview_cutover.PreviewRefusal, match="archive_claim_import_origin"):
        preview_cutover._prepare_archive_home(
            replace(plan, runtime_target=tmp_path / "another"), profile, digest)


# --- the order inside serve ------------------------------------------------------------------


def test_the_gateway_is_served_from_the_lasting_home_and_the_host_from_the_copy(
    dev_service_case, monkeypatch  # noqa: F811
):
    case = dev_service_case
    homes: dict[str, Path] = {}
    order: list[str] = []

    def record(name: str, answer: Any) -> Callable[..., Any]:
        def call(*arguments: Any) -> Any:
            order.append(name)
            return answer(*arguments)
        return call

    lasting = case.plan.state_root / "hermes-home"
    monkeypatch.setattr(
        preview_cutover, "_prepare_archive_home", record("prepare", lambda *_: lasting))
    for name, function in (
        ("state root", "_require_state_root_available"), ("ports", "_endpoint_snapshot"),
        ("udp ports", "_bound_udp_count"), ("bind", "_require_ports_bindable"),
        ("lock", "_lock_archive_home"),
    ):
        monkeypatch.setattr(
            preview_cutover, function, record(name, getattr(preview_cutover, function)))
    monkeypatch.setattr(
        preview_cutover, "_gateway_environment",
        record("gateway", lambda home, _port: homes.setdefault("gateway", home) and {}))
    monkeypatch.setattr(
        preview_cutover, "_host_environment",
        record("host", lambda _plan, home: homes.setdefault("host", home) and {}))
    assert preview_cutover.serve(case.plan.output / "active.private.json") == 0
    assert homes == {"gateway": lasting, "host": case.profile}
    # An earlier run on the same ports has let go of them before the home can be locked, and
    # nothing is written to the home before it is.
    first = list(dict.fromkeys(order))
    assert first == [
        "state root", "ports", "udp ports", "bind", "lock", "prepare", "gateway", "host",
    ]


@pytest.mark.parametrize("mode", ["native", "lookup"])
def test_only_the_gateway_is_given_the_lock(dev_service_case, monkeypatch, mode):  # noqa: F811
    case = dev_service_case
    plan = replace(case.plan, policy_mode=mode)
    prepared = {"config_sha256": preview_cutover.digest(case.profile / "config.yaml")}
    monkeypatch.setattr(
        preview_cutover, "_active_plan", lambda _path: (plan, prepared, case.profile))
    monkeypatch.setattr(
        preview_cutover, "_gateway_manifest", lambda _plan: plan.output / "manifest.json")
    monkeypatch.setattr(preview_cutover, "_lock_archive_home", lambda _plan: 4242)
    assert preview_cutover.serve(plan.output / "active.private.json") == 0
    assert case.state["inherited"] == {"gateway": 4242, "livekit": None, "host": None}


def test_all_six_home_variables_move_together():
    home = Path("C:/state/hermes-home")
    environment = preview_cutover._gateway_environment(home, 49001)
    names = {"HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "HERMES_HOME", "CODEX_HOME"}
    assert {name for name, value in environment.items() if value == str(home)} == names


@_WINDOWS
def test_a_run_that_cannot_have_the_home_is_not_used_up(dev_service_case):  # noqa: F811
    import _winapi

    plan = dev_service_case.plan
    plan.state_root.mkdir(exist_ok=True)
    held = _winapi.CreateFile(
        str(plan.state_root / "hermes-home.lock"), _winapi.GENERIC_READ, 0, 0, 4, 0, 0)
    before = _tree_snapshot(plan.output)
    try:
        with pytest.raises(preview_cutover.PreviewRefusal, match="archive_home_held"):
            preview_cutover.serve(plan.output / "active.private.json")
    finally:
        _winapi.CloseHandle(held)
    assert _tree_snapshot(plan.output) == before
    assert not (plan.state_root / "hermes-home").exists()
    assert preview_cutover.serve(plan.output / "active.private.json") == 0


# --- the lock, with real processes -----------------------------------------------------------

_OWNER = """
import subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
root, script, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(script.parents[1]))
from scripts import preview_cutover
from scripts.rehearse_desktop_mvp import Containment
try:
    preview_cutover._lock_archive_home(SimpleNamespace(state_root=root))
except preview_cutover.PreviewRefusal as refusal:
    print(refusal.args[0], flush=True)
    raise SystemExit(3)
if mode == "lock":
    print("locked", flush=True)
    sys.stdin.readline()
    raise SystemExit(0)
job = Containment()
# A gateway and a child of its own, which only the Job ends.
child = "import subprocess,sys,time;" \\
    "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(600)']);" \\
    "print(child.pid,flush=True);time.sleep(600)"
gateway = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True)
print(gateway.pid, gateway.stdout.readline().strip(), flush=True)
time.sleep(600)
"""


def _owner(tmp_path: Path, mode: str) -> subprocess.Popen[str]:
    program = tmp_path / "owner.py"
    program.write_text(_OWNER, encoding="utf-8")
    return _python(program, tmp_path / "state", _SCRIPT, mode)


def _python(program: Path, *arguments: object) -> subprocess.Popen[str]:
    # The base interpreter: a virtual environment's launcher is a second process, and
    # ending it would not end the owner.
    environment = os.environ | {"PYTHONPATH": os.pathsep.join(
        path for path in sys.path if path.endswith("site-packages") or path.endswith("src"))}
    return subprocess.Popen(
        [sys._base_executable, "-B", str(program), *map(str, arguments)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=environment,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _said(process: subprocess.Popen[str]) -> str:
    assert process.stdout is not None
    return process.stdout.readline().strip()


@pytest.fixture
def owners(tmp_path: Path) -> Iterator[Callable[[str], subprocess.Popen[str]]]:
    started: list[subprocess.Popen[str]] = []

    def start(mode: str) -> subprocess.Popen[str]:
        started.append(_owner(tmp_path, mode))
        return started[-1]

    try:
        yield start
    finally:
        for process in started:
            process.kill()
            process.wait(timeout=30)
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    stream.close()


@_WINDOWS
def test_of_two_starts_at_once_exactly_one_gets_the_home(tmp_path, owners):
    both = [owners("lock"), owners("lock")]
    answers = sorted(_said(process) for process in both)
    assert answers == ["archive_home_held", "locked"]
    # An owner that ends any way at all gives it back.
    for process in both:
        process.kill()
        process.wait(timeout=30)
    assert _said(owners("lock")) == "locked"


def _started(pid: int) -> int | None:
    from scripts.rehearse_desktop_mvp import started_at

    return started_at(pid)


def _ended(pid: int) -> None:
    deadline = time.monotonic() + 60
    while _started(pid) is not None:
        assert time.monotonic() < deadline
        time.sleep(0.02)


@_WINDOWS
def test_a_killed_owner_gives_the_home_back_and_leaves_nothing_running(tmp_path, owners):
    owner = owners("serves")
    started = [int(pid) for pid in _said(owner).split()]
    assert len(started) == 2 and all(_started(pid) is not None for pid in started)
    assert _said(owners("lock")) == "archive_home_held"
    owner.kill()
    owner.wait(timeout=30)
    assert _said(owners("lock")) == "locked"
    # The Job ends what the owner started; when it is gone is Windows's to say.
    for pid in started:
        _ended(pid)


# Started through a virtual environment's launcher, as the real gateway is: two processes.
_CHILD = """
import os, sqlite3, sys, time
from pathlib import Path
name, until, database = sys.argv[1:]
print(name, os.getpid(), flush=True)
while not Path(until).exists():
    time.sleep(0.01)
if database != "-":
    sqlite3.connect(database).execute("CREATE TABLE late (x)")
"""

_SERVING = """
import os, sys, time
from pathlib import Path
from types import SimpleNamespace
root, script, python, work = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
sys.path.insert(0, str(script.parents[1]))
from scripts import preview_cutover
from scripts.lookup_backend_logs import CappedProcesses
from scripts.rehearse_desktop_mvp import Processes
lock = preview_cutover._lock_archive_home(SimpleNamespace(state_root=root))
processes = CappedProcesses(Processes(work), work)
def child(name, database, **options):
    processes.spawn(name, [python, "-I", "-B", str(work / "child.py"), name,
                           str(work / (name + ".go")), database],
                    env=dict(os.environ), log=None, **options)
    log = work / (name + ".private.log")
    while name + " " not in (log.read_text() if log.exists() else ""):
        time.sleep(0.01)
child("gateway", str(root / "hermes-home" / "state.db"), inherit=lock)
child("other", "-")
print(*(process.pid for process in processes.roots.values()), flush=True)
time.sleep(600)
"""


@_WINDOWS
def test_a_gateway_that_outlives_a_killed_owner_still_holds_the_home(
    dev_service_case, monkeypatch, tmp_path  # noqa: F811
):
    """No Job ends it here, and it has no port and no open file: only the lock speaks for it."""
    plan = dev_service_case.plan
    lasting = plan.state_root / "hermes-home"
    plan.state_root.mkdir(exist_ok=True)
    first, digest = _copy(tmp_path, "one")
    preview_cutover._install_profile_inputs(first, lasting, digest)
    second, second_digest = _copy(tmp_path, "two")

    def prepare(*_arguments: Any) -> Path:
        preview_cutover._install_profile_inputs(second, lasting, second_digest)
        return lasting

    monkeypatch.setattr(preview_cutover, "_prepare_archive_home", prepare)
    work = tmp_path / "work"
    work.mkdir()
    (work / "child.py").write_text(_CHILD, encoding="utf-8")
    (work / "owner.py").write_text(_SERVING, encoding="utf-8")
    owner = _python(work / "owner.py", plan.state_root, _SCRIPT, sys.executable, work)
    try:
        gateway, other = (int(pid) for pid in _said(owner).split())
        owner.kill()
        owner.wait(timeout=30)
        before = _tree_snapshot(lasting)
        with pytest.raises(preview_cutover.PreviewRefusal, match="archive_home_held"):
            preview_cutover.serve(plan.output / "active.private.json")
        assert _started(gateway) is not None
        assert _tree_snapshot(lasting) == before
        assert not (lasting / "state.db").exists()

        (work / "gateway.go").write_text("", encoding="utf-8")
        _ended(gateway)
        assert (lasting / "state.db").exists()
        # The other child lives on, and does not hold the home.
        assert _started(other) is not None
        assert preview_cutover.serve(plan.output / "active.private.json") == 0
        assert (lasting / "config.yaml").read_text(encoding="utf-8") == '{"copy": "two"}'
    finally:
        for name in ("gateway.go", "other.go"):
            (work / name).write_text("", encoding="utf-8")
        owner.kill()
        owner.wait(timeout=30)
        for stream in (owner.stdin, owner.stdout):
            if stream is not None:
                stream.close()
    _ended(other)


@_WINDOWS
@pytest.mark.parametrize("starts", [True, False])
def test_the_lock_can_be_inherited_only_while_the_gateway_starts(tmp_path, starts):
    from types import SimpleNamespace

    from scripts.lookup_backend_logs import CappedProcesses

    owner = SimpleNamespace(roots={}, _record=lambda: None)
    processes = CappedProcesses(owner, tmp_path)
    with (tmp_path / "lock").open("w") as stream:
        import msvcrt

        handle = msvcrt.get_osfhandle(stream.fileno())
        command = [sys.executable if starts else str(tmp_path / "absent.exe"), "-c", "pass"]
        with contextlib.nullcontext() if starts else pytest.raises(FileNotFoundError):
            processes.spawn(
                "gateway", command, env=dict(os.environ), log=None, inherit=handle
            ).wait(timeout=30)
        assert os.get_handle_inheritable(handle) is False
    for process in processes._pipes:
        processes._drainers.pop().join(timeout=30)
        process.stdout.close()


@_WINDOWS
@pytest.mark.parametrize(
    ("fault", "category"),
    [("home_is_a_file", "archive_home_directory"), ("home_is_a_link", "archive_home_directory"),
     ("lock_is_a_directory", "archive_home_lock_file")],
)
def test_a_home_or_lock_that_is_not_plain_is_refused(tmp_path, fault, category):
    from types import SimpleNamespace

    root = tmp_path / "state"
    root.mkdir()
    if fault == "home_is_a_file":
        (root / "hermes-home").write_text("", encoding="utf-8")
    elif fault == "home_is_a_link":
        (tmp_path / "elsewhere").mkdir()
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(root / "hermes-home"), str(tmp_path / "elsewhere")],
            check=True, capture_output=True,
        )
    else:
        (root / "hermes-home.lock").mkdir()
    with pytest.raises(preview_cutover.PreviewRefusal, match=category):
        preview_cutover._lock_archive_home(SimpleNamespace(state_root=root))
