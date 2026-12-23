import hashlib
import io
import json
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def _python_docker():
    from scripts.qualification_linux_producer import _Docker

    docker = object.__new__(_Docker)
    docker.executable = sys.executable
    return docker


def _input(tmp_path: Path) -> Path:
    from scripts import qualification_linux_worker as worker

    wheel = run_path(str(Path.cwd() / "tests/test_qualification_wheelhouse.py"))["wheel"]
    dependency_name, dependency = wheel("synthetic_base")
    direct_name, direct = wheel("hermes_realtime", "0.0.3", requires=("synthetic-base==1.0",))
    root = tmp_path / "input"
    values = {
        "linux-runtime/requirements.txt": (
            f"synthetic-base==1.0 --hash=sha256:{_sha(dependency)}\n"
        ).encode(),
        "linux-runtime/constraints.txt": b"# No additional constraints\n",
        "linux-runtime/wheels/" + dependency_name: dependency,
        "candidate/" + direct_name: direct,
    }
    for relative, raw in values.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    def ref(role: str, relative: str) -> dict[str, object]:
        raw = values[relative]
        return {
            "role": role,
            "relativePath": relative,
            "basename": Path(relative).name,
            "sha256": _sha(raw),
            "bytes": len(raw),
        }

    manifest = {
        "schemaVersion": 1,
        "purpose": "realtime_linux_runtime",
        "pythonVersion": "3.11.16",
        "platform": "linux_x86_64",
        "requirements": ref("requirements", "linux-runtime/requirements.txt"),
        "constraints": ref("constraints", "linux-runtime/constraints.txt"),
        "wheels": [ref("wheel", "linux-runtime/wheels/" + dependency_name)],
    }
    manifest_path = root / worker._MANIFEST
    manifest_path.write_bytes(_canonical(manifest))
    archive_path = root / worker._ARCHIVE
    archive_path.parent.mkdir(parents=True)
    archive = io.BytesIO()
    sources = {
        "scripts/qualification_linux_worker.py": Path(worker.__file__).read_bytes(),
        "scripts/qualification_linux_producer.py": Path(worker.__file__)
        .with_name("qualification_linux_producer.py")
        .read_bytes(),
        "scripts/release_gate.py": Path(__file__).resolve().parents[1]
        .joinpath("scripts/release_gate.py").read_bytes(),
        ".github/workflows/release-gates.yml": b"name: release-gates\n",
        "uv.lock": b"version = 1\n",
    }
    with tarfile.open(fileobj=archive, mode="w:") as bundle:
        for relative, raw in sources.items():
            info = tarfile.TarInfo(worker._PREFIX + relative)
            info.size = len(raw)
            bundle.addfile(info, io.BytesIO(raw))
    archive_path.write_bytes(archive.getvalue())
    return root


class _FakeDocker:
    def __init__(self, *, cleanup_fails: bool = False) -> None:
        self.events: list[str] = []
        self.cleanup_fails = cleanup_fails

    def admit_image(self, metadata) -> None:
        self.events.append("image")

    def create_volume(self, name: str) -> None:
        self.events.append("volume")

    def run_owned(self, spec) -> None:
        self.events.append("observe" if spec.volume_read_only else "install")
        if spec.output_root is not None:
            from scripts import qualification_linux_worker as worker

            archive, workflow, lock = worker._source_binding(spec.input_root)
            value = {
                "version": 1,
                "sourceArchiveSha256": archive,
                "workflowSha256": workflow,
                "sourceLockSha256": lock,
                "runtime": {
                    "pythonVersion": "3.11.16",
                    "soabi": "cpython-311-x86_64-linux-gnu",
                    "extSuffix": ".cpython-311-x86_64-linux-gnu.so",
                    "multiarch": "x86_64-linux-gnu",
                    "glibc": "2.36",
                    "interpreterSha256": "8" * 64,
                    "stdlibInventorySha256": "9" * 64,
                },
                "installation": {
                    "installedInventorySha256": "a" * 64,
                    "installedFileCount": 101,
                    "importOriginCount": 12,
                    "nullCapturePassed": True,
                },
            }
            (spec.output_root / "observation.json").write_bytes(_canonical(value))

    def remove_volume(self, name: str) -> None:
        self.events.append("remove")

    def require_absent(self, containers, volume: str) -> None:
        self.events.append("absent")
        if self.cleanup_fails:
            raise ValueError("cleanup absent observation failed")

    def cleanup(self, containers, volume: str) -> None:
        self.events.append("cleanup")


def _image():
    return SimpleNamespace(
        image_reference="docker.io/library/python@sha256:" + "1" * 64,
        python_version="3.11.16",
        config_sha256="2" * 64,
        layer_sha256s=("3" * 64,),
        layer_diff_sha256s=("4" * 64,),
        compressed_bytes=123,
    )


def test_controller_mints_only_after_two_owned_invocations_and_cleanup(tmp_path, monkeypatch):
    from scripts import qualification_linux_producer as producer
    from scripts.qualification_linux_receipt import parse_linux_receipt_payload

    root = _input(tmp_path)
    output = tmp_path / "receipt.json"
    docker = _FakeDocker()
    monkeypatch.setattr(producer.images, "linux_image_metadata", lambda value: _image())
    monkeypatch.setattr(
        producer, "_git", lambda root, *args: "b" * 40 if args[-1] == "HEAD" else "c" * 40
    )
    monkeypatch.setattr(producer, "_owned_output_identity", lambda path: (1001, 1001))
    monkeypatch.setenv("HERMES_CANDIDATE_HEAD", "b" * 40)
    monkeypatch.setenv("GITHUB_REPOSITORY_ID", "1351392603")
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    producer._produce(root, Path.cwd(), output, docker, object())
    payload = parse_linux_receipt_payload(output.read_bytes())
    assert docker.events == ["image", "volume", "install", "observe", "remove", "absent"]
    assert payload.cleanup_removed is True and payload.run_id == 42


def test_cleanup_failure_cannot_mint_receipt(tmp_path, monkeypatch):
    from scripts import qualification_linux_producer as producer

    root = _input(tmp_path)
    output = tmp_path / "receipt.json"
    docker = _FakeDocker(cleanup_fails=True)
    monkeypatch.setattr(producer.images, "linux_image_metadata", lambda value: _image())
    monkeypatch.setattr(
        producer, "_git", lambda root, *args: "b" * 40 if args[-1] == "HEAD" else "c" * 40
    )
    monkeypatch.setattr(producer, "_owned_output_identity", lambda path: (1001, 1001))
    monkeypatch.setenv("HERMES_CANDIDATE_HEAD", "b" * 40)
    with pytest.raises(ValueError, match="cleanup"):
        producer._produce(root, Path.cwd(), output, docker, object())
    assert not output.exists() and docker.events[-1] == "cleanup"


def test_docker_runner_preserves_bounded_output_and_nonzero_policy():
    docker = _python_docker()
    script = (
        "import os,sys;"
        "os.write(1,b'bounded stdout\\n');"
        "os.write(2,b'bounded stderr\\n');"
        "sys.exit(int(sys.argv[1]))"
    )
    normal = docker._run("-c", script, "0")
    assert normal.stdout == "bounded stdout\n"
    assert normal.stderr == "bounded stderr\n"
    assert normal.returncode == 0

    nonzero = docker._run("-c", script, "7", check=False)
    assert nonzero.stdout == "bounded stdout\n"
    assert nonzero.stderr == "bounded stderr\n"
    assert nonzero.returncode == 7
    with pytest.raises(ValueError, match="^owned Docker operation failed$") as stopped:
        docker._run("-c", script, "7")
    assert "bounded" not in str(stopped.value)

    with pytest.raises(ValueError, match="^owned Docker output differs$") as stopped:
        docker._run("-c", "import os;os.write(1,b'private-\\xff-output')")
    assert "private" not in str(stopped.value)


_SENTINEL = "private-sentinel-image-ref/credential"


def _docker_markers(capsys) -> list[dict[str, object]]:
    lines = capsys.readouterr().out.splitlines()
    assert all(line.startswith("[linux-docker] ") for line in lines)
    assert all(_SENTINEL not in line for line in lines)
    return [json.loads(line.removeprefix("[linux-docker] ")) for line in lines]


def test_docker_runner_marks_a_nonzero_exit_without_output_content(capsys):
    script = (
        "import os,sys;"
        f"os.write(1,b'out-{_SENTINEL}');"
        f"os.write(2,b'err-{_SENTINEL}!!');"
        "sys.exit(9)"
    )
    with pytest.raises(ValueError, match="^owned Docker operation failed$"):
        _python_docker()._run("-c", script)
    assert _docker_markers(capsys) == [
        {
            "category": "nonzero_exit",
            "exitStatus": 9,
            "operation": "other",
            "stderrBytes": len(_SENTINEL) + 6,
            "stdoutBytes": len(_SENTINEL) + 4,
            "version": 1,
        }
    ]


def test_docker_runner_marks_a_timeout(tmp_path, monkeypatch, capsys):
    from scripts import qualification_linux_producer as producer

    written, since = tmp_path / "written", []

    def clock() -> float:
        # A slow start must not use up the budget: time passes once the output is out.
        if not since and not written.exists():
            return 0.0
        since.append(time.monotonic())
        return since[-1] - since[0]

    monkeypatch.setattr(producer, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(producer, "_DOCKER_TIMEOUT_SECONDS", 1.0, raising=False)
    monkeypatch.setattr(producer, "_DOCKER_CLEANUP_RESERVE_SECONDS", 0.5, raising=False)
    script = (
        f"import os,sys,time;os.write(2,b'{_SENTINEL}');"
        "open(sys.argv[1],'x').close();time.sleep(30)"
    )
    with pytest.raises(ValueError, match="^owned Docker operation timed out$"):
        _python_docker()._run("-c", script, str(written))
    (marker,) = _docker_markers(capsys)
    assert marker["category"] == "timeout"
    assert marker["operation"] == "other"
    assert marker["stderrBytes"] == len(_SENTINEL)


def test_docker_runner_marks_output_overflow(capsys):
    script = f"import os;os.write(2,b'{_SENTINEL}');[os.write(1,b'x'*65536) for _ in range(257)]"
    with pytest.raises(ValueError, match="^owned Docker output exceeds its bound$"):
        _python_docker()._run("-c", script)
    (marker,) = _docker_markers(capsys)
    assert marker["category"] == "output_overflow"
    assert marker["stdoutBytes"] == 16 * 1024**2 + 1


def test_docker_runner_marks_undecodable_output_without_its_content(capsys):
    script = f"import os;os.write(2,b'{_SENTINEL}');os.write(1,b'bad-\\xff-out')"
    with pytest.raises(ValueError, match="^owned Docker output differs$"):
        _python_docker()._run("-c", script)
    assert _docker_markers(capsys) == [
        {
            "category": "output_decode",
            "exitStatus": 0,
            "operation": "other",
            "stderrBytes": len(_SENTINEL),
            "stdoutBytes": 9,
            "version": 1,
        }
    ]


def test_docker_runner_marks_a_lifecycle_failure_before_any_process(monkeypatch, capsys):
    from scripts import qualification_linux_producer as producer

    def refuse(*args, **kwargs):
        raise OSError(_SENTINEL)

    monkeypatch.setattr(producer.subprocess, "Popen", refuse)
    with pytest.raises(ValueError, match="^owned Docker operation failed$"):
        _python_docker()._run("pull", _SENTINEL)
    assert _docker_markers(capsys) == [
        {
            "category": "lifecycle",
            "exitStatus": None,
            "operation": "pull",
            "stderrBytes": 0,
            "stdoutBytes": 0,
            "version": 1,
        }
    ]


def test_docker_runner_emits_no_marker_for_success_or_unchecked_nonzero(capsys):
    docker = _python_docker()
    docker._run("-c", f"import os;os.write(2,b'{_SENTINEL}')")
    docker._run("-c", "import sys;sys.exit(3)", check=False)
    assert capsys.readouterr().out == ""


def test_docker_marker_operation_comes_only_from_a_fixed_allowlist(capsys):
    from scripts.qualification_linux_producer import _docker_refusal_marker

    for arguments in (("pull", _SENTINEL), (_SENTINEL, "pull"), ()):
        _docker_refusal_marker(arguments, "nonzero_exit", 1, 0, 0)
    assert [marker["operation"] for marker in _docker_markers(capsys)] == [
        "pull",
        "other",
        "other",
    ]


@pytest.mark.parametrize(
    ("descriptor", "chunks"),
    [(1, 256), (2, 16)],
)
def test_docker_runner_accepts_output_at_the_exact_bound(descriptor, chunks):
    result = _python_docker()._run(
        "-c",
        "import os,sys\n"
        "for _ in range(int(sys.argv[1])):\n"
        f"    os.write({descriptor},b'x'*65536)\n",
        str(chunks),
    )
    selected = result.stdout if descriptor == 1 else result.stderr
    other = result.stderr if descriptor == 1 else result.stdout
    assert len(selected.encode()) == chunks * 65536
    assert other == ""


@pytest.mark.parametrize(
    ("descriptor", "chunks"),
    [(1, 257), (2, 17)],
)
def test_docker_runner_stops_and_reaps_on_output_overflow(
    tmp_path, monkeypatch, descriptor, chunks
):
    from scripts import qualification_linux_producer as producer

    marker = tmp_path / "child-survived.txt"
    processes = []
    original = producer.subprocess.Popen

    def record(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(producer.subprocess, "Popen", record)
    script = (
        "import os,sys,time,pathlib\n"
        "for _ in range(int(sys.argv[2])):\n"
        f"    os.write({descriptor},b'x'*65536)\n"
        "time.sleep(2)\n"
        "pathlib.Path(sys.argv[1]).write_text('survived')\n"
    )
    with pytest.raises(ValueError, match="^owned Docker output exceeds its bound$"):
        _python_docker()._run("-c", script, str(marker), str(chunks))
    assert len(processes) == 1 and processes[0].poll() is not None
    assert not marker.exists()


def test_docker_runner_stops_and_reaps_at_one_bounded_deadline(tmp_path, monkeypatch):
    from scripts import qualification_linux_producer as producer

    marker = tmp_path / "timed-out-child-survived.txt"
    processes = []
    original = producer.subprocess.Popen

    def record(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(producer.subprocess, "Popen", record)
    monkeypatch.setattr(producer, "_DOCKER_TIMEOUT_SECONDS", 1.0, raising=False)
    monkeypatch.setattr(producer, "_DOCKER_CLEANUP_RESERVE_SECONDS", 0.5, raising=False)
    script = (
        "import sys,time,pathlib;"
        "time.sleep(3);"
        "pathlib.Path(sys.argv[1]).write_text('survived')"
    )
    with pytest.raises(ValueError, match="^owned Docker operation timed out$"):
        _python_docker()._run("-c", script, str(marker))
    assert len(processes) == 1 and processes[0].poll() is not None
    assert not marker.exists()


def test_docker_runner_kills_and_reaps_when_termination_does_not_stop_child(
    tmp_path, monkeypatch
):
    from scripts import qualification_linux_producer as producer

    marker = tmp_path / "termination-ignored.txt"
    processes = []
    wrappers = []
    original = producer.subprocess.Popen

    class _TerminationIgnored:
        def __init__(self, process):
            self.process = process
            self.terminate_calls = 0
            self.kill_calls = 0

        def __getattr__(self, name):
            return getattr(self.process, name)

        def terminate(self):
            self.terminate_calls += 1

        def kill(self):
            self.kill_calls += 1
            self.process.kill()

    def ignore_termination(*args, **kwargs):
        process = original(*args, **kwargs)
        wrapper = _TerminationIgnored(process)
        processes.append(process)
        wrappers.append(wrapper)
        return wrapper

    monkeypatch.setattr(producer.subprocess, "Popen", ignore_termination)
    monkeypatch.setattr(producer, "_DOCKER_TIMEOUT_SECONDS", 5.0, raising=False)
    monkeypatch.setattr(producer, "_DOCKER_CLEANUP_RESERVE_SECONDS", 2.0, raising=False)
    script = (
        "import os,sys,time,pathlib\n"
        "for _ in range(17):\n"
        "    os.write(2,b'x'*65536)\n"
        "time.sleep(5)\n"
        "pathlib.Path(sys.argv[1]).write_text('survived')\n"
    )
    with pytest.raises(ValueError, match="^owned Docker output exceeds its bound$"):
        _python_docker()._run("-c", script, str(marker))
    assert len(processes) == len(wrappers) == 1
    assert wrappers[0].terminate_calls == wrappers[0].kill_calls == 1
    assert processes[0].poll() is not None
    assert not marker.exists()


@pytest.mark.parametrize("control_interruption", [True, False])
def test_docker_runner_reaps_before_resolving_monitor_failure(
    tmp_path, monkeypatch, control_interruption
):
    from scripts import qualification_linux_producer as producer

    marker = tmp_path / "interrupted-child-survived.txt"
    failure = (
        KeyboardInterrupt("synthetic monitor interruption")
        if control_interruption
        else RuntimeError("private monitor failure sentinel")
    )
    processes = []
    original = producer.subprocess.Popen

    class _InterruptedPoll:
        def __init__(self, process):
            self.process = process
            self.interrupted = False

        def __getattr__(self, name):
            return getattr(self.process, name)

        def poll(self):
            if not self.interrupted:
                self.interrupted = True
                raise failure
            return self.process.poll()

    def interrupt_poll(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return _InterruptedPoll(process)

    monkeypatch.setattr(producer.subprocess, "Popen", interrupt_poll)
    script = (
        "import sys,time,pathlib;"
        "time.sleep(2);"
        "pathlib.Path(sys.argv[1]).write_text('survived')"
    )
    try:
        expected = KeyboardInterrupt if control_interruption else ValueError
        with pytest.raises(expected) as stopped:
            _python_docker()._run("-c", script, str(marker))
        if control_interruption:
            assert stopped.value is failure
        else:
            assert str(stopped.value) == "owned Docker operation failed"
            assert "private monitor failure sentinel" not in str(stopped.value)
        assert len(processes) == 1 and processes[0].poll() is not None
        assert not marker.exists()
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


def test_docker_runner_retries_cleanup_after_wait_interruption(tmp_path, monkeypatch):
    from scripts import qualification_linux_producer as producer

    marker = tmp_path / "cleanup-interrupted-child-survived.txt"
    interruption = KeyboardInterrupt("synthetic cleanup interruption")
    processes = []
    wrappers = []
    original = producer.subprocess.Popen

    class _WaitInterrupted:
        def __init__(self, process):
            self.process = process
            self.interrupted = False
            self.kill_calls = 0

        def __getattr__(self, name):
            return getattr(self.process, name)

        def terminate(self):
            pass

        def wait(self, timeout=None):
            if not self.interrupted:
                self.interrupted = True
                raise interruption
            return self.process.wait(timeout=timeout)

        def kill(self):
            self.kill_calls += 1
            self.process.kill()

    def interrupt_wait(*args, **kwargs):
        process = original(*args, **kwargs)
        wrapper = _WaitInterrupted(process)
        processes.append(process)
        wrappers.append(wrapper)
        return wrapper

    monkeypatch.setattr(producer.subprocess, "Popen", interrupt_wait)
    monkeypatch.setattr(producer, "_DOCKER_TIMEOUT_SECONDS", 5.0, raising=False)
    monkeypatch.setattr(producer, "_DOCKER_CLEANUP_RESERVE_SECONDS", 2.0, raising=False)
    script = (
        "import os,sys,time,pathlib\n"
        "for _ in range(17):\n"
        "    os.write(2,b'x'*65536)\n"
        "time.sleep(5)\n"
        "pathlib.Path(sys.argv[1]).write_text('survived')\n"
    )
    try:
        with pytest.raises(KeyboardInterrupt) as stopped:
            _python_docker()._run("-c", script, str(marker))
        assert stopped.value is interruption
        assert len(processes) == len(wrappers) == 1
        assert wrappers[0].interrupted and wrappers[0].kill_calls == 1
        assert processes[0].poll() is not None
        assert not marker.exists()
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


def test_docker_runner_reaps_before_propagating_reader_start_failure(tmp_path, monkeypatch):
    from scripts import qualification_linux_producer as producer

    marker = tmp_path / "reader-start-failure-child-survived.txt"
    failure = RuntimeError("synthetic reader start failure")
    processes = []
    original_popen = producer.subprocess.Popen

    class _UnstartedReader:
        ident = None

        def __init__(self, **kwargs):
            pass

        def start(self):
            raise failure

        def is_alive(self):
            return False

    def record(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(producer.subprocess, "Popen", record)
    monkeypatch.setattr(producer.threading, "Thread", _UnstartedReader)
    script = (
        "import sys,time,pathlib;"
        "time.sleep(2);"
        "pathlib.Path(sys.argv[1]).write_text('survived')"
    )
    try:
        with pytest.raises(ValueError, match="^owned Docker operation failed$") as stopped:
            _python_docker()._run("-c", script, str(marker))
        assert "synthetic reader start failure" not in str(stopped.value)
        assert len(processes) == 1 and processes[0].poll() is not None
        assert not marker.exists()
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


def test_docker_specs_make_inputs_and_observed_installation_read_only(tmp_path):
    from scripts.qualification_linux_producer import _ContainerSpec, _Docker

    spec = _ContainerSpec(
        "observe",
        "image@sha256:digest",
        ("python", "worker.py"),
        tmp_path,
        tmp_path,
        "volume",
        True,
        tmp_path,
        (1001, 1002),
    )
    arguments = _Docker._create_arguments(object.__new__(_Docker), spec)
    assert "--read-only" in arguments and "--network" in arguments
    assert arguments[arguments.index("--user") + 1] == "1001:1002"
    assert f"type=bind,source={tmp_path},target=/input,readonly" in arguments
    assert "type=volume,source=volume,target=/installation,readonly" in arguments
    assert "/tmp:rw,nosuid,nodev,noexec,size=268435456,mode=1777" in arguments
    assert "/scratch:rw,nosuid,nodev,noexec,size=67108864,mode=700,uid=1001,gid=1002" in arguments

    malformed = _ContainerSpec(
        "observe",
        "image@sha256:digest",
        ("python", "worker.py"),
        tmp_path,
        tmp_path,
        "volume",
        True,
        tmp_path,
        (1001, 1002, 1003),
    )
    with pytest.raises(ValueError, match="container user differs"):
        _Docker._create_arguments(object.__new__(_Docker), malformed)


def test_observer_identity_is_the_exact_fresh_output_owner(tmp_path, monkeypatch):
    from scripts import qualification_linux_producer as producer

    observed = SimpleNamespace(
        st_mode=producer.stat.S_IFDIR | 0o700,
        st_uid=1001,
        st_gid=1002,
    )
    monkeypatch.setattr(producer.os, "lstat", lambda path: observed)
    monkeypatch.setattr(producer.os, "geteuid", lambda: observed.st_uid, raising=False)
    monkeypatch.setattr(producer.os, "getegid", lambda: observed.st_gid, raising=False)
    assert producer._owned_output_identity(tmp_path) == (observed.st_uid, observed.st_gid)

    monkeypatch.setattr(producer.os, "geteuid", lambda: observed.st_uid + 1)
    with pytest.raises(ValueError, match="owner differs"):
        producer._owned_output_identity(tmp_path)


def test_official_image_reference_accepts_only_docker_native_normalizations():
    from scripts.qualification_linux_producer import _repo_digest_matches

    digest = "1" * 64
    assert _repo_digest_matches(["python@sha256:" + digest], digest)
    assert _repo_digest_matches(["docker.io/library/python@sha256:" + digest], digest)
    assert not _repo_digest_matches(["publisher.invalid/python@sha256:" + digest], digest)
    assert not _repo_digest_matches(["python@sha256:" + "2" * 64], digest)


def test_container_observation_binds_complete_mount_identity(tmp_path):
    from scripts.qualification_linux_producer import _ContainerSpec, _Docker

    input_root = tmp_path / "input"
    source_root = tmp_path / "source"
    output_root = tmp_path / "output"
    spec = _ContainerSpec(
        "observe",
        "image@sha256:digest",
        ("python", "worker.py"),
        input_root,
        source_root,
        "owned-volume",
        True,
        output_root,
        (1001, 1002),
    )
    row = {
        "Id": "identifier",
        "Name": "/observe",
        "Config": {"Image": spec.image, "Cmd": list(spec.command), "User": "1001:1002"},
        "HostConfig": {
            "ReadonlyRootfs": True,
            "NetworkMode": "none",
            "CapDrop": ["ALL"],
            "PidsLimit": 256,
            "SecurityOpt": ["no-new-privileges"],
            "Tmpfs": {
                "/tmp": "rw,nosuid,nodev,noexec,size=268435456,mode=1777",
                "/scratch": "rw,nosuid,nodev,noexec,size=67108864,mode=700,uid=1001,gid=1002",
            },
        },
        "Mounts": [
            {"Type": "bind", "Source": str(input_root), "Destination": "/input", "RW": False},
            {"Type": "bind", "Source": str(source_root), "Destination": "/source", "RW": False},
            {"Type": "volume", "Name": "owned-volume", "Destination": "/installation", "RW": False},
            {"Type": "bind", "Source": str(output_root), "Destination": "/output", "RW": True},
        ],
    }
    docker = object.__new__(_Docker)
    docker._run = lambda *arguments: SimpleNamespace(stdout=json.dumps([row]))
    docker._validate_container("identifier", spec)
    row["Mounts"][0]["Source"] = str(tmp_path / "substitute")
    with pytest.raises(ValueError, match="mounts"):
        docker._validate_container("identifier", spec)
    row["Mounts"][0]["Source"] = str(input_root)
    row["Config"]["User"] = "1001:1003"
    with pytest.raises(ValueError, match="configuration"):
        docker._validate_container("identifier", spec)


def test_cleanup_absence_requires_successful_daemon_inventory():
    from scripts.qualification_linux_producer import _Docker

    docker = object.__new__(_Docker)
    docker._run = lambda *arguments: SimpleNamespace(stdout="")
    docker.require_absent(("first", "second"), "volume")

    def unavailable(*arguments):
        raise ValueError("owned Docker operation failed")

    docker._run = unavailable
    with pytest.raises(ValueError, match="Docker operation"):
        docker.require_absent(("first", "second"), "volume")


def test_owned_observation_failure_surfaces_only_closed_stage_and_cleans_up(tmp_path):
    from scripts import qualification_linux_producer as producer

    output = tmp_path / "output"
    output.mkdir()
    (output / producer.worker._FAILURE).write_bytes(
        b'{"stage":"candidate_imports","version":1}\n'
    )
    spec = producer._ContainerSpec(
        "observe",
        "image@sha256:digest",
        ("python", "worker.py"),
        tmp_path,
        tmp_path,
        "volume",
        True,
        output,
        (1001, 1002),
    )
    docker = object.__new__(producer._Docker)
    docker._owned_containers = set()
    docker._owned_volumes = set()
    docker._container_names = lambda: set()
    docker._validate_container = lambda identifier, value: None
    events = []

    def run(*arguments, check=True):
        events.append(arguments[0])
        if arguments[0] == "create":
            return SimpleNamespace(stdout="a" * 64, stderr="", returncode=0)
        if arguments[0] == "start":
            return SimpleNamespace(
                stdout="private stdout", stderr="private exception and path", returncode=7
            )
        if arguments[0] == "rm":
            return SimpleNamespace(stdout="observe", stderr="", returncode=0)
        raise AssertionError(arguments)

    docker._run = run
    with pytest.raises(ValueError, match="observation failed at candidate_imports") as stopped:
        docker.run_owned(spec)
    assert "private" not in str(stopped.value)
    assert events == ["create", "start", "rm"]

    (output / producer.worker._FAILURE).unlink()
    events.clear()
    with pytest.raises(ValueError, match="^owned Docker operation failed$") as stopped:
        docker.run_owned(spec)
    assert "private" not in str(stopped.value)
    assert events == ["create", "start", "rm"]


@pytest.mark.parametrize(
    "raw",
    [
        b'{"stage":"foreign","version":1}\n',
        b'{"stage":"source_binding","version":1,"detail":"private"}\n',
        b'{"version":1,"stage":"source_binding"}\n',
        b'{"stage":"source_binding","version":true}\n',
        b'{"stage":"source_binding","version":1.0}\n',
        b"x" * 1025,
    ],
)
def test_failure_stage_refuses_malformed_or_unbounded_diagnostics(tmp_path, raw):
    from scripts import qualification_linux_producer as producer

    (tmp_path / producer.worker._FAILURE).write_bytes(raw)
    assert producer._failure_stage(tmp_path) is None


def test_failure_stage_does_not_follow_an_indirect_diagnostic(tmp_path, monkeypatch):
    from scripts import qualification_linux_producer as producer

    monkeypatch.setattr(
        producer.os,
        "lstat",
        lambda path: SimpleNamespace(st_mode=producer.stat.S_IFLNK | 0o777, st_size=45),
    )
    assert producer._failure_stage(tmp_path) is None


def test_publisher_redirect_does_not_forward_registry_bearer(monkeypatch):
    from scripts import qualification_linux_producer as producer

    target = "https://signed.publisher.invalid/config?signature=opaque"
    requests: list[urllib.request.Request] = []

    class Response:
        status = 200
        url = target

        def __enter__(self):
            return self

        def __exit__(self, *arguments):
            return None

        def read(self, size: int) -> bytes:
            return b"config"

    def open_request(request, timeout):
        requests.append(request)
        if len(requests) == 1:
            raise urllib.error.HTTPError(
                request.full_url,
                307,
                "redirect",
                {"Location": target},
                None,
            )
        return Response()

    monkeypatch.setattr(producer, "_open", open_request)
    assert (
        producer._http_bytes(
            "https://registry-1.docker.io/v2/library/python/blobs/sha256:digest",
            bearer="secret",
            allow_redirect=True,
        )
        == b"config"
    )
    assert requests[0].get_header("Authorization") == "Bearer secret"
    assert requests[1].get_header("Authorization") is None


@pytest.mark.parametrize(
    ("retry_after", "wall_time", "expected_delay"),
    [
        ("2", 0.0, 2.0),
        ("Thu, 01 Jan 1970 00:00:05 GMT", 1.0, 4.0),
        ("not-a-delay", 0.0, 1.0),
    ],
)
def test_publisher_429_retries_at_advertised_or_fallback_delay(
    monkeypatch, retry_after, wall_time, expected_delay
):
    from scripts import qualification_linux_producer as producer

    now = [0.0]
    sleeps: list[float] = []
    errors: list[urllib.error.HTTPError] = []
    requests: list[urllib.request.Request] = []
    url = "https://registry-1.docker.io/v2/library/python/manifests/sha256:digest"

    class Response:
        status = 200

        def __init__(self) -> None:
            self.url = url
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *arguments):
            self.closed = True

        def read(self, size: int) -> bytes:
            return b"manifest"

    def open_request(request, timeout):
        requests.append(request)
        assert 0 < timeout <= 30.0
        if len(requests) == 1:
            error = urllib.error.HTTPError(
                request.full_url,
                429,
                "throttled",
                {"Retry-After": retry_after},
                io.BytesIO(),
            )
            errors.append(error)
            raise error
        return Response()

    def sleep(delay: float) -> None:
        sleeps.append(delay)
        now[0] += delay

    monkeypatch.setattr(producer, "_open", open_request)
    budget = producer._PublisherRequestBudget(
        clock=lambda: now[0], wall_clock=lambda: wall_time, sleeper=sleep
    )
    assert producer._http_bytes(url, budget=budget) == b"manifest"
    assert sleeps == [expected_delay]
    assert len(requests) == 2
    assert errors[0].fp.closed is True


def test_publisher_429_zero_delay_still_has_a_finite_global_retry_cap(monkeypatch):
    from scripts import qualification_linux_producer as producer

    opens = 0
    errors: list[urllib.error.HTTPError] = []
    sleeps: list[float] = []

    def open_request(request, timeout):
        nonlocal opens
        opens += 1
        error = urllib.error.HTTPError(
            request.full_url,
            429,
            "throttled",
            {"Retry-After": "0"},
            io.BytesIO(),
        )
        errors.append(error)
        raise error

    monkeypatch.setattr(producer, "_open", open_request)
    budget = producer._PublisherRequestBudget(
        clock=lambda: 0.0, wall_clock=lambda: 0.0, sleeper=sleeps.append
    )
    with pytest.raises(ValueError, match="publisher response differs"):
        producer._http_bytes("https://auth.docker.io/token", budget=budget)
    assert opens == 4
    assert sleeps == [0.0, 0.0, 0.0]
    assert all(error.fp.closed for error in errors)


def test_publisher_non_429_http_failure_is_not_retried(monkeypatch):
    from scripts import qualification_linux_producer as producer

    errors: list[urllib.error.HTTPError] = []

    def open_request(request, timeout):
        error = urllib.error.HTTPError(request.full_url, 503, "unavailable", {}, io.BytesIO())
        errors.append(error)
        raise error

    monkeypatch.setattr(producer, "_open", open_request)
    with pytest.raises(ValueError, match="publisher response differs"):
        producer._http_bytes("https://auth.docker.io/token")
    assert len(errors) == 1
    assert errors[0].fp.closed is True


def test_publisher_uses_one_retry_budget_across_token_and_manifest(monkeypatch):
    from scripts import qualification_linux_producer as producer

    now = [0.0]
    sleeps: list[float] = []
    errors: list[urllib.error.HTTPError] = []
    timeouts: list[float] = []
    opens = 0

    class Response:
        status = 200
        url = producer._TOKEN

        def __enter__(self):
            return self

        def __exit__(self, *arguments):
            return None

        def read(self, size: int) -> bytes:
            return b'{"token":"secret"}'

    def open_request(request, timeout):
        nonlocal opens
        opens += 1
        timeouts.append(timeout)
        if opens == 1:
            error = urllib.error.HTTPError(
                request.full_url, 429, "throttled", {"Retry-After": "20"}, io.BytesIO()
            )
            errors.append(error)
            raise error
        if opens == 2:
            return Response()
        error = urllib.error.HTTPError(
            request.full_url, 429, "throttled", {"Retry-After": "11"}, io.BytesIO()
        )
        errors.append(error)
        raise error

    def sleep(delay: float) -> None:
        sleeps.append(delay)
        now[0] += delay

    monkeypatch.setattr(producer, "_open", open_request)
    with pytest.raises(ValueError, match="publisher response differs"):
        producer._publisher_image(
            clock=lambda: now[0], wall_clock=lambda: 0.0, sleeper=sleep
        )
    assert opens == 3
    assert sleeps == [20.0]
    assert timeouts == [30.0, 10.0, 10.0]
    assert all(error.fp.closed for error in errors)


def test_publisher_revalidates_manifest_after_429_recovery(monkeypatch):
    from scripts import qualification_linux_producer as producer

    opens = 0

    class Response:
        status = 200

        def __init__(self, url: str, raw: bytes) -> None:
            self.url = url
            self.raw = raw

        def __enter__(self):
            return self

        def __exit__(self, *arguments):
            return None

        def read(self, size: int) -> bytes:
            return self.raw

    def open_request(request, timeout):
        nonlocal opens
        opens += 1
        if opens == 1:
            return Response(request.full_url, b'{"token":"secret"}')
        if opens == 2:
            raise urllib.error.HTTPError(
                request.full_url, 429, "throttled", {"Retry-After": "0"}, None
            )
        return Response(request.full_url, b"not-the-admitted-manifest")

    monkeypatch.setattr(producer, "_open", open_request)
    with pytest.raises(ValueError, match="publisher manifest differs"):
        producer._publisher_image(clock=lambda: 0.0, wall_clock=lambda: 0.0, sleeper=lambda _: None)
    assert opens == 3


def test_publisher_closes_a_response_that_arrives_after_deadline(monkeypatch):
    from scripts import qualification_linux_producer as producer

    now = [0.0]

    class Response:
        status = 200
        url = "https://auth.docker.io/token"

        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    response = Response()

    def open_request(request, timeout):
        now[0] = 31.0
        return response

    monkeypatch.setattr(producer, "_open", open_request)
    budget = producer._PublisherRequestBudget(
        clock=lambda: now[0], wall_clock=lambda: 0.0, sleeper=lambda _: None
    )
    with pytest.raises(ValueError, match="request budget exhausted"):
        producer._http_bytes(response.url, budget=budget)
    assert response.closed is True


def test_publisher_closes_a_response_read_that_finishes_after_deadline(monkeypatch):
    from scripts import qualification_linux_producer as producer

    now = [0.0]

    class Response:
        status = 200
        url = "https://auth.docker.io/token"

        def __init__(self) -> None:
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *arguments):
            self.closed = True

        def read(self, size: int) -> bytes:
            now[0] = 31.0
            return b"late"

    response = Response()
    monkeypatch.setattr(producer, "_open", lambda request, timeout: response)
    budget = producer._PublisherRequestBudget(
        clock=lambda: now[0], wall_clock=lambda: 0.0, sleeper=lambda _: None
    )
    with pytest.raises(ValueError, match="request budget exhausted"):
        producer._http_bytes(response.url, budget=budget)
    assert response.closed is True


def test_publisher_emits_a_bounded_refusal_marker_without_publisher_data(monkeypatch, capsys):
    from scripts import qualification_linux_producer as producer

    error = urllib.error.HTTPError(
        producer._TOKEN,
        429,
        "private-reason",
        {"Retry-After": "30", "X-Private": "private-header"},
        io.BytesIO(b"private-body"),
    )
    monkeypatch.setattr(producer, "_open", lambda request, timeout: (_ for _ in ()).throw(error))

    with pytest.raises(ValueError, match="publisher response differs"):
        producer._publisher_image(clock=lambda: 0.0, wall_clock=lambda: 0.0, sleeper=lambda _: None)

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("[linux-publisher] ")
    assert json.loads(lines[0].removeprefix("[linux-publisher] ")) == {
        "attempts": 1,
        "outcome": "refused",
        "phase": "token",
        "refusalCategory": "retry_delay_exceeds_budget",
        "retriesScheduled": 0,
        "version": 1,
    }
    assert all(
        secret not in lines[0] for secret in ("private-reason", "private-header", "private-body")
    )
    assert error.fp.closed is True


def test_publisher_keeps_the_shared_deadline_through_config_redirect(monkeypatch, capsys):
    from scripts import qualification_linux_producer as producer

    now = [0.0]
    sleeps: list[float] = []
    requests: list[urllib.request.Request] = []
    timeouts: list[float] = []
    target = "https://signed.publisher.invalid/config?signature=opaque"
    config_digest = "b" * 64
    manifest = json.dumps({"config": {"digest": "sha256:" + config_digest}}).encode()
    config = b"config"
    admitted = object()

    class Response:
        status = 200

        def __init__(self, url: str, raw: bytes) -> None:
            self.url = url
            self.raw = raw

        def __enter__(self):
            return self

        def __exit__(self, *arguments):
            return None

        def read(self, size: int) -> bytes:
            return self.raw

    def open_request(request, timeout):
        requests.append(request)
        timeouts.append(timeout)
        if len(requests) == 1:
            raise urllib.error.HTTPError(
                request.full_url, 429, "throttled", {"Retry-After": "20"}, io.BytesIO()
            )
        if len(requests) == 2:
            return Response(request.full_url, b'{"token":"secret"}')
        if len(requests) == 3:
            return Response(request.full_url, manifest)
        if len(requests) == 4:
            raise urllib.error.HTTPError(
                request.full_url, 307, "redirect", {"Location": target}, io.BytesIO()
            )
        assert len(requests) == 5
        return Response(request.full_url, config)

    def sleep(delay: float) -> None:
        sleeps.append(delay)
        now[0] += delay

    monkeypatch.setattr(producer, "_open", open_request)
    monkeypatch.setattr(
        producer.images, "_POLICY", SimpleNamespace(manifest_sha256=_sha(manifest))
    )
    monkeypatch.setattr(
        producer.images,
        "admit_linux_runtime_image",
        lambda actual_manifest, actual_config: admitted
        if (actual_manifest, actual_config) == (manifest, config)
        else pytest.fail("publisher admitted substituted bytes"),
    )

    assert producer._publisher_image(
        clock=lambda: now[0], wall_clock=lambda: 0.0, sleeper=sleep
    ) == (admitted, manifest, config)
    assert sleeps == [20.0]
    assert timeouts == [30.0, 10.0, 10.0, 10.0, 10.0]
    assert requests[3].get_header("Authorization") == "Bearer secret"
    assert requests[4].get_header("Authorization") is None
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0].removeprefix("[linux-publisher] ")) == {
        "attempts": 5,
        "outcome": "accepted",
        "phase": "config",
        "refusalCategory": "none",
        "retriesScheduled": 1,
        "version": 1,
    }


@pytest.mark.parametrize(
    "write_error", [OSError("closed marker stream"), ValueError("closed marker stream")]
)
def test_publisher_marker_write_does_not_replace_the_refusal(monkeypatch, write_error):
    from scripts import qualification_linux_producer as producer

    error = urllib.error.HTTPError(
        producer._TOKEN, 429, "throttled", {"Retry-After": "30"}, io.BytesIO()
    )
    monkeypatch.setattr(producer, "_open", lambda request, timeout: (_ for _ in ()).throw(error))
    monkeypatch.setattr(
        producer,
        "print",
        lambda *arguments, **keywords: (_ for _ in ()).throw(write_error),
        raising=False,
    )

    with pytest.raises(ValueError, match="publisher response differs"):
        producer._publisher_image(clock=lambda: 0.0, wall_clock=lambda: 0.0, sleeper=lambda _: None)
    assert error.fp.closed is True


def test_prepare_inputs_writes_runtime_only_manifest_and_source_archive(tmp_path, monkeypatch):
    from scripts import qualification_linux_producer as producer

    wheel = run_path(str(Path.cwd() / "tests/test_qualification_wheelhouse.py"))["wheel"]
    dependency_name, dependency = wheel("synthetic_base")
    direct_name, direct = wheel("hermes_realtime", "0.0.3")
    values = {
        "candidate/" + direct_name: direct,
        "linux-runtime/wheels/" + dependency_name: dependency,
        "linux-runtime/constraints.txt": b"# No additional constraints\n",
    }
    for relative, raw in values.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    def archive(root):
        stream = io.BytesIO()
        sources = {
            "scripts/qualification_linux_worker.py": Path(producer.worker.__file__).read_bytes(),
            "scripts/qualification_linux_producer.py": Path(producer.__file__).read_bytes(),
            "scripts/release_gate.py": Path(__file__).resolve().parents[1]
        .joinpath("scripts/release_gate.py").read_bytes(),
        ".github/workflows/release-gates.yml": b"name: release-gates\n",
            "uv.lock": b"version = 1\n",
        }
        with tarfile.open(fileobj=stream, mode="w:") as bundle:
            for relative, raw in sources.items():
                info = tarfile.TarInfo(producer.worker._PREFIX + relative)
                info.size = len(raw)
                bundle.addfile(info, io.BytesIO(raw))
        return stream.getvalue()

    monkeypatch.setattr(producer, "_git_archive", archive)
    producer.prepare_linux_inputs(tmp_path, Path.cwd())
    document = json.loads((tmp_path / "linux-runtime/wheelhouse-manifest-v1.json").read_bytes())
    assert [item["basename"] for item in document["wheels"]] == [dependency_name]
    assert direct_name not in {item["basename"] for item in document["wheels"]}
    assert (tmp_path / "linux-runtime/requirements.txt").read_bytes() == (
        f"synthetic-base==1.0 --hash=sha256:{_sha(dependency)}\n"
    ).encode()
    assert (tmp_path / "source/candidate-source.tar").read_bytes() == archive(Path.cwd())
