"""The one shared LiveKit server: its path, its pins, its verification and its command."""

import hashlib
import http.client
import io
import re
import subprocess
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

from scripts import local_livekit
from scripts import qualification_livekit_files as livekit_files

_ROOT = Path(__file__).resolve().parents[1]


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _archive(executable: bytes = b"synthetic livekit\n", sidecar: bytes = b"notice\n") -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as bundle:
        bundle.writestr("livekit-server.exe", executable)
        bundle.writestr("LICENSE", sidecar)
    return stream.getvalue()


@pytest.fixture
def release(monkeypatch: pytest.MonkeyPatch) -> tuple[bytes, bytes]:
    """Pin the helper to a synthetic release whose archive and executable are known."""

    executable = b"synthetic livekit\n"
    archive = _archive(executable)
    monkeypatch.setattr(local_livekit, "ARCHIVE_SHA256", _sha256(archive))
    monkeypatch.setattr(local_livekit, "EXECUTABLE_SHA256", _sha256(executable))
    return archive, executable


def _never(url: str) -> bytes:
    raise AssertionError("a verified server must not be downloaded again")


def test_the_server_lives_once_per_user_outside_every_checkout(tmp_path: Path) -> None:
    path = local_livekit.shared_path({"LOCALAPPDATA": str(tmp_path)})

    assert path == tmp_path / "hermes-realtime" / "tools" / "livekit-1.14.1" / "livekit-server.exe"
    assert not path.is_relative_to(_ROOT)


@pytest.mark.parametrize("environ", [{}, {"LOCALAPPDATA": ""}, {"LOCALAPPDATA": "relative"}])
def test_the_shared_path_needs_an_absolute_per_user_directory(environ: dict[str, str]) -> None:
    with pytest.raises(local_livekit.LiveKitUnavailable):
        local_livekit.shared_path(environ)


def test_the_pins_equal_every_other_record_of_them() -> None:
    # The qualification reads its LiveKit policy from these two sources with these patterns.
    workflow = (_ROOT / ".github/workflows/release-gates.yml").read_bytes()
    browser = (_ROOT / "tests/integration/test_browser_self_acceptance.py").read_bytes()
    docs = (_ROOT / "docs/local-livekit.md").read_text(encoding="utf-8")
    asset = f"livekit_{local_livekit.VERSION}_windows_amd64.zip"

    assert (
        livekit_files._WORKFLOW_PIN.findall(workflow)
        == [(asset.encode(), local_livekit.ARCHIVE_SHA256.encode())] * 2
    )
    release = f"https://github.com/livekit/livekit/releases/download/v{local_livekit.VERSION}"
    assert f"{release}/{asset}" == local_livekit.ARCHIVE_URL
    assert (
        re.findall(rb"Invoke-WebRequest '([^']+)' -OutFile \$archive", workflow)
        == [local_livekit.ARCHIVE_URL.encode()] * 2
    )
    assert livekit_files._BROWSER_PIN.findall(browser) == [local_livekit.EXECUTABLE_SHA256.encode()]
    assert re.findall(r"- LiveKit Server: `v([0-9.]+)`", docs) == [local_livekit.VERSION]
    assert re.findall(r"- SHA-256: `([0-9a-f]{64})`", docs) == [local_livekit.ARCHIVE_SHA256]
    report = (_ROOT / "scripts/schemas/qualification-report-v1.schema.json").read_text(
        encoding="utf-8"
    )
    assert re.findall(r'"livekitVersion":\{"const":"([0-9.]+)"', report) == [
        local_livekit.VERSION
    ]


def test_install_places_the_verified_server_once(
    tmp_path: Path, release: tuple[bytes, bytes]
) -> None:
    archive, executable = release
    environ = {"LOCALAPPDATA": str(tmp_path)}
    fetched: list[str] = []

    def fetch(url: str) -> bytes:
        fetched.append(url)
        return archive

    path = local_livekit.install(environ, fetch=fetch)

    assert path == local_livekit.shared_path(environ)
    assert path.read_bytes() == executable
    assert fetched == [local_livekit.ARCHIVE_URL]
    assert list(path.parent.iterdir()) == [path]
    assert local_livekit.install(environ, fetch=_never) == path


def test_install_refuses_an_archive_that_differs_from_its_pin(
    tmp_path: Path, release: tuple[bytes, bytes]
) -> None:
    _, executable = release
    environ = {"LOCALAPPDATA": str(tmp_path)}
    # The executable inside still matches its own pin; only the archive differs.
    altered = _archive(executable, sidecar=b"altered notice\n")

    with pytest.raises(local_livekit.LiveKitUnavailable, match="archive differs"):
        local_livekit.install(environ, fetch=lambda url: altered)
    assert not local_livekit.shared_path(environ).parent.exists()


def test_install_refuses_an_executable_that_differs_from_its_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environ = {"LOCALAPPDATA": str(tmp_path)}
    archive = _archive(b"an unexpected build\n")
    # The archive matches its pin; the executable it carries does not.
    monkeypatch.setattr(local_livekit, "ARCHIVE_SHA256", _sha256(archive))
    monkeypatch.setattr(local_livekit, "EXECUTABLE_SHA256", _sha256(b"synthetic livekit\n"))

    with pytest.raises(local_livekit.LiveKitUnavailable, match="executable differs"):
        local_livekit.install(environ, fetch=lambda url: archive)
    assert not local_livekit.shared_path(environ).parent.exists()


def test_install_refuses_an_archive_the_qualification_inspection_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as bundle:
        bundle.writestr("LICENSE", b"notice\n")
    archive = stream.getvalue()
    environ = {"LOCALAPPDATA": str(tmp_path)}
    monkeypatch.setattr(local_livekit, "ARCHIVE_SHA256", _sha256(archive))

    with pytest.raises(local_livekit.LiveKitUnavailable, match="member differs"):
        local_livekit.install(environ, fetch=lambda url: archive)
    assert not local_livekit.shared_path(environ).parent.exists()


def test_the_download_reads_one_byte_past_the_qualification_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Response(io.BytesIO):
        def __enter__(self) -> "Response":
            return self

    requested: list[str] = []

    def urlopen(url: str, timeout: float) -> Response:
        requested.append(url)
        return Response(b"x" * 16)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(livekit_files, "_MAX_ARCHIVE", 8)

    assert local_livekit._download(local_livekit.ARCHIVE_URL) == b"x" * 9
    assert requested == [local_livekit.ARCHIVE_URL]


def test_install_replaces_a_server_that_differs_from_its_pin(
    tmp_path: Path, release: tuple[bytes, bytes]
) -> None:
    archive, executable = release
    environ = {"LOCALAPPDATA": str(tmp_path)}
    path = local_livekit.shared_path(environ)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"a stale build\n")

    assert local_livekit.install(environ, fetch=lambda url: archive) == path
    assert path.read_bytes() == executable


def test_the_verified_server_refuses_a_missing_or_altered_copy(
    tmp_path: Path, release: tuple[bytes, bytes]
) -> None:
    _, executable = release
    environ = {"LOCALAPPDATA": str(tmp_path)}
    path = local_livekit.shared_path(environ)

    with pytest.raises(local_livekit.LiveKitUnavailable, match="not installed"):
        local_livekit.verified_server(environ)
    path.parent.mkdir(parents=True)
    path.write_bytes(executable + b"tampered")
    with pytest.raises(local_livekit.LiveKitUnavailable, match="SHA-256"):
        local_livekit.verified_server(environ)
    path.write_bytes(executable)
    assert local_livekit.verified_server(environ) == path


def test_every_launcher_starts_development_mode_with_signaling_on_loopback() -> None:
    assert local_livekit.server_command(Path("livekit-server.exe")) == [
        "livekit-server.exe",
        "--dev",
        "--bind",
        "127.0.0.1",
    ]


def test_every_local_launcher_resolves_the_server_through_the_helper() -> None:
    rehearsal = (_ROOT / "scripts/rehearse_desktop_mvp.py").read_text(encoding="utf-8")
    browser = (_ROOT / "tests/integration/test_browser_self_acceptance.py").read_text(
        encoding="utf-8"
    )

    assert "local_livekit.verified_server()" in rehearsal
    assert "local_livekit.server_command(" in rehearsal
    assert "local_livekit.DEVELOPMENT_KEYS" in rehearsal
    assert local_livekit.EXECUTABLE_SHA256 not in rehearsal
    assert "local_livekit.verified_server()" in browser
    assert "local_livekit.server_command(executable)" in browser
    for source in (rehearsal, browser):
        assert ".tools" not in source
        assert '"--dev", "--bind"' not in source


def test_install_removes_its_staged_copy_when_placing_it_fails(
    tmp_path: Path, release: tuple[bytes, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, _ = release
    environ = {"LOCALAPPDATA": str(tmp_path)}
    path = local_livekit.shared_path(environ)

    def refuse(source: str, target: Path) -> None:
        raise PermissionError("the server is in use")

    monkeypatch.setattr(local_livekit.os, "replace", refuse)

    with pytest.raises(PermissionError):
        local_livekit.install(environ, fetch=lambda url: archive)
    assert list(path.parent.iterdir()) == []


def test_the_path_command_prints_only_a_verified_server(
    tmp_path: Path,
    release: tuple[bytes, bytes],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, executable = release
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    path = local_livekit.shared_path()
    path.parent.mkdir(parents=True)
    path.write_bytes(executable + b"tampered")

    assert local_livekit.main(["path"]) == 1
    assert capsys.readouterr().out == ""
    path.write_bytes(executable)
    assert local_livekit.main(["path"]) == 0
    assert capsys.readouterr().out == f"{path}\n"


def _unreachable(url: str) -> bytes:
    raise urllib.error.HTTPError(url, 504, "private response text", None, None)


def _truncated(url: str) -> bytes:
    raise http.client.IncompleteRead(b"partial")


@pytest.mark.parametrize(
    ("fetch", "category", "status"),
    [
        (None, "verified", 0),
        (lambda url: _archive(sidecar=b"replaced upstream\n"), "pin_mismatch", 1),
        (lambda url: _archive(executable=b"another server\n"), "pin_mismatch", 1),
        (lambda url: b"not an archive", "pin_mismatch", 1),
        (_unreachable, "download_unavailable", 1),
        (_truncated, "download_unavailable", 1),
    ],
)
def test_the_upstream_check_fetches_the_pinned_release_and_reports_one_category(
    tmp_path: Path,
    release: tuple[bytes, bytes],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fetch: object,
    category: str,
    status: int,
) -> None:
    archive, _ = release
    fetched: list[str] = []

    def record(url: str) -> bytes:
        fetched.append(url)
        return archive if fetch is None else fetch(url)

    # No installed copy and no cache may answer for upstream.
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(local_livekit, "_download", record)

    assert local_livekit.main(["verify-upstream"]) == status

    assert fetched == [local_livekit.ARCHIVE_URL]
    output = capsys.readouterr()
    assert output.out == (
        '[pinned-input] {"version": 1, "input": "livekit-archive", "category": "'
        + category
        + '"}\n'
    )
    assert output.err == ""
    assert not (tmp_path / "hermes-realtime").exists()


class _Launched:
    calls: list[tuple[list[str], object, dict[str, str]]] = []

    def __init__(self, command: list[str], *, stdin: object, env: dict[str, str]) -> None:
        self.calls.append((command, stdin, env))

    def wait(self, timeout: float | None = None) -> int:
        return 0


def test_a_second_server_can_move_its_rtc_media_ports_and_nothing_else() -> None:
    command = local_livekit.server_command(Path("livekit-server.exe"), rtc_ports=(17891, 17892))

    assert command == [
        "livekit-server.exe",
        "--dev",
        "--bind",
        "127.0.0.1",
        "--config-body",
        '{"rtc":{"tcp_port":17891,"udp_port":17892}}',
    ]


@pytest.mark.parametrize(
    "rtc_ports",
    [
        (17891, 17891),
        (1023, 17892),
        (17891, 65536),
        (True, 17892),
        (17891.0, 17892),
        [17891, 17892],
        (17891,),
        (17891, 17892, 17893),
        (7881, 17892),
        (17891, 7882),
        (7880, 17892),
    ],
)
def test_rtc_ports_refuse_anything_but_two_distinct_free_range_integers(rtc_ports) -> None:
    with pytest.raises((TypeError, ValueError), match="LiveKit port"):
        local_livekit.server_command(Path("livekit-server.exe"), rtc_ports=rtc_ports)


def test_serve_passes_chosen_rtc_ports_to_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    launched = []
    monkeypatch.setattr(local_livekit, "verified_server", lambda _: Path("fixture"))

    class Exited:
        def __init__(self, command, **kwargs):
            launched.append(command)

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(local_livekit.subprocess, "Popen", Exited)
    assert local_livekit.main(["serve", "--rtc-tcp-port", "17891", "--rtc-udp-port", "17892"]) == 0
    assert launched == [local_livekit.server_command(Path("fixture"), rtc_ports=(17891, 17892))]


def test_serve_cli_needs_both_rtc_ports_or_neither(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local_livekit, "verified_server", lambda _: Path("fixture"))
    with pytest.raises(SystemExit):
        local_livekit.main(["serve", "--rtc-tcp-port", "17891"])


def test_a_second_server_can_move_its_signaling_port_too() -> None:
    command = local_livekit.server_command(
        Path("livekit-server.exe"), port=17890, rtc_ports=(17891, 17892)
    )

    assert command == [
        "livekit-server.exe", "--dev", "--bind", "127.0.0.1",
        "--config-body", '{"rtc":{"tcp_port":17891,"udp_port":17892}}',
        "--port", "17890",
    ]
    assert local_livekit.server_command(Path("livekit-server.exe"), port=17890) == [
        "livekit-server.exe", "--dev", "--bind", "127.0.0.1", "--port", "17890",
    ]


@pytest.mark.parametrize(
    ("port", "rtc_ports"),
    [(7880, None), (1023, None), (65536, None), (True, None), ("17890", None),
     (17891, (17891, 17892)), (17892, (17891, 17892))],
)
def test_the_signaling_port_refuses_defaults_bounds_and_rtc_collisions(port, rtc_ports) -> None:
    with pytest.raises((TypeError, ValueError), match="LiveKit port"):
        local_livekit.server_command(Path("livekit-server.exe"), port=port, rtc_ports=rtc_ports)


def test_serve_cli_passes_a_signaling_port(monkeypatch: pytest.MonkeyPatch) -> None:
    launched = []
    monkeypatch.setattr(local_livekit, "verified_server", lambda _: Path("fixture"))

    class Exited:
        def __init__(self, command, **kwargs):
            launched.append(command)

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(local_livekit.subprocess, "Popen", Exited)
    argv = ["serve", "--port", "17890", "--rtc-tcp-port", "17891", "--rtc-udp-port", "17892"]
    assert local_livekit.main(argv) == 0
    assert local_livekit.main(["serve"]) == 0
    assert launched == [
        local_livekit.server_command(Path("fixture"), port=17890, rtc_ports=(17891, 17892)),
        ["fixture", "--dev", "--bind", "127.0.0.1"],
    ]


@pytest.mark.parametrize(
    ("kwargs", "category"),
    [
        ({"rtc_ports": (17891, 17891)}, "duplicate"),
        ({"rtc_ports": (7881, 17892)}, "default_port"),
        ({"rtc_ports": (17891, 1023)}, "range"),
        ({"rtc_ports": [17891, 17892]}, "type"),
        ({"port": 17891, "rtc_ports": (17891, 17892)}, "duplicate"),
    ],
)
def test_a_refused_port_leaves_one_category_only_marker(
    kwargs, category, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises((TypeError, ValueError)):
        local_livekit.server_command(Path("C:/private/livekit-server.exe"), **kwargs)

    out = capsys.readouterr().out
    assert out == (
        '[local-livekit-port-refusal] {"version":1,"category":"' + category + '"}\n'
    )


def test_a_refused_cli_port_leaves_exactly_one_marker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(local_livekit, "verified_server", lambda _: Path("fixture"))
    for argv in (
        ["serve", "--rtc-tcp-port", "17891", "--rtc-udp-port", "17891"],
        ["serve", "--rtc-tcp-port", "17891"],
    ):
        with pytest.raises(SystemExit):
            local_livekit.main(argv)
        assert capsys.readouterr().out.count("[local-livekit-port-refusal]") == 1


def test_an_accepted_port_leaves_no_marker(capsys: pytest.CaptureFixture[str]) -> None:
    local_livekit.server_command(Path("x"), port=17890, rtc_ports=(17891, 17892))
    local_livekit.server_command(Path("x"))
    assert capsys.readouterr().out == ""


def test_serve_kills_and_reaps_child_if_termination_times_out(monkeypatch):
    calls = []
    class Stuck:
        def wait(self, timeout=None):
            calls.append(("wait", timeout))
            if timeout is None:
                raise KeyboardInterrupt
            if timeout == 10:
                raise subprocess.TimeoutExpired("fixture", 10)
            return 0
        def terminate(self):
            calls.append("terminate")
        def kill(self):
            calls.append("kill")
    child = Stuck()
    monkeypatch.setattr(local_livekit, "verified_server", lambda _: Path("fixture"))
    monkeypatch.setattr(local_livekit.subprocess, "Popen", lambda *args, **kwargs: child)
    assert local_livekit.serve({}) == 0
    assert calls == [("wait", None), "terminate", ("wait", 10), "kill", ("wait", 5)]


def test_serve_launches_the_verified_server_with_the_development_keys(
    tmp_path: Path, release: tuple[bytes, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, executable = release
    environ = {"LOCALAPPDATA": str(tmp_path)}
    path = local_livekit.shared_path(environ)
    path.parent.mkdir(parents=True)
    path.write_bytes(executable)
    monkeypatch.setattr(_Launched, "calls", [])
    monkeypatch.setattr(local_livekit.subprocess, "Popen", _Launched)

    assert local_livekit.serve(environ) == 0
    [(command, stdin, env)] = _Launched.calls
    assert command == local_livekit.server_command(path)
    assert stdin is subprocess.DEVNULL
    assert env["LIVEKIT_KEYS"] == local_livekit.DEVELOPMENT_KEYS


def test_serve_refuses_an_altered_server_before_launching_it(
    tmp_path: Path, release: tuple[bytes, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, executable = release
    environ = {"LOCALAPPDATA": str(tmp_path)}
    path = local_livekit.shared_path(environ)
    path.parent.mkdir(parents=True)
    path.write_bytes(executable + b"tampered")
    monkeypatch.setattr(_Launched, "calls", [])
    monkeypatch.setattr(local_livekit.subprocess, "Popen", _Launched)

    with pytest.raises(local_livekit.LiveKitUnavailable, match="SHA-256"):
        local_livekit.serve(environ)
    assert _Launched.calls == []
