"""The one shared, pinned, verified LiveKit development server for every local launcher.

Windows Firewall keys its decisions to a program's path. A copy of the server in each
checkout asks again from every worktree and clone, so every local launcher runs the one copy
installed per user at ``%LOCALAPPDATA%\\hermes-realtime\\tools\\livekit-<version>\\``, outside
every checkout, and verifies its SHA-256 just before each launch. One path is one firewall
decision.

``--bind 127.0.0.1`` holds only signaling to loopback; LiveKit 1.13.4 opens its RTC sockets on
every interface. A configuration can hold those to loopback too (``rtc.tcp_port: 0`` with
``rtc.ips`` admitting only 127.0.0.1), but then no client can connect: libwebrtc gathers ICE
candidates only on non-loopback adapters, and Windows refuses to send from such an address to
127.0.0.1.

    uv run python -m scripts.local_livekit install   # download, verify and place it once
    uv run python -m scripts.local_livekit path      # print the verified executable
    uv run python -m scripts.local_livekit serve     # run it in development mode until Ctrl-C
    uv run python -m scripts.local_livekit verify-upstream  # fetch the release again, compare

Resolving and verifying the server needs only the standard library, so a script run out of
``scripts/`` can import this as ``local_livekit``. Installing reuses the qualification's
bounded archive inspection and so runs as ``scripts.local_livekit``.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

VERSION = "1.13.4"
ARCHIVE_URL = (
    f"https://github.com/livekit/livekit/releases/download/v{VERSION}/"
    f"livekit_{VERSION}_windows_amd64.zip"
)
ARCHIVE_SHA256 = "a326e025de516e93dfb3719bcd28e5a4ac16f21bcf1ef562499403ca98cc65fe"
EXECUTABLE_SHA256 = "4d60c4043c8c6ff34845727587c7a7f86946d92c390b879ea35ad3793fcbd916"
# The public loopback development credentials every local gate already uses.
DEVELOPMENT_KEYS = "devkey: local-" + "x" * 32 + "\n"
_EXECUTABLE = "livekit-server.exe"
_INSTALL = "run: uv run python -m scripts.local_livekit install"


class LiveKitUnavailable(RuntimeError):
    """The shared server is missing or differs from its pin; the message names the fix."""


def shared_path(environ: Mapping[str, str] | None = None) -> Path:
    """Where the one shared server lives: once per user, outside every checkout."""

    base = (os.environ if environ is None else environ).get("LOCALAPPDATA", "")
    if not base or not Path(base).is_absolute():
        raise LiveKitUnavailable("LOCALAPPDATA must name an absolute per-user directory")
    return Path(base) / "hermes-realtime" / "tools" / f"livekit-{VERSION}" / _EXECUTABLE


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verified_server(environ: Mapping[str, str] | None = None) -> Path:
    """The shared server, only once its bytes match the pin."""

    path = shared_path(environ)
    if not path.is_file():
        raise LiveKitUnavailable(f"LiveKit {VERSION} is not installed; {_INSTALL}")
    if _file_sha256(path) != EXECUTABLE_SHA256:
        raise LiveKitUnavailable(f"the shared LiveKit server differs from its SHA-256; {_INSTALL}")
    return path


def _download(url: str) -> bytes:
    from scripts import qualification_livekit_files as livekit_files

    with urllib.request.urlopen(url, timeout=120) as response:
        # One byte past the bound, so the inspection below refuses an oversized archive.
        payload: bytes = response.read(livekit_files._MAX_ARCHIVE + 1)
    return payload


def _pinned_executable(archive: bytes) -> bytes:
    from scripts import qualification_livekit_files as livekit_files

    if hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise LiveKitUnavailable("the downloaded LiveKit archive differs from its SHA-256")
    try:
        files, _ = livekit_files._inspect_archive(archive)
    except ValueError as error:
        raise LiveKitUnavailable(f"the LiveKit archive is refused: {error}") from error
    executable: bytes = files[livekit_files._ARCHIVE_MEMBER]
    if hashlib.sha256(executable).hexdigest() != EXECUTABLE_SHA256:
        raise LiveKitUnavailable("the LiveKit executable differs from its SHA-256")
    return executable


def install(
    environ: Mapping[str, str] | None = None,
    *,
    fetch: Callable[[str], bytes] = _download,
) -> Path:
    """Place the pinned server at the shared path; a verified copy is kept as it is."""

    path = shared_path(environ)
    with suppress(LiveKitUnavailable):
        return verified_server(environ)
    executable = _pinned_executable(fetch(ARCHIVE_URL))
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, staged = tempfile.mkstemp(dir=path.parent, prefix=".livekit-", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(executable)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, path)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(staged)
        raise
    return verified_server(environ)


def verify_upstream(*, fetch: Callable[[str], bytes] = _download) -> str:
    """Fetch the pinned release again, from upstream only, and classify it against the pins.

    CI normally restores the archive from a cache, so a deleted or replaced upstream asset
    would otherwise go unnoticed until the cache entry expired.
    """

    try:
        archive = fetch(ARCHIVE_URL)
    except (OSError, http.client.HTTPException):
        return "download_unavailable"
    try:
        _pinned_executable(archive)
    except LiveKitUnavailable:
        return "pin_mismatch"
    return "verified"


_DEFAULT_PORTS = frozenset({7880, 7881, 7882})


def _validate_ports(port: object, rtc_ports: object) -> None:
    """Refuse a bad signaling or RTC port, leaving one category-only marker on refusal."""

    category: str | None = None
    try:
        if rtc_ports is not None and (type(rtc_ports) is not tuple or len(rtc_ports) != 2):
            category = "type"
            raise TypeError("LiveKit port: RTC media ports must be a (tcp, udp) tuple")
        chosen = [] if port is None else [port]
        chosen += [] if rtc_ports is None else list(rtc_ports)
        for value in chosen:
            if type(value) is not int:
                category = "type"
                raise TypeError("LiveKit port must be an int")
            if not 1024 <= value <= 65535:
                category = "range"
                raise ValueError("LiveKit port must be 1024-65535")
            if value in _DEFAULT_PORTS:
                category = "default_port"
                raise ValueError("LiveKit port must not be a default port")
        if len(set(chosen)) != len(chosen):
            category = "duplicate"
            raise ValueError("LiveKit ports must differ")
    finally:
        if category is not None:
            marker = {"version": 1, "category": category}
            print(
                "[local-livekit-port-refusal] " + json.dumps(marker, separators=(",", ":")),
                flush=True,
            )


def server_command(
    executable: Path,
    *,
    port: int | None = None,
    rtc_ports: tuple[int, int] | None = None,
) -> list[str]:
    """The command every local launcher starts: development mode, signaling on loopback.

    ``port`` moves the signaling port and ``rtc_ports`` only the RTC TCP and UDP media ports
    (addresses and candidates stay as development mode sets them, because restricting them
    breaks media joins on Windows; see the module notes), so a second server can run beside
    one that holds the defaults.
    """

    command = [str(executable), "--dev", "--bind", "127.0.0.1"]
    if port is None and rtc_ports is None:
        return command
    _validate_ports(port, rtc_ports)
    if rtc_ports is not None:
        rtc = {"tcp_port": rtc_ports[0], "udp_port": rtc_ports[1]}
        command += ["--config-body", json.dumps({"rtc": rtc}, separators=(",", ":"))]
    if port is not None:
        command += ["--port", str(port)]
    return command


def serve(
    environ: Mapping[str, str] | None = None,
    *,
    port: int | None = None,
    rtc_ports: tuple[int, int] | None = None,
) -> int:
    """Run the verified server in the foreground until it exits or Ctrl-C."""

    executable = verified_server(environ)
    if port is None and rtc_ports is None:
        command = server_command(executable)
    else:
        command = server_command(executable, port=port, rtc_ports=rtc_ports)
    environment = dict(os.environ) | {"LIVEKIT_KEYS": DEVELOPMENT_KEYS}
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, env=environment)
    try:
        return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            return process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            return process.wait(timeout=5)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("install", help="download, verify and place the shared server")
    commands.add_parser("path", help="print the verified shared server")
    serve_parser = commands.add_parser("serve", help="run the shared server until Ctrl-C")
    serve_parser.add_argument("--port", type=int, help="signaling port (default 7880)")
    serve_parser.add_argument("--rtc-tcp-port", type=int, help="RTC TCP media port")
    serve_parser.add_argument("--rtc-udp-port", type=int, help="RTC UDP media port")
    commands.add_parser("verify-upstream", help="fetch the pinned release and compare its pins")
    arguments = parser.parse_args(argv)
    port: int | None = None
    rtc_ports: tuple[int, int] | None = None
    if arguments.command == "serve":
        port = arguments.port
        tcp_port, udp_port = arguments.rtc_tcp_port, arguments.rtc_udp_port
        if tcp_port is not None or udp_port is not None:
            rtc_ports = (tcp_port, udp_port)
        if port is not None or rtc_ports is not None:
            try:
                # A lone RTC port arrives as (port, None) and is refused as a type.
                _validate_ports(port, rtc_ports)
            except (TypeError, ValueError) as error:
                parser.error(str(error))
    if arguments.command == "verify-upstream":
        category = verify_upstream(fetch=_download)
        # Categories only: no URL, path, digest or response text.
        marker = {"version": 1, "input": "livekit-archive", "category": category}
        print("[pinned-input] " + json.dumps(marker))
        return 0 if category == "verified" else 1
    try:
        if arguments.command == "install":
            print(install())
        elif arguments.command == "path":
            print(verified_server())
        else:
            if port is None and rtc_ports is None:
                return serve()
            return serve(port=port, rtc_ports=rtc_ports)
    except LiveKitUnavailable as error:
        print(f"local-livekit: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
