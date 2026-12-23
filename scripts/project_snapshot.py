"""Build one fixed copy of a project's committed text for the background worker to read.

An operator names a repository and a full commit id, reviews the printed lists of what was
included and left out, and pins the printed SHA-256 in the plugin's ``project_snapshot``
setting. Only committed objects of that commit are read, through git plumbing that applies no
hook, filter or textconv. A limit refuses the whole build: a file is never dropped to make the
rest fit.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Literal, get_args

MAX_FILES = 4_096
MAX_FILE_BYTES = 1024 * 1024
MAX_TOTAL_BYTES = 32 * 1024 * 1024
# The reader refuses a larger file, or a longer path, so both are refused here first.
MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024
MAX_PATH_CHARS = 1_024
_MAX_LISTING_BYTES = 16 * 1024 * 1024
_GIT_SECONDS = 60

# Paths are compared in lower case. A file or folder can mark a login by its own name...
_COPY = r"(\.(bak|backup|old|local|enc|json|\d+))*"
_SECRET_NAME = re.compile(
    r"\.env(?!\.(example|sample|template|dist)$).*|id_(rsa|dsa|ecdsa|ed25519).*"
    r"|\.(ssh|aws|docker|kube|gnupg)|("
    r".*\.(pem|key|pfx|p12|p8|ppk|jks|keystore|kdbx|env|tfvars|tfstate|kubeconfig)|kubeconfig"
    r"|[._]netrc|\.(npmrc|pypirc|pgpass|htpasswd|dockercfg|vault_pass|dev\.vars)|pgpass\.conf"
    r"|(auth|token)\.json)" + _COPY
)
# ...or hold plain data, or have no ending, anywhere under a name that says secret. Source and
# documentation with such a name stay in.
_SECRET_WORD = re.compile(
    r"secret|credential|service[-_]?account|\.private\."
    r"|passw(or)?d|private[-_]?key|api[-_]?key|access[-_]?token"
)
_DATA_FILE = re.compile(
    r"\.?[^.]*|.*\.(json|toml|ini|ya?ml|csv|txt|xml|properties|conf|cfg|log)" + _COPY
)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,63}")
_OBJECT = re.compile(r"[0-9a-f]{40}")
_ENTRY = re.compile(
    rb"(?:(100644|100755|120000) blob|(160000) commit) ([0-9a-f]{40}) +([0-9]+|-)\t(.*)",
    re.DOTALL,
)
Refusal = Literal[
    "arguments", "commit", "file_count", "git_failed", "git_output", "git_timeout",
    "git_unavailable", "not_top_folder", "output", "output_exists", "path", "snapshot_size",
    "total_size",
]


class SnapshotRefusal(Exception):
    """A fixed category; it never carries a path or any file content."""

    def __init__(self, kind: Refusal) -> None:
        super().__init__(kind)
        self.kind = kind


def _git(
    executable: str, repository: Path, *arguments: str, request: bytes = b"", limit: int,
) -> bytes:
    """Run one read-only git command; its output goes through a file so no pipe can hang."""
    environment = {
        "PATH": str(Path(executable).parent),
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_TERMINAL_PROMPT": "0",
    }
    if "SYSTEMROOT" in os.environ:
        environment["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    with tempfile.TemporaryFile() as given, tempfile.TemporaryFile() as answer:
        given.write(request)
        given.seek(0)
        try:
            completed = subprocess.run(
                (executable, "-C", str(repository), *arguments),
                stdin=given, stdout=answer, stderr=subprocess.DEVNULL, env=environment,
                timeout=_GIT_SECONDS, check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except subprocess.TimeoutExpired:
            raise SnapshotRefusal("git_timeout") from None
        except OSError:
            raise SnapshotRefusal("git_unavailable") from None
        if completed.returncode != 0:
            raise SnapshotRefusal("git_failed")
        answer.seek(0)
        output = answer.read(limit + 1)
    if len(output) > limit:
        raise SnapshotRefusal("git_output")
    return output


def _safe_path(raw: bytes) -> str:
    try:
        path = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise SnapshotRefusal("path") from None
    if (
        len(path) > MAX_PATH_CHARS
        or any(char in "\\:" or unicodedata.category(char) == "Cc" for char in path)
        # An absolute path or a doubled slash shows up as an empty part.
        or any(part in ("", ".", "..") for part in path.split("/"))
    ):
        raise SnapshotRefusal("path")
    return path


def _secret_name(path: str) -> bool:
    parts = path.casefold().split("/")
    return any(_SECRET_NAME.fullmatch(part) for part in parts) or (
        _SECRET_WORD.search(path.casefold()) is not None
        and _DATA_FILE.fullmatch(parts[-1]) is not None
    )


def build(repository: Path, commit: str, name: str) -> tuple[bytes, dict[str, Any]]:
    """Return the canonical copy and the report an operator reviews before approving it."""
    if (
        not repository.is_absolute()
        or not repository.is_dir()
        or _OBJECT.fullmatch(commit) is None
        or _NAME.fullmatch(name) is None
    ):
        raise SnapshotRefusal("arguments")
    executable = shutil.which("git")
    # On Windows ``which`` also looks in the current folder, and answers with a relative path.
    if executable is None or not os.path.isabs(executable):
        raise SnapshotRefusal("git_unavailable")

    # Git also answers from a folder inside a repository, and would then copy all of it. The
    # prefix is empty at the top of a checkout or a linked worktree and in a bare repository.
    prefix = _git(executable, repository, "rev-parse", "--show-prefix", limit=64 * 1024)
    if prefix != b"\n":
        raise SnapshotRefusal("not_top_folder")
    resolved = _git(
        executable, repository, "rev-parse", f"{commit}^{{commit}}", f"{commit}^{{tree}}",
        limit=1024,
    ).decode("ascii").splitlines()
    if len(resolved) != 2 or resolved[0] != commit or _OBJECT.fullmatch(resolved[1]) is None:
        raise SnapshotRefusal("commit")
    tree = resolved[1]
    listing = _git(
        executable, repository, "ls-tree", "-r", "-z", "--long", "--full-tree", tree,
        limit=_MAX_LISTING_BYTES,
    )
    entries = listing.split(b"\0")[:-1]
    if len(entries) > MAX_FILES:
        raise SnapshotRefusal("file_count")

    left_out: list[dict[str, str]] = []
    wanted: list[tuple[str, str, int]] = []
    for entry in entries:
        match = _ENTRY.fullmatch(entry)
        if match is None:
            raise SnapshotRefusal("git_output")
        mode, submodule, oid, size, raw_path = match.groups()
        path = _safe_path(raw_path)
        if submodule is not None:
            reason = "submodule"
        elif mode == b"120000":
            reason = "symlink"
        elif _secret_name(path):
            reason = "secret_name"
        elif int(size) > MAX_FILE_BYTES:
            reason = "too_large"
        else:
            wanted.append((path, oid.decode("ascii"), int(size)))
            continue
        left_out.append({"path": path, "reason": reason})
    if sum(size for _, _, size in wanted) > MAX_TOTAL_BYTES:
        raise SnapshotRefusal("total_size")

    headers = [f"{oid} blob {size}\n".encode("ascii") for _, oid, size in wanted]
    contents = _git(
        executable, repository, "cat-file", "--batch",
        request=b"".join(f"{oid}\n".encode("ascii") for _, oid, _ in wanted),
        limit=sum(len(header) + size + 1 for header, (_, _, size) in zip(
            headers, wanted, strict=True,
        )),
    )
    files: list[dict[str, str]] = []
    text_bytes = position = 0
    for header, (path, _, size) in zip(headers, wanted, strict=True):
        data = contents[position + len(header):position + len(header) + size]
        if not contents.startswith(header + data + b"\n", position):
            raise SnapshotRefusal("git_output")
        position += len(header) + size + 1
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = "\0"
        if "\0" in text:
            left_out.append({"path": path, "reason": "binary"})
            continue
        text_bytes += size
        files.append({"path": path, "sha256": hashlib.sha256(data).hexdigest(), "text": text})

    files.sort(key=lambda row: row["path"])
    left_out.sort(key=lambda row: row["path"])
    raw = json.dumps(
        {
            "version": 1, "name": name, "commit": commit, "tree": tree,
            "files": files, "left_out": left_out,
        },
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    if len(raw) > MAX_SNAPSHOT_BYTES:
        raise SnapshotRefusal("snapshot_size")
    # The long list goes first, so the hash and what was left out stay in view on a terminal.
    return raw, {
        "included": [row["path"] for row in files],
        "sha256": hashlib.sha256(raw).hexdigest(), "name": name, "commit": commit, "tree": tree,
        "files": len(files), "text_bytes": text_bytes, "snapshot_bytes": len(raw),
        "left_out": left_out,
    }


def _write_new(output: Path, raw: bytes) -> None:
    temporary: str | None = None
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=".project-snapshot-", dir=output.parent)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output)  # Whole or absent, and an existing file is never replaced.
    except FileExistsError:
        raise SnapshotRefusal("output_exists") from None
    except OSError:
        raise SnapshotRefusal("output") from None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True).add_parser("build")
    command.add_argument("--repository", type=Path, required=True)
    command.add_argument("--commit", required=True)
    command.add_argument("--name", required=True)
    command.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    refused: Refusal | None = None
    try:
        if not arguments.output.is_absolute():
            raise SnapshotRefusal("arguments")
        raw, report = build(arguments.repository, arguments.commit, arguments.name)
        _write_new(arguments.output, raw)
    except SnapshotRefusal as refusal:
        refused = refusal.kind
        with contextlib.suppress(Exception):  # A failed write does not change the exit code.
            print(f"project snapshot refused: {refusal}", file=sys.stderr, flush=True)
        return 1
    finally:
        if refused is not None:
            with contextlib.suppress(Exception):
                print("[project-snapshot-refused] " + json.dumps({
                    "category": "build_refused",
                    "kind": refused if refused in get_args(Refusal) else None,
                    "version": 1,
                }, separators=(",", ":")), file=sys.stderr, flush=True)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
