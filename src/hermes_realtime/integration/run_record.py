"""Durable, bounded file format for the Hermes runs one host may have left running."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from hermes_realtime import json_limits
from hermes_realtime.integration.web_evidence_contract import valid_selection

_VERSION = 1
_KEY = re.compile(r"[0-9a-f]{32}\Z")
_REQUEST_FIELDS = frozenset({"input", "instructions", "provider", "model", "model_options"})
_LOGGER = logging.getLogger(__name__)
# On Windows, os.replace was observed to be denied while another handle is open on the
# record (a concurrent reader; an indexer or scanner would hold one the same way). The old
# record stays intact while the replace is retried. Callers reach write_run_record through
# asyncio.to_thread (api.py), so the sleep never blocks the loop.
_REPLACE_ATTEMPTS = 20
_REPLACE_RETRY_SECONDS = 0.01
_REPLACE_DENIED_PREFIX = "[hermes-run-record-replace] "


@dataclass(frozen=True, slots=True, eq=False)
class PendingRun:
    """One dispatch as recorded before its first POST: its key, when it was minted, its body."""

    key: str | None
    minted_at: float
    body: dict[str, object]
    lookup_policy: str | None = None
    web_evidence_contract: str | None = None
    web_evidence_generation: str | None = None


def max_run_record_bytes(max_entries: int, max_request_bytes: int) -> int:
    """One entry per run slot, and no recorded request is larger than one Hermes body."""
    return (max_entries + 1) * max_request_bytes


def write_run_record(path: Path, data: bytes) -> None:
    """Replace the record atomically: a crash leaves the old record or the new one, never part."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(_REPLACE_ATTEMPTS):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == _REPLACE_ATTEMPTS - 1:
                    try:
                        raise
                    finally:
                        # Bounded evidence only: a category and a count, no path or text.
                        # Best effort: a failed write must never replace the original error.
                        with contextlib.suppress(Exception):
                            print(_REPLACE_DENIED_PREFIX + json.dumps(
                                {"category": "replace_denied", "attempts": _REPLACE_ATTEMPTS},
                                separators=(",", ":")), flush=True)
                time.sleep(_REPLACE_RETRY_SECONDS)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def remove_orphaned_temporaries(path: Path) -> int:
    """Delete the temporaries a kill between mkstemp and os.replace left beside ``path``.

    They hold plaintext, and only the lock holder may call this, since a live
    writer's in-flight temporary looks the same. Matches exactly the names
    ``write_run_record`` creates for this path, never a neighbour's. Removal is
    best effort: one that cannot be deleted now is left for a later start.
    """
    pattern = re.compile(re.escape(f".{path.name}.") + r"[a-z0-9_]{8}\.tmp\Z")
    try:
        entries = list(path.parent.iterdir())
    except FileNotFoundError:
        return 0
    removed = 0
    for entry in entries:
        if pattern.fullmatch(entry.name) is None:
            continue
        try:
            entry.unlink()
        except FileNotFoundError:
            continue
        except OSError as error:
            # Best effort: a scanner holding one open must never fail start.
            _LOGGER.warning(
                "orphaned temporary could not be removed (%s)", type(error).__name__
            )
            continue
        removed += 1
    return removed


def lock_run_record(path: Path) -> int | None:
    """Hold the record's sibling lock file exclusively; None when another holder has it."""
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(descriptor)
        return None
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def wait_for_run_record_lock(path: Path) -> int:
    """Block until this caller holds the record's lock; the OS wakes it on release.

    It cannot be interrupted, so call it from a thread that may be abandoned. The lock is
    the same one-byte region ``lock_run_record`` takes, so the two exclude each other.
    """
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if sys.platform == "win32":
            import ctypes
            import msvcrt
            from ctypes import wintypes

            class Overlapped(ctypes.Structure):
                _fields_ = [
                    ("internal", ctypes.c_void_p),
                    ("internal_high", ctypes.c_void_p),
                    ("offset", wintypes.DWORD),
                    ("offset_high", wintypes.DWORD),
                    ("event", wintypes.HANDLE),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            lock_file_ex = kernel32.LockFileEx
            lock_file_ex.argtypes = [
                wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                wintypes.DWORD, ctypes.POINTER(Overlapped),
            ]
            lock_file_ex.restype = wintypes.BOOL
            # Without LOCKFILE_FAIL_IMMEDIATELY, a synchronous handle waits for the lock.
            exclusive = 0x2
            if not lock_file_ex(
                msvcrt.get_osfhandle(descriptor), exclusive, 0, 1, 0,
                ctypes.byref(Overlapped()),
            ):
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def unlock_run_record(descriptor: int) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def read_run_record(path: Path, max_bytes: int) -> bytes | None:
    """Read at most one byte past the bound, so an oversized record is seen as oversized."""
    try:
        with path.open("rb") as stream:
            return stream.read(max_bytes + 1)
    except FileNotFoundError:
        return None


def run_record_bytes(pending: list[PendingRun], admitted: list[str]) -> bytes:
    for entry in pending:
        if entry.lookup_policy is not None and (
            type(entry.lookup_policy) is not str or entry.lookup_policy != "ordinary-lookup/v1"
        ):
            raise ValueError("pending lookup policy is unsupported")
        if not valid_selection(entry.web_evidence_contract, entry.web_evidence_generation) or (
            entry.lookup_policy is not None and entry.web_evidence_contract is not None
        ):
            raise ValueError("pending web evidence contract is unsupported")
    version = (
        3 if any(entry.web_evidence_contract is not None for entry in pending)
        else 2 if any(entry.lookup_policy is not None for entry in pending) else _VERSION
    )
    document = {
        "admitted": admitted,
        "pending": [
            {"key": entry.key, "minted_at": entry.minted_at, "request": entry.body}
            | ({"lookup_policy": entry.lookup_policy} if version >= 2 else {})
            | ({"web_evidence_contract": entry.web_evidence_contract,
                "web_evidence_generation": entry.web_evidence_generation} if version == 3 else {})
            for entry in pending
        ],
        "version": version,
    }
    return json.dumps(document, separators=(",", ":"), sort_keys=True).encode("utf-8")


def parse_run_record(
    raw: bytes,
    *,
    max_entries: int,
    max_request_bytes: int,
    run_id: re.Pattern[str],
) -> tuple[list[PendingRun], list[str]] | None:
    """Return the record's pending and admitted entries, or None when it is malformed."""
    if len(raw) > max_run_record_bytes(max_entries, max_request_bytes):
        return None
    try:
        document = json_limits.loads(raw.decode("utf-8"), object_pairs_hook=strict_object)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    if type(document) is not dict or set(document) != {"admitted", "pending", "version"}:
        return None
    version, pending, admitted = document["version"], document["pending"], document["admitted"]
    if type(version) is not int or version not in {_VERSION, 2, 3}:
        return None
    if type(pending) is not list or type(admitted) is not list:
        return None
    if len(pending) + len(admitted) > max_entries:
        return None
    run_ids: list[str] = []
    for api_run_id in admitted:
        if type(api_run_id) is not str or run_id.fullmatch(api_run_id) is None:
            return None
        if api_run_id in run_ids:
            return None
        run_ids.append(api_run_id)
    entries: list[PendingRun] = []
    keys: set[str] = set()
    for entry in pending:
        fields = {"key", "minted_at", "request"} | ({"lookup_policy"} if version >= 2 else set())
        if version == 3:
            fields |= {"web_evidence_contract", "web_evidence_generation"}
        if type(entry) is not dict or set(entry) != fields:
            return None
        policy = entry.get("lookup_policy")
        if policy is not None and (type(policy) is not str or policy != "ordinary-lookup/v1"):
            return None
        contract = entry.get("web_evidence_contract")
        generation = entry.get("web_evidence_generation")
        if not valid_selection(contract, generation) or (
            policy is not None and contract is not None
        ):
            return None
        key, minted_at, request = entry["key"], entry["minted_at"], entry["request"]
        if key is not None:
            if type(key) is not str or _KEY.fullmatch(key) is None or key in keys:
                return None
            keys.add(key)
        if type(minted_at) is not float or not math.isfinite(minted_at) or minted_at <= 0:
            return None
        if not _is_run_request(request, max_request_bytes):
            return None
        entries.append(PendingRun(key=key, minted_at=minted_at, body=request, lookup_policy=policy,
                                  web_evidence_contract=contract,
                                  web_evidence_generation=generation))
    return entries, run_ids


def _is_run_request(value: object, max_request_bytes: int) -> bool:
    if type(value) is not dict or not {"input", "instructions"} <= set(value) <= _REQUEST_FIELDS:
        return False
    for name in ("input", "instructions", "provider", "model"):
        if name in value and type(value[name]) is not str:
            return False
    if "model_options" in value:
        options = value["model_options"]
        if type(options) is not dict or any(
            type(name) is not str or type(option) is not str for name, option in options.items()
        ):
            return False
    return len(json.dumps(value).encode("utf-8")) <= max_request_bytes


def strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build a JSON object, rejecting a duplicated field instead of keeping the last one."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result
