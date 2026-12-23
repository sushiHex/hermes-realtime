"""Whether the saved conversation may keep claiming that a Hermes home archived its rows.

The tail's cursor says which rows the archive holds, and the archive refuses a conversation
whose cursor it cannot match. A preview's Hermes home now lasts, but the first start on it,
or a return from a build that used a home of its own, meets a tail whose rows another home
archived. The claim is dropped only when this home is shown to hold nothing for that
conversation. Everything else, including anything that cannot be read, leaves the tail as it
is: voice still starts, and the archive answers a mismatch as it always did.

The caller holds the home and starts neither the gateway nor the host before this returns.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from hermes_realtime.companion.hermes_compat import database_holds_voice_rows
from hermes_realtime.companion.integrity import ArchiveRefusal
from hermes_realtime.companion.store import CompanionStore
from hermes_realtime.conversation import ConversationContextStore
from hermes_realtime.integration.run_record import (
    lock_run_record,
    read_run_record,
    unlock_run_record,
    write_run_record,
)
from hermes_realtime.integration.voice_tail import (
    max_voice_tail_bytes,
    parse_voice_tail,
    voice_tail_bytes,
    without_archive_claim,
)

_CONCRETE_PATH = type(Path())
_STORE = "voice-companion.db"


def settle_archive_claim(tail: Path, home: Path) -> str:
    """Drop the claim if ``home`` holds nothing for it; return the fixed category that says so.

    ``released`` is the only outcome that writes. It never raises for the state of the tail
    or the home: an archive that cannot be settled must not keep voice from starting.
    """
    if type(tail) is not _CONCRETE_PATH or type(home) is not _CONCRETE_PATH:
        raise TypeError("the tail and the Hermes home must be exact pathlib Paths")
    try:
        tail.lstat()
        owner = lock_run_record(tail)
    except FileNotFoundError:
        return "no_claim"
    except OSError:
        return "tail_unreadable"
    if owner is None:
        return "tail_held"
    try:
        return _settle(tail, home)
    finally:
        unlock_run_record(owner)


def _settle(tail: Path, home: Path) -> str:
    bounds = ConversationContextStore()  # The host restores the tail into these bounds.
    try:
        raw = read_run_record(
            tail, max_voice_tail_bytes(bounds.max_messages, bounds.max_item_chars))
    except OSError:
        return "tail_unreadable"
    parsed = None if raw is None else parse_voice_tail(
        raw, max_messages=bounds.max_messages, max_item_chars=bounds.max_item_chars)
    if parsed is None:
        return "tail_unreadable"
    archive = parsed.archive
    if archive is None or archive.cursor is None:
        return "no_claim"
    if parsed.pending_forget is not None or parsed.forget_complete:
        # Only an old tail carries its delete itself; the host moves it out before any write.
        return "delete_pending"
    try:
        kept = _holds(home, archive.conversation_id)
    except (ArchiveRefusal, OSError, RuntimeError, TypeError, ValueError, sqlite3.Error):
        return "store_unreadable"
    if kept is not None:
        return kept
    try:
        write_run_record(
            tail, voice_tail_bytes(parsed.conversation, without_archive_claim(archive)))
    except OSError:
        return "tail_unwritable"
    return "released"


def _names(folder: Path) -> frozenset[str]:
    """Every name in ``folder``. Only a listing shows that something is absent."""
    with os.scandir(folder) as entries:
        return frozenset(entry.name for entry in entries)


def _stores(plugin_data: Path) -> list[Path]:
    """The companion store of every plugin folder that holds one, or a part of one."""
    stores = []
    with os.scandir(plugin_data) as folders:
        for folder in folders:
            if folder.is_file(follow_symlinks=False):
                continue
            store = Path(folder.path) / _STORE
            parts = {name for name in _names(store.parent) if name.startswith(_STORE)}
            if parts:
                # Opening a store that is gone would make a new one beside what it left.
                if _STORE not in parts:
                    raise FileNotFoundError(_STORE)
                stores.append(store)
    return stores


def _holds(home: Path, conversation_id: str) -> str | None:
    """What this home may hold for the conversation, or None when it is shown to hold nothing."""
    names = _names(home)
    # A log it left behind counts too: rows may be in it and nowhere else.
    database = any(name.startswith("state.db") for name in names)
    stores = _stores(home / "plugin-data") if "plugin-data" in names else []
    if len(stores) > 1:
        return "store_ambiguous"
    if not stores:
        # A database without its companion store may hold rows whose binding was lost.
        return "store_missing" if database else None
    store = CompanionStore(stores[0])
    try:
        if store.deletion(conversation_id) is not None:
            return "deleted"
        record = store.read(conversation_id)
    finally:
        store.close()
    if record is not None:
        if record.tombstone is not None:
            return "deleted"
        if record.quarantine is not None:
            return "quarantined"
        # A pending state without a cursor is a creation that never finished: it has no row, and
        # the companion finishes it.
        if record.pending is not None and record.pending.cursor is not None:
            return "pending"
        if record.committed is not None and record.committed.cursor is not None:
            return "held"
    # After a lost store the companion makes a new one with a fresh record, so an empty
    # record proves nothing while the database still holds rows of this conversation.
    if database and database_holds_voice_rows(home / "state.db", conversation_id):
        return "rows_without_record"
    return None
