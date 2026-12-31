"""The companion's own SQLite file: one row of fences and progress per voice conversation.

``state.db`` is the only source of truth for what an archive holds. This file holds only
what must survive the companion itself: which session a conversation is bound to, the
fingerprint it last committed (and the one it intends next), quarantine and tombstone
fences, the lease holder, and the review ledger. It never holds transcript text.

Every step is one ``BEGIN IMMEDIATE`` transaction that re-reads the fences it depends on,
and every step is written before the ``state.db`` action it guards (write-ahead), so no
transaction ever spans the two files.
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hermes_realtime import json_limits
from hermes_realtime.companion.integrity import (
    MAX_ARCHIVE_ROWS,
    MAX_IDENTITY,
    ArchiveRefusal,
    Fingerprint,
    Identity,
    validate_conversation_id,
)

# The file's name in the plugin's data folder.
STORE_NAME = "voice-companion.db"
# Version 1 was a draft without the tied progress and quarantine constraints; version 2
# could not record a "count" quarantine.
_SCHEMA_VERSION = 4
_CONCRETE_PATH = type(Path())
_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_REVIEW_ID = re.compile(r"vr_[0-9a-f]{32}")
_MAX_HOLDER_CHARS = 256
# A generous bound on stored conversations: each is one row of fences and progress.
MAX_BOUND_CONVERSATIONS = 4096
# One periodic and one closing identity per archived row fit without eviction.
# Gap-heavy close histories can exceed this bound and are refused fail-closed.
MAX_REVIEW_LEDGER_ENTRIES = 2 * MAX_ARCHIVE_ROWS
_REVIEW_OUTCOMES = frozenset(
    {"reserved", "accepted", "finished", "failed", "cancelled", "unknown"}
)
# Categories a durable quarantine may record: the archive no longer matches its evidence.
QUARANTINE_CATEGORIES = frozenset(
    {"mismatch", "missing", "over_cap", "rotated", "recovery", "lineage", "count"}
)

def _progress_checks(prefix: str) -> str:
    """One progress state's constraints: all or nothing, bounded, and cursor tied to count.

    A state covering no rows has no cursor; a state covering any row has one.
    """

    count, chain = f"{prefix}_count", f"{prefix}_chain"
    generation, seq = f"{prefix}_generation", f"{prefix}_seq"
    return (
        f"CHECK (({count} IS NULL) = ({chain} IS NULL)),\n"
        f"    CHECK (({generation} IS NULL) = ({seq} IS NULL)),\n"
        f"    CHECK ({count} IS NULL OR ({count} = 0) = ({generation} IS NULL)),\n"
        f"    CHECK ({count} IS NULL OR {count} >= 0),\n"
        f"    CHECK ({generation} IS NULL OR ({generation} >= 0 AND {seq} >= 0)),\n"
        f"    CHECK ({chain} IS NULL OR length({chain}) = 64)"
    )


_QUARANTINE_SQL = ", ".join(f"'{category}'" for category in sorted(QUARANTINE_CATEGORIES))
_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS voice_archive (
    conversation_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL UNIQUE,
    committed_count INTEGER,
    committed_chain TEXT,
    committed_generation INTEGER,
    committed_seq INTEGER,
    pending_count INTEGER,
    pending_chain TEXT,
    pending_generation INTEGER,
    pending_seq INTEGER,
    quarantine TEXT,
    tombstone INTEGER,
    holder TEXT,
    review_ledger TEXT NOT NULL DEFAULT '{{}}',
    {_progress_checks("committed")},
    {_progress_checks("pending")},
    CHECK (committed_count IS NOT NULL OR pending_count IS NOT NULL),
    CHECK (quarantine IS NULL OR quarantine IN ({_QUARANTINE_SQL}))
) STRICT
"""
_DELETE_SCHEMA = """
CREATE TABLE IF NOT EXISTS voice_deletion (
    conversation_id TEXT PRIMARY KEY,
    generation INTEGER NOT NULL CHECK (generation >= 0),
    manifest TEXT,
    complete INTEGER NOT NULL DEFAULT 0 CHECK (complete IN (0, 1)),
    CHECK (complete = 0 OR manifest IS NOT NULL)
) STRICT
"""
_COLUMNS = (
    "conversation_id, session_id, committed_count, committed_chain, committed_generation, "
    "committed_seq, pending_count, pending_chain, pending_generation, pending_seq, "
    "quarantine, tombstone, holder"
)


@dataclass(frozen=True, slots=True)
class Progress:
    """An archive state: its fingerprint, and the last identity it covers (None if empty)."""

    fingerprint: Fingerprint
    cursor: Identity | None

    def __post_init__(self) -> None:
        if type(self.fingerprint) is not Fingerprint:
            raise TypeError("progress fingerprint must be an exact Fingerprint")
        if self.cursor is not None and type(self.cursor) is not Identity:
            raise TypeError("progress cursor must be an exact Identity or None")
        # Every batch archives at least one row, so a cursor exists exactly when rows do.
        if (self.fingerprint.count == 0) != (self.cursor is None):
            raise ValueError("progress must have a cursor exactly when it covers rows")


@dataclass(frozen=True, slots=True)
class ConversationRecord:
    conversation_id: str
    session_id: str
    committed: Progress | None
    pending: Progress | None
    quarantine: str | None
    tombstone: int | None
    holder: str | None


@dataclass(frozen=True, slots=True)
class DeleteTarget:
    session_id: str


@dataclass(frozen=True, slots=True)
class DeletionRecord:
    conversation_id: str
    generation: int
    targets: tuple[DeleteTarget, ...] | None
    complete: bool
    # Copies of the chain frozen with the manifest; completion requires them gone too.
    copies: tuple[str, ...] = ()


def _progress(count: Any, chain: Any, generation: Any, seq: Any) -> Progress | None:
    if count is None:
        return None
    cursor = None if generation is None else Identity(generation, seq)
    return Progress(Fingerprint(count, chain), cursor)


def _columns(progress: Progress) -> tuple[int, str, int | None, int | None]:
    if type(progress) is not Progress:
        raise TypeError("progress must be an exact Progress")
    cursor = progress.cursor
    return (
        progress.fingerprint.count,
        progress.fingerprint.chain,
        None if cursor is None else cursor.generation,
        None if cursor is None else cursor.seq,
    )


def database_holds_voice_rows(database: Path, conversation_id: str) -> bool:
    """Whether a stopped profile's ``state.db`` holds any archived row of this conversation.

    This is the one read here of a file that is not the companion's own. It goes without
    Hermes, for a caller that runs before any gateway, and it returns no transcript text.
    """

    validate_conversation_id(conversation_id)
    with contextlib.closing(
        sqlite3.connect(f"{database.absolute().as_uri()}?mode=ro", uri=True, timeout=5.0)
    ) as connection:
        # Compared as a prefix: an id may hold "_", which LIKE would read as any character.
        prefix = f"voice:{conversation_id}:"
        return connection.execute(
            "SELECT 1 FROM messages WHERE platform_message_id IS NOT NULL "
            "AND substr(platform_message_id, 1, ?) = ? LIMIT 1",
            (len(prefix), prefix),
        ).fetchone() is not None


class CompanionStore:
    """The plugin-store file. Single-threaded: call it from one thread only."""

    def __init__(self, path: Path) -> None:
        if type(path) is not _CONCRETE_PATH:
            raise TypeError("companion store path must be an exact pathlib Path")
        self._connection = sqlite3.connect(path, isolation_level=None, timeout=5.0)
        try:
            # The pragma answers with the mode in force, which need not be the one requested.
            mode = self._connection.execute("PRAGMA journal_mode = DELETE").fetchone()[0]
            if mode != "delete":
                raise RuntimeError("companion store could not use a rollback journal")
            self._connection.execute("PRAGMA synchronous = FULL")
            version = self._connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 3, _SCHEMA_VERSION):
                raise RuntimeError("companion store has an unsupported schema version")
            self._connection.execute(_SCHEMA)
            self._connection.execute(_DELETE_SCHEMA)
            self._connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        except BaseException:
            self._connection.close()
            raise

    def close(self) -> None:
        self._connection.close()

    def pragma(self, name: str) -> object:
        if name not in ("synchronous", "journal_mode"):
            raise ValueError("only durability pragmas are readable")
        return self._connection.execute(f"PRAGMA {name}").fetchone()[0]

    def _step(self, conversation_id: str, action: Any) -> Any:
        """Run ``action(row)`` inside one ``BEGIN IMMEDIATE`` over this conversation's row."""

        validate_conversation_id(conversation_id)
        with self._transaction() as connection:
            row = connection.execute(
                f"SELECT {_COLUMNS} FROM voice_archive WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return action(row)

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """One ``BEGIN IMMEDIATE`` transaction, committed, or rolled back on any error."""

        connection = self._connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            yield connection
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise

    def _write_review_ledger(
        self, conversation_id: str, ledger: dict[str, dict[str, str]]
    ) -> None:
        self._connection.execute(
            "UPDATE voice_archive SET review_ledger = ? WHERE conversation_id = ?",
            (json.dumps(ledger, sort_keys=True, separators=(",", ":")), conversation_id),
        )

    @staticmethod
    def _record(row: Any) -> ConversationRecord:
        return ConversationRecord(
            conversation_id=row[0],
            session_id=row[1],
            committed=_progress(row[2], row[3], row[4], row[5]),
            pending=_progress(row[6], row[7], row[8], row[9]),
            quarantine=row[10],
            tombstone=row[11],
            holder=row[12],
        )

    def read(self, conversation_id: str) -> ConversationRecord | None:
        return self._step(  # type: ignore[no-any-return]
            conversation_id, lambda row: None if row is None else self._record(row)
        )

    @staticmethod
    def _delete_ids(ids: tuple[str, ...]) -> tuple[str, ...]:
        if type(ids) is not tuple or len(ids) > MAX_BOUND_CONVERSATIONS:
            raise ValueError("delete ids must be a bounded tuple")
        if any(type(item) is not str or _SESSION_ID.fullmatch(item) is None for item in ids):
            raise ValueError("delete id is invalid")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate delete id")
        return ids

    @staticmethod
    def _deletion(row: Any) -> DeletionRecord:
        try:
            document = row[2]
            if document is not None and (
                type(document) is not str
                or len(document) > 2 * MAX_BOUND_CONVERSATIONS * 131 + 32
            ):
                raise ValueError("manifest document invalid")
            raw_manifest = None if document is None else json_limits.loads(document)
            # The first release wrote the targets alone, as a list; copies came later.
            raw_copies: object = []
            if type(raw_manifest) is dict:
                if set(raw_manifest) != {"copies", "targets"}:
                    raise ValueError("manifest keys invalid")
                raw_copies = raw_manifest["copies"]
                raw_manifest = raw_manifest["targets"]
            if raw_manifest is not None and type(raw_manifest) is not list:
                raise ValueError("manifest must be a list")
            if type(raw_copies) is not list:
                raise ValueError("manifest copies must be a list")
            targets = None if raw_manifest is None else tuple(
                DeleteTarget(item) for item in raw_manifest
            )
            copies = CompanionStore._delete_ids(tuple(raw_copies))
            if targets is not None:
                if len(targets) > MAX_BOUND_CONVERSATIONS:
                    raise ValueError("too many targets")
                CompanionStore._delete_ids(tuple(target.session_id for target in targets))
            if type(row[1]) is not int or not 0 <= row[1] <= MAX_IDENTITY:
                raise ValueError("generation invalid")
            if row[3] not in (0, 1) or (row[3] == 1 and targets is None):
                raise ValueError("completion invalid")
        except (TypeError, KeyError, ValueError):
            # Its existence still fences the conversation; nothing else depends on it.
            raise ArchiveRefusal("quarantined") from None
        return DeletionRecord(row[0], row[1], targets, bool(row[3]), copies)

    def deletion(self, conversation_id: str) -> DeletionRecord | None:
        validate_conversation_id(conversation_id)
        row = self._connection.execute(
            "SELECT conversation_id, generation, manifest, complete "
            "FROM voice_deletion WHERE conversation_id = ?", (conversation_id,),
        ).fetchone()
        return None if row is None else self._deletion(row)

    def pending_deletions(self) -> tuple[str, ...]:
        rows = self._connection.execute(
            "SELECT conversation_id FROM voice_deletion WHERE complete = 0 "
            "ORDER BY conversation_id"
        ).fetchmany(MAX_BOUND_CONVERSATIONS + 1)
        if len(rows) > MAX_BOUND_CONVERSATIONS:
            raise RuntimeError("deletion conversation bound exceeded")
        return tuple(row[0] for row in rows)

    def drop_completed_bindings(self) -> None:
        """Drop any binding an earlier build kept beside a completed deletion.

        The deletion row itself stays: it is the only fence against a resent delete or a
        late event for that conversation, and either can arrive on any later connection.
        A completed row holds no capacity, so keeping it costs one small row, not a cap.
        """

        with self._transaction() as connection:
            connection.execute(
                "DELETE FROM voice_archive WHERE conversation_id IN "
                "(SELECT conversation_id FROM voice_deletion WHERE complete = 1)"
            )

    def tombstone(self, conversation_id: str, generation: int) -> bool:
        """Persist the generation fence before any native delete."""
        validate_conversation_id(conversation_id)
        if type(generation) is not int or not 0 <= generation <= MAX_IDENTITY:
            raise ValueError("generation is invalid")

        def action(row: Any) -> bool:
            existing = self.deletion(conversation_id)
            if existing is not None:
                if existing.generation != generation:
                    raise ArchiveRefusal("stale")
                return False
            if row is not None:
                cursor_generation = row[4] if row[4] is not None else row[8]
                if cursor_generation is not None and cursor_generation != generation:
                    raise ArchiveRefusal("stale")
            # Only deletions still to reconcile hold capacity; completed ones are fences.
            (count,) = self._connection.execute(
                "SELECT COUNT(*) FROM voice_deletion WHERE complete = 0"
            ).fetchone()
            if count >= MAX_BOUND_CONVERSATIONS:
                raise ArchiveRefusal("conversations")
            self._connection.execute(
                "INSERT INTO voice_deletion(conversation_id, generation) VALUES (?, ?)",
                (conversation_id, generation),
            )
            if row is not None:
                self._connection.execute(
                    "UPDATE voice_archive SET tombstone = ? WHERE conversation_id = ?",
                    (generation, conversation_id),
                )
            return True

        return self._step(conversation_id, action)  # type: ignore[no-any-return]

    def set_delete_manifest(
        self,
        conversation_id: str,
        targets: tuple[DeleteTarget, ...],
        copies: tuple[str, ...] = (),
    ) -> None:
        if type(targets) is not tuple:
            raise ValueError("targets must be bounded")
        if any(type(target) is not DeleteTarget for target in targets):
            raise TypeError("targets must be exact DeleteTarget values")
        ids = self._delete_ids(tuple(target.session_id for target in targets))
        self._delete_ids(copies)
        if set(ids) & set(copies):
            raise ValueError("a copy cannot also be a delete target")
        document = json.dumps(
            {"copies": list(copies), "targets": list(ids)},
            separators=(",", ":"), sort_keys=True,
        )
        def action(_row: Any) -> None:
            current = self.deletion(conversation_id)
            if current is None:
                raise ArchiveRefusal("unbound")
            if current.targets is not None:
                if current.targets != targets or current.copies != copies:
                    raise ArchiveRefusal("stale")
                return
            self._connection.execute(
                "UPDATE voice_deletion SET manifest = ? WHERE conversation_id = ?",
                (document, conversation_id),
            )
        self._step(conversation_id, action)

    def mark_delete_complete(self, conversation_id: str) -> None:
        """Record completion; the binding goes with it, and the deletion row fences."""

        def action(_row: Any) -> None:
            current = self.deletion(conversation_id)
            if current is None or current.targets is None:
                raise ArchiveRefusal("pending")
            self._connection.execute(
                "UPDATE voice_deletion SET complete = 1 WHERE conversation_id = ?",
                (conversation_id,),
            )
            self._connection.execute(
                "DELETE FROM voice_archive WHERE conversation_id = ?", (conversation_id,)
            )
        self._step(conversation_id, action)

    @staticmethod
    def _review_key(request: Any) -> str:
        return (
            f"{request.generation}:{request.seq_from}:"
            f"{request.seq_through}:{int(request.closing)}"
        )

    @staticmethod
    def _decode_review_ledger(raw: object) -> dict[str, dict[str, str]]:
        if type(raw) is not str or len(raw) > 1_048_576:
            raise RuntimeError("review ledger is invalid")
        def distinct(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate review ledger key")
                result[key] = value
            return result
        try:
            ledger = json_limits.loads(raw, object_pairs_hook=distinct)
        except (ValueError, TypeError) as error:
            raise RuntimeError("review ledger is invalid") from error
        if type(ledger) is not dict or len(ledger) > MAX_REVIEW_LEDGER_ENTRIES:
            raise RuntimeError("review ledger is invalid")
        ids: set[str] = set()
        for key, value in ledger.items():
            parts = key.split(":") if type(key) is str else []
            valid_key = (
                len(parts) == 4
                and len(key) <= 80
                and all(1 <= len(part) <= 16 for part in parts)
                and all(part.isascii() and part.isdecimal() for part in parts)
                and all(str(int(part)) == part for part in parts)
                and all(0 <= int(part) <= MAX_IDENTITY for part in parts[:3])
                and int(parts[1]) <= int(parts[2])
                and parts[3] in {"0", "1"}
            )
            if (
                not valid_key or type(value) is not dict
                or set(value) != {"id", "outcome"}
                or type(value["id"]) is not str
                or not _REVIEW_ID.fullmatch(value["id"])
                or value["id"] in ids
                or type(value["outcome"]) is not str
                or value["outcome"] not in _REVIEW_OUTCOMES
            ):
                raise RuntimeError("review ledger is invalid")
            ids.add(value["id"])
        return ledger

    @staticmethod
    def _admission_fences(row: Any) -> None:
        if row is None or row[2] is None:
            raise ArchiveRefusal("unbound")
        if row[10] is not None:
            raise ArchiveRefusal("quarantined")
        if row[11] is not None:
            raise ArchiveRefusal("tombstoned")
        if row[6] is not None:
            raise ArchiveRefusal("pending")

    def _review_ledger(self, conversation_id: str, row: Any) -> dict[str, dict[str, str]]:
        if row is None:
            raise ArchiveRefusal("unbound")
        raw = self._connection.execute(
            "SELECT review_ledger FROM voice_archive WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()[0]
        return self._decode_review_ledger(raw)

    def find_review(self, request: Any) -> tuple[str, str] | None:
        key = self._review_key(request)
        def action(row: Any) -> tuple[str, str] | None:
            entry = self._review_ledger(request.conversation_id, row).get(key)
            return None if entry is None else (entry["id"], entry["outcome"])
        return self._step(request.conversation_id, action)  # type: ignore[no-any-return]

    def reserve_review(self, request: Any, review_id: str) -> None:
        if type(review_id) is not str or not _REVIEW_ID.fullmatch(review_id):
            raise ValueError("review ID is invalid")
        key = self._review_key(request)

        def action(row: Any) -> None:
            self._admission_fences(row)
            ledger = self._review_ledger(request.conversation_id, row)
            if key in ledger:
                raise ArchiveRefusal("busy")
            if len(ledger) >= MAX_REVIEW_LEDGER_ENTRIES:
                raise ArchiveRefusal("capacity")
            ledger[key] = {"id": review_id, "outcome": "reserved"}
            self._write_review_ledger(request.conversation_id, ledger)

        self._step(request.conversation_id, action)

    def accept_review(self, request: Any, review_id: str) -> None:
        key = self._review_key(request)

        def action(row: Any) -> None:
            self._admission_fences(row)
            ledger = self._review_ledger(request.conversation_id, row)
            entry = ledger.get(key)
            if entry != {"id": review_id, "outcome": "reserved"}:
                raise RuntimeError("review reservation changed")
            entry["outcome"] = "accepted"
            self._write_review_ledger(request.conversation_id, ledger)

        self._step(request.conversation_id, action)

    def finish_review(self, conversation_id: str, review_id: str, outcome: str) -> None:
        if outcome not in _REVIEW_OUTCOMES or outcome == "accepted":
            raise ValueError("review outcome is invalid")
        def action(row: Any) -> None:
            ledger = self._review_ledger(conversation_id, row)
            for entry in ledger.values():
                if entry["id"] == review_id:
                    entry["outcome"] = outcome
                    self._write_review_ledger(conversation_id, ledger)
                    return
            raise RuntimeError("review identity is absent")
        self._step(conversation_id, action)

    def review_outcome(self, conversation_id: str, review_id: str) -> str | None:
        def action(row: Any) -> str | None:
            ledger = self._review_ledger(conversation_id, row)
            for entry in ledger.values():
                if entry["id"] == review_id:
                    return entry["outcome"]
            return None
        return self._step(conversation_id, action)  # type: ignore[no-any-return]

    def recover_reviews(self) -> int:
        """A prior process's admitted thread cannot be observed; retain unknown evidence.

        A ledger that cannot be read quarantines only its own conversation, so one corrupt
        row never stops an owned start. Returns how many were quarantined.
        """

        quarantined = 0
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT conversation_id, review_ledger FROM voice_archive"
            ).fetchmany(MAX_BOUND_CONVERSATIONS + 1)
            if len(rows) > MAX_BOUND_CONVERSATIONS:
                raise RuntimeError("review ledger conversation bound exceeded")
            for conversation_id, raw in rows:
                try:
                    ledger = self._decode_review_ledger(raw)
                except RuntimeError:
                    connection.execute(
                        "UPDATE voice_archive SET quarantine = COALESCE(quarantine, 'recovery') "
                        "WHERE conversation_id = ?",
                        (conversation_id,),
                    )
                    quarantined += 1
                    continue
                if any(entry["outcome"] in {"reserved", "accepted"} for entry in ledger.values()):
                    for entry in ledger.values():
                        if entry["outcome"] in {"reserved", "accepted"}:
                            entry["outcome"] = "unknown"
                    self._write_review_ledger(conversation_id, ledger)
        return quarantined

    def bind(
        self, conversation_id: str, session_id: str, creation: Progress
    ) -> ConversationRecord:
        """Bind a new conversation to the session it is about to create.

        The creation is recorded as pending, before the session exists, so recovery can
        tell an interrupted creation from a vanished archive.
        """

        if type(session_id) is not str or _SESSION_ID.fullmatch(session_id) is None:
            raise ValueError("session id must be 1-128 characters of [A-Za-z0-9_-]")
        pending = _columns(creation)

        def action(row: Any) -> ConversationRecord:
            if self.deletion(conversation_id) is not None:
                raise ArchiveRefusal("tombstoned")
            if row is not None or self._connection.execute(
                "SELECT 1 FROM voice_archive WHERE session_id = ?", (session_id,)
            ).fetchone():
                raise ArchiveRefusal("bound")
            (bound,) = self._connection.execute("SELECT COUNT(*) FROM voice_archive").fetchone()
            if bound >= MAX_BOUND_CONVERSATIONS:
                # Live bindings only: a completed delete removes its binding.
                raise ArchiveRefusal("conversations")
            self._connection.execute(
                "INSERT INTO voice_archive (conversation_id, session_id, pending_count, "
                "pending_chain, pending_generation, pending_seq) VALUES (?, ?, ?, ?, ?, ?)",
                (conversation_id, session_id, *pending),
            )
            return ConversationRecord(
                conversation_id, session_id, None, creation, None, None, None
            )

        return self._step(conversation_id, action)  # type: ignore[no-any-return]

    def set_holder(self, conversation_id: str, holder: str) -> None:
        if type(holder) is not str or not 0 < len(holder) <= _MAX_HOLDER_CHARS:
            raise ValueError("lease holder must be a bounded, non-empty str")

        def action(row: Any) -> None:
            if row is None:
                raise ArchiveRefusal("unbound")
            self._connection.execute(
                "UPDATE voice_archive SET holder = ? WHERE conversation_id = ?",
                (holder, conversation_id),
            )

        self._step(conversation_id, action)

    def begin_pending(self, conversation_id: str, committed: Progress, pending: Progress) -> None:
        """Record the intended next state, if every fence allows it."""

        expected = _columns(committed)
        intended = _columns(pending)

        def action(row: Any) -> None:
            if row is None:
                raise ArchiveRefusal("unbound")
            if row[10] is not None:
                raise ArchiveRefusal("quarantined")
            if row[11] is not None:
                raise ArchiveRefusal("tombstoned")
            if row[6] is not None:
                raise ArchiveRefusal("pending")
            if tuple(row[2:6]) != expected:
                raise ArchiveRefusal("stale")
            self._connection.execute(
                "UPDATE voice_archive SET pending_count = ?, pending_chain = ?, "
                "pending_generation = ?, pending_seq = ? WHERE conversation_id = ?",
                (*intended, conversation_id),
            )

        self._step(conversation_id, action)

    def _resolve_pending(self, conversation_id: str, pending: Progress, promote: bool) -> None:
        intended = _columns(pending)

        def action(row: Any) -> None:
            if row is None:
                raise ArchiveRefusal("unbound")
            if tuple(row[6:10]) != intended:
                raise ArchiveRefusal("stale")
            if promote:
                self._connection.execute(
                    "UPDATE voice_archive SET committed_count = pending_count, "
                    "committed_chain = pending_chain, committed_generation = pending_generation, "
                    "committed_seq = pending_seq WHERE conversation_id = ?",
                    (conversation_id,),
                )
            self._connection.execute(
                "UPDATE voice_archive SET pending_count = NULL, pending_chain = NULL, "
                "pending_generation = NULL, pending_seq = NULL WHERE conversation_id = ?",
                (conversation_id,),
            )

        self._step(conversation_id, action)

    def promote(self, conversation_id: str, pending: Progress) -> None:
        """Make the pending state committed: the archive now provably holds it."""

        self._resolve_pending(conversation_id, pending, promote=True)

    def clear_pending(self, conversation_id: str, pending: Progress) -> None:
        """Drop the pending state: the archive provably still holds the committed one."""

        self._resolve_pending(conversation_id, pending, promote=False)

    def quarantine(self, conversation_id: str, category: str) -> None:
        """Durably fence a conversation. The first reason recorded is kept."""

        if category not in QUARANTINE_CATEGORIES:
            raise ValueError("quarantine category is not recognized")

        def action(row: Any) -> None:
            if row is None:
                raise ArchiveRefusal("unbound")
            self._connection.execute(
                "UPDATE voice_archive SET quarantine = COALESCE(quarantine, ?) "
                "WHERE conversation_id = ?",
                (category, conversation_id),
            )

        self._step(conversation_id, action)
