"""A saved conversation meets the Hermes home that lasts: what its archive claim may do.

The home here is a real folder: Hermes's tables in ``state.db`` (the SQLite stand-in with the
pinned shapes), the companion's own store under ``plugin-data``, and the real writer, sender,
service and archive operation between them and the saved tail.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from hermes_realtime import archive_claim
from hermes_realtime.archive_claim import settle_archive_claim
from hermes_realtime.companion.archive import VoiceArchive
from hermes_realtime.companion.hermes_compat import HERMES_MODULE, HermesArchivePort
from hermes_realtime.companion.host import VoiceCompanionService
from hermes_realtime.companion.integrity import EXPECTED_HEADER, Fingerprint, Identity, genesis
from hermes_realtime.companion.store import (
    CompanionStore,
    Progress,
    database_holds_voice_rows,
)
from hermes_realtime.conversation import ConversationContextStore, DurableConversation
from hermes_realtime.integration.run_record import (
    lock_run_record,
    unlock_run_record,
    write_run_record,
)
from hermes_realtime.integration.voice_archive import VoiceArchiveSender, archive_event
from hermes_realtime.integration.voice_deletes import VoiceDeletes, voice_deletes_bytes
from hermes_realtime.integration.voice_forget import VoiceForgetSender
from hermes_realtime.integration.voice_tail import (
    ArchiveOutbox,
    OutboxRow,
    ReviewProgress,
    ReviewRange,
    VoiceTailWriter,
    parse_voice_tail,
    voice_tail_bytes,
    without_archive_claim,
)
from hermes_realtime.speech import Transcript

_STAND_IN_PATH = Path(__file__).resolve().parent / "support" / "hermes_state_stand_in.py"
_SPEC = importlib.util.spec_from_file_location("hermes_state_stand_in", _STAND_IN_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_stand_in = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_stand_in)


@pytest.fixture(autouse=True)
def _hermes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, HERMES_MODULE, _stand_in)


_NOTHING_HEARD = DurableConversation(messages=(), prior_work=False)


# --- the pieces ------------------------------------------------------------------------------


class _Link:
    """The companion bridge without its socket: the same events, in the same process."""

    capabilities = frozenset({"voice_archive", "voice_forget"})

    def __init__(self, service: VoiceCompanionService) -> None:
        self._service = service

    async def archive(self, event: Any) -> Any:
        return await self._service.archive(event)

    async def forget(self, event: Any) -> Any:
        return await self._service.forget(event)

    async def close(self) -> None:
        return None


@contextlib.asynccontextmanager
async def _companion(home: Path) -> AsyncIterator[VoiceCompanionService]:
    """One gateway's companion over ``home``, as the plugin composes it."""
    data = home / "plugin-data" / "hermes-realtime"
    data.mkdir(parents=True, exist_ok=True)
    db = _stand_in.SessionDB(home / "state.db")
    store = CompanionStore(data / "voice-companion.db")
    port = HermesArchivePort(db)
    service = VoiceCompanionService(
        VoiceArchive(store, port, lease_ttl_seconds=30.0), store, port)
    await service.start()
    try:
        yield service
    finally:
        await service.close()
        store.close()
        db.close()


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(30):
        while not condition():
            await asyncio.sleep(0.005)


async def _no_sleep(_delay: float) -> None:
    await asyncio.sleep(0)


async def _run(
    tail: Path, home: Path | None, *texts: str, conversation: str = "conv"
) -> str | None:
    """One preview run: hear ``texts``, archive all it can, stop. Returns the sender's fence."""
    writer = VoiceTailWriter(tail, conversation_ids=lambda: conversation)
    context = ConversationContextStore(on_change=writer.update)
    await writer.open(context)
    for text in texts:
        context.record_user_transcript(Transcript(text=text, final=True))
    if home is None:
        await writer.close()
        return None
    async with _companion(home) as service:

        async def connect() -> _Link:
            return _Link(service)

        sender = VoiceArchiveSender(writer, connect, sleep=_no_sleep)
        sender.start()
        try:
            await _until(lambda: sender.fence is not None or not writer._outbox)
        finally:
            await sender.close()
            await writer.close()
        return sender.fence


def _archive(tail: Path) -> ArchiveOutbox:
    parsed = parse_voice_tail(tail.read_bytes(), max_messages=32, max_item_chars=1024)
    assert parsed is not None and parsed.archive is not None
    return parsed.archive


def _stored(home: Path) -> list[tuple[int, str, object]]:
    """Every archived voice row in this home: its seq, its text and the gap it carries."""
    with contextlib.closing(sqlite3.connect(home / "state.db")) as raw:
        rows = raw.execute(
            "SELECT platform_message_id, content, display_metadata FROM messages "
            "WHERE platform_message_id IS NOT NULL ORDER BY id"
        ).fetchall()
    return [
        (int(identity.rsplit(":", 1)[1]), text, _gap(metadata)) for identity, text, metadata in rows
    ]


def _gap(metadata: object) -> object:
    document = json.loads(metadata) if type(metadata) is str else {}
    found = [document]
    while found:
        value = found.pop()
        if type(value) is dict:
            if "gap_before" in value:
                return value["gap_before"]
            found.extend(value.values())
    return None


def _store_path(home: Path) -> Path:
    return home / "plugin-data" / "hermes-realtime" / "voice-companion.db"


def _sessions(home: Path) -> int:
    with contextlib.closing(sqlite3.connect(home / "state.db")) as raw:
        return int(raw.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])


@pytest.fixture
def tail(tmp_path: Path) -> Path:
    (tmp_path / "state").mkdir()
    return tmp_path / "state" / "voice-tail-v1.json"


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "state" / "hermes-home"
    path.mkdir(parents=True)
    return path


async def _claimed(tail: Path, tmp_path: Path) -> None:
    """A tail whose rows 0 and 1 an earlier copy's own home archived."""
    private = tmp_path / "copy-home"
    private.mkdir()
    assert await _run(tail, private, "One", "Two") is None
    assert _archive(tail).cursor == 1


# --- one unbroken chain ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_two_updates_in_a_row_keep_one_archive_growing(
    tail: Path, home: Path, tmp_path: Path
) -> None:
    await _claimed(tail, tmp_path)

    # Before this change the next copy brought a home without the rows the tail claims.
    fresh = tmp_path / "next-copy-home"
    fresh.mkdir()
    before = tail.read_bytes()
    assert await _run(tail, fresh, "Lost") == "identity"
    tail.write_bytes(before)

    # First update: the lasting home is new, and is shown to hold nothing.
    assert settle_archive_claim(tail, home) == "released"
    assert await _run(tail, home, "Three") is None
    assert _stored(home) == [(2, "Three", [0, 1])]

    # Every later update: the home holds what the tail claims, so nothing is reset.
    for seq, text in ((3, "Four"), (4, "Five")):
        saved = tail.read_bytes()
        assert settle_archive_claim(tail, home) == "held"
        assert tail.read_bytes() == saved
        assert await _run(tail, home, text) is None
        assert _stored(home)[-1] == (seq, text, None)
    assert [seq for seq, _, _ in _stored(home)] == [2, 3, 4]
    assert _sessions(home) == 1
    assert _archive(tail).cursor == 4


@pytest.mark.asyncio
async def test_a_build_with_a_private_home_and_back_again(
    tail: Path, home: Path, tmp_path: Path
) -> None:
    await _claimed(tail, tmp_path)
    assert settle_archive_claim(tail, home) == "released"
    assert await _run(tail, home, "Three") is None

    # Back to an older build: its own fresh home refuses, and the tail keeps the rows.
    older = tmp_path / "older-build-home"
    older.mkdir()
    assert await _run(tail, older, "Four") == "identity"
    assert [row.text for row in _archive(tail).rows] == ["Four"]

    # Forward again: the lasting home still holds the claim, and takes what waited.
    assert settle_archive_claim(tail, home) == "held"
    assert await _run(tail, home, "Five") is None
    assert _stored(home) == [(2, "Three", [0, 1]), (3, "Four", None), (4, "Five", None)]


@pytest.mark.asyncio
async def test_an_older_build_that_archived_the_released_rows_itself(
    tail: Path, home: Path, tmp_path: Path
) -> None:
    """The first start of this build released the claim and archived nothing; an older build
    then archived the rows in its private home, so the claim is again one this home lacks."""
    await _claimed(tail, tmp_path)
    assert settle_archive_claim(tail, home) == "released"
    older = tmp_path / "older-build-home"
    older.mkdir()
    assert await _run(tail, older, "Three") is None
    assert _archive(tail).cursor == 2
    assert settle_archive_claim(tail, home) == "released"
    assert await _run(tail, home, "Four") is None
    assert _stored(home) == [(3, "Four", [0, 2])]


@pytest.mark.asyncio
async def test_a_claim_the_home_does_not_match_is_still_refused(
    tail: Path, home: Path, tmp_path: Path
) -> None:
    """Both ways the archive refuses stay as they were: a jump, and a conflicting row."""
    assert await _run(tail, home, "One") is None
    behind = tail.read_bytes()
    assert await _run(tail, home, "Two") is None

    # The tail claims row 2, which this home never had. The home holds rows, so nothing resets.
    ahead = _archive(tail)
    parsed = parse_voice_tail(tail.read_bytes(), max_messages=32, max_item_chars=1024)
    assert parsed is not None
    write_run_record(tail, voice_tail_bytes(
        parsed.conversation, replace(ahead, cursor=2, next_seq=3, review=ReviewProgress())))
    saved = tail.read_bytes()
    assert settle_archive_claim(tail, home) == "held"
    assert tail.read_bytes() == saved
    assert await _run(tail, home, "Four") == "identity"

    # An older tail continues with another row 1 than the home holds.
    tail.write_bytes(behind)
    assert settle_archive_claim(tail, home) == "held"
    assert await _run(tail, home, "Other") == "conflict"
    assert [text for _, text, _ in _stored(home)] == ["One", "Two"]


@pytest.mark.asyncio
async def test_an_empty_outbox_then_a_new_user_row_records_the_gap(
    tail: Path, home: Path, tmp_path: Path
) -> None:
    await _claimed(tail, tmp_path)
    assert _archive(tail).rows == ()
    assert settle_archive_claim(tail, home) == "released"
    assert _archive(tail).gap == (0, 1)
    assert await _run(tail, None) is None  # A run that hears nothing and never connects.
    assert settle_archive_claim(tail, home) == "no_claim"
    assert await _run(tail, home, "Three") is None
    assert _stored(home) == [(2, "Three", [0, 1])]


# --- what the home shows ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_fresh_record_that_covers_no_row_releases_the_claim(
    tail: Path, home: Path, tmp_path: Path
) -> None:
    """A start whose archive was refused leaves a record and a session, and no row."""
    await _claimed(tail, tmp_path)
    assert await _run(tail, home, "Three") == "identity"
    with contextlib.closing(CompanionStore(_store_path(home))) as store:
        assert store.read("conv") is not None
    assert settle_archive_claim(tail, home) == "released"
    assert await _run(tail, home) is None
    assert _stored(home) == [(2, "Three", [0, 1])]
    assert _sessions(home) == 1


@pytest.mark.asyncio
async def test_a_home_that_serves_another_conversation_releases_the_claim(
    tail: Path, home: Path, tmp_path: Path
) -> None:
    await _claimed(tail, tmp_path)
    other = tmp_path / "other-tail.json"
    assert await _run(other, home, "Elsewhere", conversation="conv2") is None
    assert settle_archive_claim(tail, home) == "released"


@pytest.mark.asyncio
async def test_an_id_is_never_a_pattern_that_finds_another_conversations_rows(
    tail: Path, home: Path
) -> None:
    assert await _run(tail, home, "One", conversation="aXb") is None
    database = home / "state.db"
    assert database_holds_voice_rows(database, "aXb")
    assert not database_holds_voice_rows(database, "a_b")
    assert not database_holds_voice_rows(database, "aX")


@pytest.mark.asyncio
async def test_a_row_stored_before_its_position_was_confirmed_keeps_the_claim(
    tail: Path, home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The process dies between Hermes's commit and the companion's own: position pending."""
    assert await _run(tail, home, "One") is None

    def crash(*_arguments: object) -> None:
        raise KeyboardInterrupt

    real = CompanionStore.promote
    monkeypatch.setattr(CompanionStore, "promote", crash)
    writer = VoiceTailWriter(tail, conversation_ids=lambda: "conv")
    context = ConversationContextStore(on_change=writer.update)
    await writer.open(context)
    context.record_user_transcript(Transcript(text="Two", final=True))
    with contextlib.suppress(KeyboardInterrupt):
        async with _companion(home) as service:
            await service.archive(archive_event(await writer.next_batch()))
    await writer.close()
    monkeypatch.setattr(CompanionStore, "promote", real)

    assert [text for _, text, _ in _stored(home)] == ["One", "Two"]
    saved = tail.read_bytes()
    assert settle_archive_claim(tail, home) == "pending"
    assert tail.read_bytes() == saved
    # The companion settles it as it always did, and the resent row is already there.
    assert await _run(tail, home, "Three") is None
    assert [text for _, text, _ in _stored(home)] == ["One", "Two", "Three"]


@pytest.mark.asyncio
async def test_a_lost_store_beside_an_intact_database_never_forks_the_archive(
    tail: Path, home: Path
) -> None:
    assert await _run(tail, home, "One") is None
    _store_path(home).unlink()
    saved = tail.read_bytes()
    assert settle_archive_claim(tail, home) == "store_missing"
    assert tail.read_bytes() == saved
    # That start's companion makes a new store with a fresh record, and refuses. The next
    # start therefore meets a fresh record with the old rows behind it.
    assert await _run(tail, home, "Two") == "identity"
    with contextlib.closing(CompanionStore(_store_path(home))) as store:
        record = store.read("conv")
        assert record is not None
        assert record.committed is None or record.committed.cursor is None
    saved = tail.read_bytes()
    assert settle_archive_claim(tail, home) == "rows_without_record"
    assert tail.read_bytes() == saved
    assert [text for _, text, _ in _stored(home)] == ["One"]


def _cursor_at(seq: int) -> Progress:
    return Progress(Fingerprint(seq + 1, "0" * 64), Identity(0, seq))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ("quarantined", "quarantined"),
        ("deleted", "deleted"),
        ("tombstoned", "deleted"),
        ("unreadable", "store_unreadable"),
        ("two_stores", "store_ambiguous"),
        ("database_unreadable", "store_unreadable"),
    ],
)
async def test_any_other_state_of_the_home_resets_nothing(
    tail: Path, home: Path, tmp_path: Path, state: str, expected: str
) -> None:
    await _claimed(tail, tmp_path)
    assert await _run(tail, home, "Three") == "identity"  # A fresh record, which would release.
    path = _store_path(home)
    if state == "quarantined":
        with contextlib.closing(CompanionStore(path)) as store:
            store.quarantine("conv", "mismatch")
    elif state == "deleted":
        with contextlib.closing(CompanionStore(path)) as store:
            assert store.tombstone("conv", 0)
        with contextlib.closing(sqlite3.connect(path)) as raw:
            raw.execute("DELETE FROM voice_archive")
            raw.commit()
    elif state == "tombstoned":
        with contextlib.closing(sqlite3.connect(path)) as raw:
            raw.execute("UPDATE voice_archive SET tombstone = 0")
            raw.commit()
    elif state == "unreadable":
        path.write_bytes(b"this is not a database, and it is long enough to be read as one" * 8)
    elif state == "two_stores":
        other = home / "plugin-data" / "another" / path.name
        other.parent.mkdir()
        shutil.copyfile(path, other)
    else:
        (home / "state.db").write_bytes(b"this is not a database at all" * 20)
    saved = tail.read_bytes()
    assert settle_archive_claim(tail, home) == expected
    assert tail.read_bytes() == saved


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [LookupError, MemoryError, KeyboardInterrupt, SystemExit])
async def test_an_error_while_reading_keeps_the_claim_but_a_stop_still_stops(
    tail: Path, home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    error: type[BaseException],
) -> None:
    await _claimed(tail, tmp_path)
    assert await _run(tail, home, "Three") == "identity"  # A fresh record, which would release.

    def fail(*_arguments: object) -> bool:
        raise error

    saved = tail.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(archive_claim, "database_holds_voice_rows", fail)
        if issubclass(error, Exception):
            assert settle_archive_claim(tail, home) == "store_unreadable"
        else:
            with pytest.raises(error):
                settle_archive_claim(tail, home)
    assert tail.read_bytes() == saved
    # Neither way leaves the tail locked: the next start settles it.
    assert settle_archive_claim(tail, home) == "released"


@contextlib.contextmanager
def _denied(path: Path) -> Iterator[None]:
    """Windows lets nobody read ``path`` or what it holds; the owner can still undo that."""
    if sys.platform != "win32":
        pytest.skip("Windows access control")
    everyone = "*S-1-1-0"

    def change(*arguments: str) -> None:
        subprocess.run(["icacls", str(path), *arguments], check=True, capture_output=True)

    inherited = "(OI)(CI)" if path.is_dir() else ""
    try:
        change("/deny", f"{everyone}:{inherited}(RD,X,RA,REA)")
        yield
    finally:
        change("/remove:d", everyone)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("denied", "expected"),
    [
        ("plugin-data", "store_unreadable"),
        ("plugin-data/hermes-realtime", "store_unreadable"),
        ("plugin-data/hermes-realtime/voice-companion.db", "store_unreadable"),
        ("plugin-data/another", "store_unreadable"),
        ("state.db", "store_unreadable"),
        (".", "store_unreadable"),
        ("..", "tail_unreadable"),
    ],
)
async def test_what_cannot_be_read_is_never_taken_for_absent(
    tail: Path, home: Path, tmp_path: Path, denied: str, expected: str
) -> None:
    await _claimed(tail, tmp_path)
    assert await _run(tail, home, "Three") == "identity"  # A fresh record, which would release.
    if denied.endswith("another"):
        second = home / denied / "voice-companion.db"
        second.parent.mkdir()
        shutil.copyfile(_store_path(home), second)
    saved = tail.read_bytes()
    with _denied((home / denied).resolve()):
        assert settle_archive_claim(tail, home) == expected
    assert tail.read_bytes() == saved


@pytest.mark.asyncio
async def test_a_folder_that_cannot_be_listed_may_hold_a_store(
    tail: Path, home: Path, tmp_path: Path
) -> None:
    """No store and no database is seen: only the folder says that something may be there."""
    await _claimed(tail, tmp_path)
    folder = _store_path(home).parent
    folder.mkdir(parents=True)
    saved = tail.read_bytes()
    for unreadable in (folder, folder.parent):
        with _denied(unreadable):
            assert settle_archive_claim(tail, home) == "store_unreadable"
        assert tail.read_bytes() == saved
    assert settle_archive_claim(tail, home) == "released"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("left", "expected"),
    [
        ("state.db-wal", "store_missing"),
        ("state.db-journal", "store_missing"),
        ("plugin-data/hermes-realtime/voice-companion.db-journal", "store_unreadable"),
    ],
)
async def test_what_a_lost_file_left_behind_still_counts(
    tail: Path, home: Path, tmp_path: Path, left: str, expected: str
) -> None:
    await _claimed(tail, tmp_path)
    (home / left).parent.mkdir(parents=True, exist_ok=True)
    (home / left).write_bytes(b"rows not yet moved into the file that is gone")
    saved = tail.read_bytes()
    assert settle_archive_claim(tail, home) == expected
    assert tail.read_bytes() == saved


@pytest.mark.asyncio
async def test_an_empty_store_does_not_answer_for_a_database_that_left_its_log(
    tail: Path, home: Path, tmp_path: Path
) -> None:
    await _claimed(tail, tmp_path)
    assert await _run(tail, home, "Three") == "identity"
    (home / "state.db").unlink()
    (home / "state.db-wal").write_bytes(b"rows")
    saved = tail.read_bytes()
    assert settle_archive_claim(tail, home) == "store_unreadable"
    assert tail.read_bytes() == saved


@pytest.mark.asyncio
@pytest.mark.parametrize("dies_at", ["create_session", "promote"])
async def test_a_creation_that_never_finished_covers_no_row(
    tail: Path, home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dies_at: str
) -> None:
    """The first start died while the archive was being created: a pending state, and no row."""
    await _claimed(tail, tmp_path)

    class Killed(BaseException):
        pass

    def crash(*_arguments: object) -> None:
        raise Killed

    owner = HermesArchivePort if dies_at == "create_session" else CompanionStore
    writer = VoiceTailWriter(tail, conversation_ids=lambda: "conv")
    context = ConversationContextStore(on_change=writer.update)
    await writer.open(context)
    context.record_user_transcript(Transcript(text="Three", final=True))
    with monkeypatch.context() as patch:
        patch.setattr(owner, dies_at, crash)
        with contextlib.suppress(Killed):
            async with _companion(home) as service:
                await service.archive(archive_event(await writer.next_batch()))
    await writer.close()
    with contextlib.closing(CompanionStore(_store_path(home))) as store:
        record = store.read("conv")
        assert record is not None and record.committed is None
        assert record.pending is not None and record.pending.cursor is None

    assert settle_archive_claim(tail, home) == "released"
    # The companion finishes the creation, takes the rows, and opens on them again.
    assert await _run(tail, home, "Four") is None
    assert _stored(home) == [(2, "Three", [0, 1]), (3, "Four", None)]
    assert await _run(tail, home, "Five") is None
    assert _archive(tail).cursor == 4


def test_a_store_without_a_database_answers_for_itself(tail: Path, home: Path) -> None:
    """The companion's store came first and Hermes's database never did: no row can exist."""
    write_run_record(tail, voice_tail_bytes(
        _NOTHING_HEARD,
        _outbox(cursor=4, next_seq=5),
    ))
    _store_path(home).parent.mkdir(parents=True)
    CompanionStore(_store_path(home)).close()
    assert settle_archive_claim(tail, home) == "released"


def test_a_position_recorded_without_a_database_still_keeps_the_claim(
    tail: Path, home: Path
) -> None:
    write_run_record(tail, voice_tail_bytes(
        _NOTHING_HEARD,
        _outbox(cursor=4, next_seq=5),
    ))
    _store_path(home).parent.mkdir(parents=True)
    with contextlib.closing(CompanionStore(_store_path(home))) as store:
        first = Progress(genesis(EXPECTED_HEADER), None)
        store.bind("conv", "voice_" + "0" * 32, first)
        store.promote("conv", first)
        store.begin_pending("conv", first, _cursor_at(4))
        assert settle_archive_claim(tail, home) == "pending"
        store.promote("conv", _cursor_at(4))
    assert settle_archive_claim(tail, home) == "held"


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting", [True, False])
async def test_a_released_conversation_is_not_reported_deleted_by_the_host_alone(
    tail: Path, home: Path, tmp_path: Path, waiting: bool
) -> None:
    """The earlier copy still holds the rows, so no delete is complete before one is sent."""
    await _claimed(tail, tmp_path)
    if waiting:
        assert await _run(tail, None, "Three") is None
    assert settle_archive_claim(tail, home) == "released"
    writer = VoiceTailWriter(tail, conversation_ids=lambda: "next")
    context = ConversationContextStore(on_change=writer.update)
    await writer.open(context)
    old = await writer.request_forget(context)
    assert old == ("conv", 0)
    assert writer.pending_deletes == (old,) and writer.delete_outcome is None
    await writer.close()


@pytest.mark.asyncio
async def test_a_delete_that_stays_pending_holds_up_no_later_conversation(
    tail: Path, home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The companion never held the deleted conversation, so it refuses the delete for good."""
    await _claimed(tail, tmp_path)
    assert settle_archive_claim(tail, home) == "released"
    writer = VoiceTailWriter(tail, conversation_ids=lambda: "next")
    context = ConversationContextStore(on_change=writer.update)
    await writer.open(context)
    old = await writer.request_forget(context)
    capsys.readouterr()
    refused = 0
    async with _companion(home) as service:

        async def connect() -> _Link:
            return _Link(service)

        async def again(_seconds: float) -> None:
            nonlocal refused
            refused += 1
            await asyncio.sleep(0)

        deletes = VoiceForgetSender(writer, connect, sleep=again)
        archive = VoiceArchiveSender(writer, connect, sleep=_no_sleep)
        deletes.start()
        archive.start()
        try:
            await _until(lambda: refused > 0)
            for text in ("Four", "Five"):
                context.record_user_transcript(Transcript(text=text, final=True))
                await _until(lambda: not writer._outbox)
            before = refused
            await _until(lambda: refused > before)
        finally:
            await archive.close()
            await deletes.close()
            await writer.close()
    assert archive.fence is None
    assert _stored(home) == [(0, "Four", None), (1, "Five", None)]
    assert writer.pending_deletes == (old,)
    assert "[voice-forget-send] " in capsys.readouterr().out


# --- the tail itself -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_tail_that_claims_nothing_is_left_alone(tail: Path, home: Path) -> None:
    assert settle_archive_claim(tail, home) == "no_claim"
    assert list(tail.parent.iterdir()) == [home]  # Not even a lock file.
    assert await _run(tail, None, "One") is None
    saved = tail.read_bytes()
    assert settle_archive_claim(tail, home) == "no_claim"
    assert tail.read_bytes() == saved


@pytest.mark.asyncio
async def test_a_tail_a_host_holds_or_nobody_can_read_is_left_alone(
    tail: Path, home: Path, tmp_path: Path
) -> None:
    await _claimed(tail, tmp_path)
    saved = tail.read_bytes()
    owner = lock_run_record(tail)
    assert owner is not None
    try:
        assert settle_archive_claim(tail, home) == "tail_held"
    finally:
        unlock_run_record(owner)
    assert tail.read_bytes() == saved
    tail.write_bytes(saved + b"!")
    assert settle_archive_claim(tail, home) == "tail_unreadable"
    assert tail.read_bytes() == saved + b"!"
    tail.write_bytes(saved)
    # The lock was given back each time.
    assert settle_archive_claim(tail, home) == "released"


@pytest.mark.asyncio
async def test_a_write_that_fails_changes_nothing_and_the_next_start_repeats_it(
    tail: Path, home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _claimed(tail, tmp_path)
    saved = tail.read_bytes()

    def refuse(*_arguments: object) -> None:
        raise PermissionError("held open")

    with monkeypatch.context() as patch:
        patch.setattr(archive_claim, "write_run_record", refuse)
        assert settle_archive_claim(tail, home) == "tail_unwritable"
    assert tail.read_bytes() == saved
    assert settle_archive_claim(tail, home) == "released"
    released = tail.read_bytes()
    # A start that dies right after the write leaves the next one nothing to do.
    assert settle_archive_claim(tail, home) == "no_claim"
    assert tail.read_bytes() == released


@pytest.mark.asyncio
async def test_a_pending_delete_is_never_discarded(
    tail: Path, home: Path, tmp_path: Path
) -> None:
    await _claimed(tail, tmp_path)
    deletes = tail.with_name("voice-tail-v1.deletes.json")
    record = voice_deletes_bytes(VoiceDeletes(pending=(("conv", 0),)))
    write_run_record(deletes, record)
    assert settle_archive_claim(tail, home) == "released"
    assert deletes.read_bytes() == record

    # A version-4 tail still carries its delete itself, and is only read.
    write_run_record(tail, voice_tail_bytes(
        _NOTHING_HEARD, _outbox(conversation_id="later", generation=1, cursor=4, next_seq=5)))
    document = json.loads(tail.read_bytes())
    document |= {"version": 4, "pending_forget": ["conv", 0], "forget_complete": False}
    tail.write_bytes(json.dumps(document).encode("utf-8"))
    saved = tail.read_bytes()
    parsed = parse_voice_tail(saved, max_messages=32, max_item_chars=1024)
    assert parsed is not None and parsed.pending_forget is not None
    assert settle_archive_claim(tail, home) == "delete_pending"
    assert tail.read_bytes() == saved


@pytest.mark.parametrize("argument", ["tail", "home"])
def test_only_exact_paths_are_accepted(tail: Path, home: Path, argument: str) -> None:
    arguments: dict[str, Any] = {"tail": tail, "home": home}
    arguments[argument] = str(arguments[argument])
    with pytest.raises(TypeError):
        settle_archive_claim(**arguments)


# --- the rewritten archive section -----------------------------------------------------------


def _row(seq: int, role: str = "user", gap: tuple[int, int] | None = None) -> OutboxRow:
    return OutboxRow(seq, role, f"row {seq}", False, 1_700_000_000.0 + seq, gap)


def _outbox(**fields: Any) -> ArchiveOutbox:
    return ArchiveOutbox(**({
        "conversation_id": "conv", "generation": 0, "next_seq": 0, "settled": 0,
        "cursor": None, "rows": (), "frozen": 0, "gap": None, "review": None,
    } | fields))


_REVIEWED = ReviewProgress(
    cursor=2, users=3, reviewed_users=2, pending=ReviewRange("conv", 0, 3, 4, 3, False),
    rows=((3, True, 40), (4, False, 40)), recent=((2, True, 40),),
)


@pytest.mark.parametrize(
    ("rows", "gap", "next_seq", "kept", "left"),
    [
        # Nothing waits: the whole claim is a gap for the next user row.
        ((), None, 5, (), (0, 4)),
        # A gap that already waited is part of it.
        ((), (5, 7), 8, (), (0, 7)),
        # The first kept user row carries the claim, merged with its own gap.
        ((_row(5),), None, 6, (_row(5, gap=(0, 4)),), None),
        ((_row(8, gap=(5, 7)),), None, 9, (_row(8, gap=(0, 7)),), None),
        # Only a user row carries a gap, so answers before it join the gap.
        ((_row(5, "assistant"), _row(6)), None, 7, (_row(6, gap=(0, 5)),), None),
        ((_row(5, "assistant"), _row(6, "assistant")), None, 7, (), (0, 6)),
        ((_row(5, "assistant"),), (6, 7), 8, (), (0, 7)),
        # Later gaps stay where they are.
        ((_row(5), _row(6, "assistant"), _row(9, gap=(7, 8))), (10, 11), 12,
         (_row(5, gap=(0, 4)), _row(6, "assistant"), _row(9, gap=(7, 8))), (10, 11)),
    ],
)
def test_the_claim_becomes_one_gap_and_every_kept_row_stays(
    rows: tuple[OutboxRow, ...], gap: tuple[int, int] | None, next_seq: int,
    kept: tuple[OutboxRow, ...], left: tuple[int, int] | None,
) -> None:
    before = _outbox(
        cursor=4, next_seq=next_seq, rows=rows, gap=gap, frozen=len(rows), review=_REVIEWED,
        generation=3,
    )
    after = without_archive_claim(before)
    assert after == _outbox(
        next_seq=next_seq, rows=kept, gap=left, review=ReviewProgress(), generation=3)
    # What it writes is a tail the next host reads back.
    raw = voice_tail_bytes(_NOTHING_HEARD, after)
    parsed = parse_voice_tail(raw, max_messages=32, max_item_chars=1024)
    assert parsed is not None and parsed.archive == after


def test_a_section_without_a_claim_is_not_rewritten() -> None:
    with pytest.raises(ValueError):
        without_archive_claim(_outbox(rows=(_row(0),), next_seq=1))
