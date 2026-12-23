# Local Hermes bridge

`hermes-realtime` communicates with the loaded Hermes plugin through an authenticated, loopback-only NDJSON socket. The realtime worker never consumes Hermes's internal completion queue.

## Hermes backends

Hermes v0.20 needs no realtime-specific core patch and loads the plugin through its public
`PluginManager`. The plugin currently exposes no Hermes-turn command surface from which to retain
the lifecycle API's active-parent authority. Local-bridge dispatch therefore fails closed on
v0.20; realtime asynchronous work uses the authenticated full-host `/v1/runs` adapter instead.
The plugin does not retain opaque lifecycle capabilities, start supervisor threads, or claim
cancellation authority it cannot exercise.

This does not remove a shipping realtime feature. Both current executable hosts are independent
of the plugin bridge: `hermes-realtime-host` uses `HermesApiTaskSession`, while
`hermes-realtime-local` remains intentionally conversation-only. The full host retains concurrent
background work, proactive terminal updates, exact task cancellation, approval decisions, natural
work tools, browser projection/replay, and bounded shutdown on v0.20. The bridge implementation is
kept exported and tested as the v0.19 backend and protocol reference rather than deleted.

The v0.20 lifecycle surface also does not restore completion correlation by itself. Its
`subagent_stop` hook does not carry the exact `delegation_id` required by the bridge completion
router. A future in-process v0.20 bridge therefore requires both safe out-of-turn dispatch/cancel
authority and exact terminal correlation; adding only one half must remain fail-closed.

The v0.19 compatibility backend requires the companion patch's three additive behaviors:

1. `PluginContext.dispatch_reserved_delegation(args, delegation_id)` submits one asynchronous
   top-level `delegate_task` under the exact supplied handle and fails closed;
2. asynchronous `subagent_stop` hooks include that exact `delegation_id`;
3. `PluginContext.interrupt_delegation(delegation_id)` signals one exact running delegation.

Reserved dispatch requires an active top-level parent agent in the hosting Hermes process.
Starting the bridge without that context is permitted, but dispatch requests are rejected rather
than silently running synchronously or detached from a Hermes session.

Synchronous and capacity-fallback delegations report `delegation_id=None`. A completion hook proves child execution stopped; it does not prove that another Hermes delivery adapter consumed its completion record.

## Plugin host

After Hermes loads the `hermes-realtime` plugin, construct a bridge around the registered runtime:

```python
import secrets

from hermes_realtime.hermes_plugin import create_local_bridge
from hermes_realtime.integration import SessionBindings

bindings = SessionBindings()
bindings.bind("participant_001", "session_001")

# Provision this out of band to the worker. Do not log it or expose it to a browser.
token = secrets.token_urlsafe(32)
bridge = create_local_bridge(bindings=bindings, token=token)
await bridge.start()
```

The server rejects non-loopback bind addresses, malformed participant identifiers, invalid tokens, and NDJSON lines larger than 64 KiB. It counts unauthenticated sockets toward the connection limit, requires authentication within the configured timeout, and bounds shutdown even if a connection or completion task stalls. Protocol free-text fields are limited to 8,192 characters. Completed summaries have a separate 4,096-Unicode-scalar limit; reasons remain limited to 1,024 characters. Oversized completion fields are refused before claiming terminal authority, rather than sliced. The wire-line byte limit still applies.

The default limits are `authentication_timeout=5.0`, `max_connections=32`, and `shutdown_timeout=5.0`. Override them through `LocalHermesBridgeServer` only when the local deployment requires different bounds. Completion-hook ingress is deduplicated by exact run ID and bounded by `max_pending_completions` before cross-thread loop scheduling. Call `await bridge.close()` during plugin shutdown. Closing is terminal for that bridge instance; construct a new bridge and service for a new lifecycle rather than restarting an instance whose routes and completion subscription were discarded.

Plugin registration succeeds when Hermes exposes either the v0.20 lifecycle contract or all three
v0.19 exact-delegation APIs. Under v0.20, registration provides packaging compatibility while
bridge dispatch rejects with the full-host route. Registration fails when neither complete host
surface is available. Do not apply the v0.19 companion patch to v0.20.

The upgrade qualification gate is `scripts/real_hermes_api_gate.py`. It observes the operator's
installed runtime from the outside, the way the full host meets it, and simulates nothing: run it
with the install's own interpreter while the installed `hermes gateway` is running.

```powershell
& "$env:LOCALAPPDATA\hermes\hermes-agent\venv\Scripts\python.exe" scripts\real_hermes_api_gate.py
```

`--hermes-home` defaults to `HERMES_HOME`, else the installer's default home, and
`--hermes-api-url` to the full host's default, `http://127.0.0.1:8642`; pass the same URL the host
is given. Every observation is bound to the process under test:

1. **Identity.** This interpreter's `hermes_cli` must be exactly the installer's checkout,
   `<home>/hermes-agent`, and its own attestation must name every field: the Hermes version,
   the checkout's detached commit, and the hermes-realtime wheel imported from exactly that
   checkout's `venv`, identified by the SHA-256 of the wheel's installed `RECORD` (which hashes
   every file it put down). An editable install or any other source is refused: only a built
   wheel names exact content. The gate refuses a checkout with tracked changes, because no
   commit describes that code.
2. **Endpoint.** `API_SERVER_KEY` and the companion endpoint come from `<home>/.env` through the
   full host's own loaders; only a literal loopback API URL is accepted.
3. **The serving process.** The gateway names its process through the authenticated
   `GET /health/detailed`. A real bridge hello with the companion must offer `voice_archive`,
   `voice_review` and `runtime_attestation`, and the attestation must name that same process
   (otherwise another process, such as a CLI or cron run, owns the companion) and exactly the
   identity inspected in step 1, `RECORD` hash included (otherwise the gateway is still running
   what it loaded before an update, a reinstall or a rebuilt wheel of the same version: restart
   it). The gate never discovers plugins in its own process.
4. **Behaviors.** Through `HermesApiTaskSession`, the class the host uses, it dispatches work
   that must complete, rejects an actionable approval and requires the run to complete without
   running the command, and stops a run that must end interrupted, not completed.
5. **Cleanup.** After the session closes, every run Hermes admitted for it must read back
   through `GET /v1/runs/{run_id}` as 200 with that run's terminal status; `stopping` is not
   terminal. A refusal still reads the runs back and counts those left running.
6. **End.** `/health/detailed` must name the same process at the end: a gateway that restarted
   during the gate fails it, even though its runs read back as `interrupted`.

It prints exactly one line on stdout and nothing on stderr. A pass prints the JSON record: the
Hermes version, commit and whether that pair is the qualification baseline (v0.21.0 at
`29112bef`, a reference rather than a version ceiling); the candidate's version and install
kind; the negotiated capabilities; each behavior's terminal status; and the cleanup counts. A
refusal, including a bad argument, a missing default home or an interpreter that cannot import
the gate, prints one `[real-hermes-gate]` marker with the stage, a bounded category, the
failure's type and, once runs were admitted, `left_running`. Markers other components print
while the gate runs are folded into that line under `components` (at most 8, each at most 512
characters), and library log records at WARNING and above are counted under
`log: {logger: {level: count}}`, never printed. Process IDs, paths, commits and record hashes
are compared, never printed beyond the record.

The refusal categories:

- `not_install`: this interpreter's Hermes is not the checkout at `<home>/hermes-agent`.
- `unnamed`: a field of the install cannot be named: no detached commit, no single installed
  wheel `RECORD`, `hermes_realtime` imported from anywhere but the install's wheel, or an
  unreadable Hermes version.
- `no_companion`: the `.env` names no companion endpoint.
- `health`: `/health/detailed` did not name the gateway's process.
- `hello_refused`: a wrong token, or a gateway still running a plugin without runtime
  attestation or the authenticated hello: restart the gateway.
- `capability`: the companion does not offer every capability the gate asks for.
- `foreign_companion`: another process, not the gateway, owns the companion.
- `restart_gateway`: the gateway is still running what it loaded before an update, a
  reinstall or a rebuilt wheel: restart it.
- `behavior`: a dispatch, approval or cancellation did not end exactly as required.
- `left_running`: a run the gate created did not read back as terminal.
- `gateway_restarted`: the gateway's process changed during the gate.
- `arguments`: the command line was not understood.
- `error`: anything else; the failure's type names it.

What it does not prove:

- Processes a run spawned (a terminal command's children) are not checked; Hermes reaps those
  on stop.
- Edits to the installed wheel's files in `site-packages` after it was installed: `RECORD` is
  the installer's list of what it put down, and is not recomputed from the files.
- Hermes edits that were uncommitted when the gateway loaded and reverted before the gate ran:
  the commit is read from `HEAD` only, and the tracked-changes check sees the tree as it is now.

With `HERMES_REALTIME_LIVEKIT_LOCAL=1`, it also starts and closes the actual full-host
configuration used by Desktop against the same gateway: Codex natural-work tools, the
`natural_v1` conversation profile, knowledge overlap/recovery, Moonshine v2 Medium, and Kokoro.
Spoken-turn media remains covered by the LiveKit acceptance tests.

Paths that differ only in case are exempt from the tracked-changes refusal on a
case-insensitive checkout only while their one file on disk matches one of their committed
versions: `29112bef` tracks such paths, and Windows can hold only one of each.

## Protocol 0.3: the hello, voice archive, review, memory and deletion

The hello authenticates both sides, the bridge token never crosses the wire, and neither side
discloses anything but proofs before both have proved the token:

1. The client sends `{"participant_id", "protocol_version": "0.3", "capabilities": [...],
   "client_nonce"}`, with nothing secret in it.
2. The server answers `{"ok": true, "protocol_version": "0.3", "server_nonce", "proof"}`, or
   `{"ok": false}`. The welcome carries nothing else: no capabilities and no metadata.
3. The client checks the server's proof in constant time, and sends nothing more until it
   verifies. It then sends `{"proof"}`.
4. The server checks the client's proof and routes nothing on the connection, and tells it
   nothing more, before it verifies. It then sends the final acceptance:
   `{"accepted", "capabilities": [...]}` with the requested capabilities it offers, plus the
   metadata those capabilities carry. `accepted` is a third proof that binds them.
   `connect` returns only after that proof verifies, and the client believes nothing the
   acceptance carries, `runtime` included, before then.

Each proof is the lowercase hex HMAC-SHA256, keyed by the token, of one canonical JSON
transcript (sorted keys, no spaces, ASCII). The transcript holds:
- the `role`: `server`, `client` or `accept`;
- the protocol version and the participant;
- both nonces;
- the sorted requested capabilities;
- `negotiated`, the sorted negotiated capabilities;
- `metadata`: an object holding exactly the acceptance's `review_interval` and `runtime` that
  are present, exactly as sent, and `{}` when neither was negotiated.

The `server` and `client` proofs come before anything is negotiated, so their `negotiated`
and `metadata` are `null`. A proof therefore cannot be replayed into another handshake,
reflected into another role, or spliced onto an acceptance whose capabilities or metadata
were changed. Nonces are 32 bytes from the `secrets` module, as 64 lowercase hex characters,
and are fresh for every handshake. Each side bounds the handshake inside it: the client with
`handshake_timeout` (10 seconds by default), the server with its authentication timeout.

`mutual_auth` is a required capability: it is in every hello and every acceptance, and either
side refuses a peer without it. There is no fallback to the token hello: any fallback would
put the token back on the wire, so both sides of the bridge upgrade together. A hello that
still carries a `token` key is refused as `shape`. A hello of another version, with an
unknown or repeated capability, or with any other key, is refused too.

The handshake authenticates the peers, not the connection after it. A process that could
relay the loopback connection between the two real peers could read or alter the frames
that follow, so the bridge claims no channel integrity or confidentiality beyond the hello.
This is hardening inside the trusted single-user boundary in [SECURITY.md](../SECURITY.md).
The realtime host's bearer for the Hermes API server has the token-in-the-request shape
the hello used to have. Changing it needs support on the Hermes side, so it remains a
boundary limit. The voice capabilities are
`voice_archive`, `voice_review`, `voice_memory` and `voice_forget`, offered by the ready companion.
Memory is an additive 0.3 capability, not a new wire version; peers without it keep
dispatch, archive and review on their existing connections. An acceptance that
negotiates review also carries its profile's bounded `review_interval`. Realtime
sends no voice event on a connection whose acceptance did not list it, and the server closes
a connection that sends one anyway. A voice connection carries voice events only.

A failed handshake leaves one marker on each side that refused, naming what actually
happened. The category is set where the failure is decided, never ahead of it, and a side's
own cancellation is no refusal: a caller cancelling `connect`, or the server closing
mid-handshake, leaves no marker. On the server, `[hermes-bridge-hello]` has one of these:
- `shape`: no well-formed hello arrived. It was malformed or too long, or the client left
  before sending one.
- `participant`;
- `version`;
- `capability`;
- `nonce`;
- `proof`: the client's answer was no valid proof. It was wrong, malformed or too long.
- `abandoned`: the client left after the welcome, before proving or before the acceptance
  reached it, as it does when it refuses a welcome.
- `deadline`: the authentication timeout expired first.

On the client, `[hermes-bridge-welcome]` has one of these:
- `shape`: no well-formed welcome arrived. It was a refusal, malformed or too long, or it
  was cut off.
- `proof`: the server's proof failed.
- `acceptance`: no valid authenticated acceptance arrived. It was forged, malformed, or
  carried a capability that was not requested; or it, or the client's proof, was cut off.
- `runtime`: a verified acceptance carried an invalid attestation.
- `deadline`: the handshake timed out.

Markers never carry the token, a nonce, a proof or the participant.

`runtime_attestation` is offered by a companion the plugin built, which captured what its
process loaded once, when Hermes loaded the plugin. An acceptance that negotiates it carries
`runtime{pid, hermes_version, hermes_commit, realtime_version, realtime_install,
realtime_record}`, and an acceptance that does not must not. `hermes_commit` is the checkout's
detached commit read from `.git/HEAD`, or `unknown`. `realtime_install` is `wheel` when
`hermes_realtime` was imported from exactly the install `venv`'s
`site-packages/hermes_realtime/__init__.py`, else `elsewhere`; `realtime_record` is then the
SHA-256 of that wheel's single installed `RECORD`, else `unknown`. A process whose install
cannot be read attests every field as `unknown` or `elsewhere`. The model is strict: exact
types, `pid` in `[1, 2^53 - 1]`, versions of 1 to 64 characters of `[0-9A-Za-z.+_-]`, lowercase
hex hashes, and no other field; the client refuses an acceptance that breaks it. The
capability is additive, so existing clients and servers are unchanged; a plugin that predates
it refuses the hello, since the capability is unknown to it.

Versions are mixed on purpose: the hello and every voice event name `protocol_version`
`"0.3"` explicitly (a voice event without it is refused), while the work events
(`work.*`, `control.*`) keep `"0.1"`. The two event families parse separately, and
neither parser accepts the other's events.

Memory uses a dedicated subscription connection. One
`voice_memory{conversation_id, generation}` request receives ordered
`voice_memory_snapshot{conversation_id, generation, revision, memory, user, truncated}`
events. Each block is capped at 4,096 UTF-8 bytes. A
`voice_memory_refused{conversation_id, generation, category}` event clears the foreground
snapshot for binding, integrity or unavailable states. Transient `pending` and memory-read
`capacity` refusals retain the last snapshot while the connection remains bound; disconnect
still clears it. Revisions order snapshots within a connection, not across companion restarts.
The foreground keeps a per-connection revision high-watermark. No refusal lowers that
mark; a later snapshot must have a revision at least as high, and an equal revision is
accepted.
Reconnect delays grow to a bounded maximum after connection or stream failures, including
failures after a successful handshake. The delay resets only when the connection delivers
its first valid snapshot.
The companion reads its bound profile through Hermes's native memory parser, sanitizer
and renderer at subscription open and after a review finishes. Reads use bounded file
input, Hermes's configured character limits and the rendered byte cap. Oversize input
keeps the longest suffix of whole sanitized entries that fits both limits, with the
truncation marker first. Newest entries win, including repeated entries. A bounded tail
read discards any partial first entry before Hermes parses the remaining complete entries.

The foreground never waits for this read on a turn. It uses the latest received snapshot
as context data explicitly labelled untrusted. Memory does not add tool permissions. A new
conversation can read before its first archived row without creating an archive session.
An existing binding must be verified and ready. Quarantine, generation changes, binding/integrity refusals
and connection loss clear memory. Missing or unsupported capability leaves voice running
without memory; no periodic refresh or second durable memory store is introduced.

**Authority qualification:** ADR criterion 17 compares admitted calls with and without
memory under identical forced model behavior. It also checks that refresh alone starts no
foreground turn or tool call, that the model cannot grant approval, and that memory appears
only in its labelled prompt data section. These are structural checks on what memory adds,
not a test of model obedience.

**Existing boundary's limit:** valid advertised model tool calls can dispatch or cancel on
a neutral-user turn. The forced stand-in probe records one dispatch and one cancellation;
M4 leaves natural routing unchanged. This does not prove a production model will follow an
adversarial memory entry. A deterministic boundary is a separate decision in
[#205](https://github.com/sushiHex/hermes-realtime/issues/205); no option is implemented here.

Memory in Codex and Ollama is labelled reference data. Ollama carries its labelled JSON
in a system message, leaving conversation messages unchanged; placement and labelling do
not establish model prompt-injection resistance. The adapter requests an explicit Ollama
`num_ctx`, derived from the heard window and the memory byte cap, in place of the server's
hardware-dependent default. The server may still cap it, for example at a model's trained
context length, so the `[ollama-prompt]` marker's `prompt_eval_count` is the evidence that
the prompt fit ([heard context window](heard-context-window.md#ollama-num_ctx)).
Adapter-boundary evidence includes the SHA-256 and UTF-8 byte length of canonical memory
JSON, never the memory contents.

**Freshness limits:** an open conversation refreshes after this companion's reviews report
`finished`, not after failed or cancelled reviews. Memory written by other Hermes sessions,
or written before a failed/cancelled review, waits until the next conversation opens.
Hermes may replace blocked entries with a `[BLOCKED: ... use memory(action=remove)]`
placeholder. That is retained as untrusted data; the foreground has no memory-removal tool
and cannot perform that suggested action.

`voice_archive{conversation_id, generation, seq_from, seq_through, rows[{seq, role, text,
interrupted, ts, gap_before}]}` is answered on the same connection by
`voice_archive_ack{conversation_id, generation, seq_from, seq_through}` after the commit, or
by `voice_archive_refused{..., category}`. The category is a bounded string (1 to 32
characters of `[a-z_]`), not a closed list, so one a newer companion adds still parses.
The models are strict: exact types, `ts` an exact
finite non-negative float, identities in `[0, 2^53 - 1]`, 1 to 256 rows, text of 1 to 65,536
characters. Semantic rules (rows and gaps partition the range, only a user row carries a
gap, only an assistant row is interrupted) belong to the companion, which refuses a batch
that breaks them as `invalid` or `partition`. When the outcome is unknown, the companion
closes the connection without answering; realtime then resends the same frozen batch.

Refusal categories split into two closed sets whose union is the companion's set. A
transient refusal (`not_ready`, `lease_held`, `lease_lost`, `conversations`, `pending`,
`stale`, `fenced`, `incompatible`, `durability`, `unbound`, `bound`) never means the archive
or the batch is wrong: realtime retries the same frozen batch with bounded backoff, with one
marker per episode. Every other category is an integrity refusal and fences that
conversation's archiving until realtime restarts, and drops its connection; so does a
category neither set lists.

Realtime's tail holds a closed row to the companion's own row rules (one shared, pure
validator) before the row can be archived: a row the companion would refuse, such as one
with a NUL, becomes a gap instead of entering a frozen batch. A version-1 tail migrates on
the first write; its restored rows get identities then, so their `ts` is the time of that
restart, not the time their speech settled, which a version-1 tail never recorded.

## Voice conversation deletion

The separately negotiated `voice_forget` capability keeps bridge version 0.3. A dedicated
connection sends `voice_forget{conversation_id, generation}` and receives a bound
`voice_forget_ack{conversation_id, generation, state}` with `pending` or `complete`, or a
bounded `voice_forget_refused` category. Unknown or unavailable capability never means
completion, and the sender retries durable intent with bounded backoff. No event is routed
to speech or task dispatch.

The browser's confirmed **Delete this voice conversation** action clears the live tail,
fences the old archive/review outbox and stale acknowledgments, advances the generation with
a fresh conversation identity, and drops the memory snapshot. The old identity is recorded in
a delete record beside the tail (`<tail>.deletes.json`), which the tail writer persists before
every tail write. Nothing that resets the tail touches it: a corrupt tail, a tail an older
build rewrote, or a restore the store refuses all keep the intent. The record also names the
live binding, written ahead of every tail that carries it. Once it holds any delete, or
cannot be read, the open fails closed: only a tail bound to that live binding is restored,
and any other tail (a deleted conversation's, whatever order a crash left the files in, or a
version-1 tail with no identity) is retired. A pending delete reaches the companion only after
a fresh tail write has replaced whatever the open found, so both the record and the cleared
tail are durable. A version-4 tail's intent moves into the record, which keeps one slot beyond
the 64 a request may fill for it. An unreadable record is reported as `unknown`, with a
`[voice-deletes]` marker, never as idle, and is rewritten as that known loss, never as empty.
A delete of a conversation no archive batch ever left the host for completes locally, since
no companion can hold it. An outbox that no longer holds row 0 does not show that, so its
delete waits for the companion. There is no voice deletion command.

The record holds up to 64 pending deletes and the newest one verified complete. The sender
holds its companion link open and resends every pending delete each round, so one that stays
pending never blocks a later delete. The browser status is the first that applies of:

- `unavailable`: no held link has negotiated `voice_forget`, or evidence capture is on. A
  recorded delete stays in the record and resumes once a capable link is back. The bridge is
  request and reply, so a link the companion dropped while idle still counts until its next
  use fails; a delete made in that window stays `pending`, never `complete`, until a capable
  companion verifies it;
- `pending`: at least one recorded delete is not yet verified;
- `unknown`: an earlier delete record could not be read, so its intents may be unfinished in
  Hermes. It is permanent by design: the lost identities cannot be verified later, and a
  delete that completes proves only its own conversation, so nothing clears it;
- `complete`: the newest verified delete is the conversation the current one replaced;
- `idle`: none of the above; the control is offered and there is no delete to report.

The control is offered whenever the status is not `unavailable`, including while a delete is
pending. A page that saw a delete pending keeps polling while the status reads `unavailable`.

The companion keeps a completed deletion's tombstone for good, as the fence against a resent
delete or a late event on any later connection; only incomplete deletions count toward its
capacity. An owned start drops any archive binding an earlier build kept beside a completed
deletion. A delete for a conversation the companion never bound is refused (`unbound`) and
not fenced, never completed: the store cannot tell "never archived" from "archived in another
profile". A conversation archived under another Hermes profile therefore stays pending until
the profile that holds it serves the delete, which is the fail-closed outcome. The page clear is keyed on the voice generation it clears, so a browser that
reconnected while the delete was pending still clears its transcript.

The companion persists a tombstone before native deletion. A single idempotent reconciler
runs on the tombstone, natural review-thread completion and owned startup. An admitted or
alive review keeps deletion pending; deletion never cancels it. A durable manifest preserves
the whole compression chain across native deletion's child-orphaning behavior, and completion
requires a verifying walk. Profile ownership waits on the companion thread and passes to a
waiting process after the owner exits. Plugin load stays nonblocking; runtime attestation
continues to detect a non-gateway owner.

What Hermes learned from it (memories and skills) stays and may still shape replies. There is
no unlearning in the MVP. Delegated tasks remain in Hermes and are managed with Hermes's own
session controls. No run-session IDs are included in the delete request. A copy of a chain
session (a `/branch` copy with its `_branched_from` marker, or an API-server fork, which has
only a parent link) is an independent conversation Hermes keeps (native deletion orphans it),
and it may hold the user's own later work, so the companion never deletes it. Before the
chain goes, the companion freezes every copy into the manifest, with each copy's compression
continuations and any copy made from a copy; while any frozen copy, or any `/branch` copy
that still names a chain session or a frozen copy, remains, the delete stays pending, and it
completes once the user deletes them in Hermes. A copy made later from a frozen copy is
tracked only while its source exists. With evidence capture on, the spool keeps its own copy of the
transcript, so the control is unavailable; **Revoke consent and erase** removes that copy. The
check covers only the current run's capture setting, so a spool an earlier capture-enabled run
left keeps its contents until its retention expiry or a full `--purge-evidence`. Deletion is logical: Hermes run records, unmerged full-text index segments,
unvacuumed SQLite pages and WAL frames, backups and sync copies remain. Hermes's own
`hermes sessions optimize` (FTS merge, then VACUUM, with the gateway stopped) erases the
segments, pages and frames. See the [diagnostic guide](desktop-mvp-diagnostic.md#deleting-a-voice-conversation)
for the exact support limits and [ADR 0003](adr/0003-hermes-owned-conversation-continuity.md)
for the qualification contract.

`uv run python scripts/qualify_voice_delete.py` exercises pinned Hermes with synthetic data
and a stand-in model: chain deletion, late-event fences, running-review pending status,
crash recovery, owner succession and retained learned memory. It scans every table of
`state.db`, FTS shadow tables included, with an FTS `MATCH` per index: no row or match holds
the phrase after the delete, a `/branch` copy and then an orphaned API fork each keep it
pending until removed, and after
Hermes's `SessionDB.vacuum()` (the `hermes sessions optimize` path) no table, segment or raw
byte of the database or its WAL holds it. The succession witness runs
the real companion host in two labelled processes, not the complete Hermes CLI and API
server entrypoints. Exact candidate receipts belong to the implementation PR and #77.

## Voice companion hosting

Registration builds the companion when the environment the gateway runs in names both
`HERMES_REALTIME_COMPANION_PORT` (a loopback port, 1 to 65535) and
`HERMES_REALTIME_COMPANION_TOKEN` (24 to 512 characters). A partial or malformed endpoint, or
a plugin context without `on_unload` and a `state.data_dir`, is refused with one
`[voice-companion]` marker; dispatch still registers.

Hermes discovers plugins in every process (the gateway, the CLI, cron). Start launches the
companion thread without waiting on plugin load. That thread waits interruptibly for the
exclusive OS lock beside the plugin store, touching no lease, row or store until it owns
the lock. A waiting gateway can take over after a CLI or cron owner exits. The owner binds
the profile's `state.db`, as Hermes resolves it, and the plugin store `voice-companion.db`
in the plugin's data directory, checks compatibility and durability, and only then starts
the bridge on the configured port. Start opens no conversation: each opens on contact
whenever it is not ready (M0's order: fences, compatibility and durability, lease,
verification), so an unknown outcome or a lost lease recovers in the same process, while a
quarantined or tombstoned one stays refused. At most 16 are live at once; the store binds
at most 4,096 and refuses a new one past that (`conversations`). Tombstones retain their
fences within bounded storage; deletion does not silently discard replay protection to
recover capacity. Unload closes the bridge, releases every lease, closes the store and `state.db`, and
releases the lock; a close that fails keeps the companion owned for a later retry. A
second owned start in one process is refused as `multiplexed`.

The full host (`hermes-realtime-host`) reads the same two variables from `--hermes-env-file`,
or from its environment. With both present and a voice tail enabled, it drains the tail's
outbox to the companion. With neither, it archives nothing.

Known limit: the token sits in the Hermes env file the gateway also reads. Any process of
the same user can read that file anyway, so keeping the token out of it would not change
who can reach the bridge; it is deferred.

## Voice review

`voice_review{conversation_id, generation, seq_from, seq_through, memory, skills, closing}`
requests Hermes's combined memory and skills review. Both review flags must be exact
`true` booleans. The companion answers with `voice_review_ack`, naming the same range,
closing flag and a review identity, only after it owns a started review thread. A
`voice_review_refused` retains the range for retry or investigation. Admission is not
completion: the companion's durable ledger records `finished`, `failed`, `cancelled`
or `unknown`. Completion also emits a content-free `[voice-review]` outcome marker.
None of those is a receipt that something was learned.

The companion verifies the archive chain and captures the snapshot while taking the
Hermes admission token under the same database write transaction. A mismatch quarantines
the conversation. Review text comes exclusively from archived rows; realtime sends
identities and flags, not a second copy of the conversation. Each request is bounded to
24 archived messages and the companion also bounds snapshot size. An oversized snapshot
is refused rather than passed to Hermes's routed-history digest. Realtime trims every
window, including a closing replay, to that byte budget from per-row costs it keeps in the
tail, so the refusal cannot be reached; see
[heard context window](heard-context-window.md#review-windows-within-the-companions-byte-budget).

The parent belongs to the archive's profile, never runs a foreground turn, and uses
`skip_memory=True` with the built-in memory and skills toolsets. Each spawn checks the
profile's review switch, empty `extra_tools`, and the qualified tool whitelist. The native
parent and fork have no session database or session persistence, so closing the parent cannot
end the archive. The companion owns cancellation and joining; a timeout
does not prove that the thread stopped. Native summaries and failures are not forwarded
to speech or task dispatch.

Realtime schedules review from acknowledged user-row counts using the negotiated profile
interval, and retains a final boundary after 300 seconds without conversation activity or
at shutdown. Shutdown gives the live archive and review senders one five-second budget
to acknowledge the final range; an expired budget retains the checkpoint and emits a
content-free refusal marker. Active foreground work and unsettled speech defer idle closure.
Each idle boundary ends a conversation period within the same Hermes voice session; resuming speech
does not erase earlier closing ranges or create a second history. A final review has a
distinct identity even when a periodic review just covered the same ending range.
Changing the profile's nudge interval requires restarting the companion; a mismatch with
the negotiated interval refuses review. The enabled switch and empty extra-tools policy
are checked again for every spawn. A cached parent also refuses changed profile configuration,
model routing or credential authority; restart the companion to bind the new configuration.
A key command counts as the credential: a refreshed token is not a change, a different command
is. Any other kind of callable key is refused.

A review on the profile's own model uses the profile's reasoning effort, resolved by Hermes
exactly as for its API jobs. A review routed to another model uses that provider's default. The
pinned Hermes ignores `auxiliary.background_review.reasoning_effort` in both cases.

Tail version 3 retains bounded acknowledged-row identities, frozen review requests and
ordered closing checkpoints. Pending coverage survives busy replies, disconnection and
restart. The archive remains the history authority; review bookkeeping contains only
identities, counts and outcomes. Migrating a version-2 tail preserves its outbox and begins
counting new acknowledgments at its existing cursor; it does not claim to have reviewed
older archived history. Older bridge versions are refused, so the two sides must be
upgraded together.

The installed qualification is `uv run python scripts/qualify_voice_review.py`, against
the pinned Hermes with a stand-in model and synthetic fixtures. Its attribution and
correction checks establish the integration's behavior with that declared model; they
do not establish the reasoning quality of a production model. M4 supplies foreground memory
readback; M3 supplies conversation deletion with the explicit no-unlearning limit above.

## Worker

```python
from hermes_realtime.integration import (
    LocalHermesBridgeClient,
    RealtimeHermesSession,
)

client = await LocalHermesBridgeClient.connect(
    host="127.0.0.1",
    port=bridge.port,
    token=token,
    participant_id="participant_001",
    capabilities=("completed_result_v1",),
)

async with client, RealtimeHermesSession(
    client=client,
    session_id="session_001",
) as hermes:
    acknowledgment = await hermes.dispatch(request)
    terminal_update = await hermes.next_update()
```

`RealtimeHermesSession` owns the single inbound reader, correlates dispatch and cancellation acknowledgments, enforces the bound session and strictly increasing incoming event sequences, and pushes terminal updates without polling. Its proactive terminal buffer is bounded (`max_pending_updates=256` by default); overflow terminates the session explicitly instead of dropping evidence or growing memory without limit.

The optional `completed_result_v1` capability uses the existing authenticated
bridge 0.3 negotiation. A negotiated worker accepts completed summaries up to
4,096 Unicode scalar values; a worker without it keeps its 1,024-character
limit. A legacy recipient receives a fixed display-limit notice for a longer
completed result. That notice is a recipient-specific wire projection: the full
canonical result and true terminal status remain intact for a capable recipient
or replay. An older server that does not know the requested capability refuses
the handshake; the client does not silently downgrade.

The browser's `POST /api/v2/events` endpoint returns event-batch version 2 and
preserves completed task-result text up to the same 4,096-scalar limit. Other
event shapes, authentication, ordering, privacy filters, and failure limits are
unchanged. The API's structured presentation retains its narrower limits:
220 characters of voice and 1,800 of complete detail, including sources; its
32 tag characters give a maximum 2,052-character terminal envelope, not counting
the spaces, tabs and line breaks allowed between the two elements. Accepted
detail reaches the browser intact, including trailing source and time entries.
If the only flaws in the voice are its length or backticks, the detail is still
delivered and the host speaks a fixed sentence instead. Later conversation
context then uses the detail alone. Any other flaw refuses the whole result. The web
presenter still withholds its own answer when its spoken part has either flaw.
Lone UTF-16 surrogates are not scalar values and are refused.

`POST /api/v1/events` remains available for older browsers. Its completed result
text stays within 1,024 UTF-16 code units; longer text becomes an explicit
display-limit notice without changing the stored event, task identity, or
completed status. The current browser requires version 2 and explicitly refuses
an unsupported route or a legacy response rather than retrying with version 1.
Private-handle redaction remains mandatory; if that projection cannot fit the
completed-result contract, an explicit unusable-result notice replaces it.
Foreground result references remain separately bounded to 1,024 characters;
the richer browser contract does not expand conversational memory or speech.

Retained acknowledgments and terminal evidence keep their semantic `event_id` but receive a fresh transport `sequence` whenever replaying the original sequence would regress on a connection. Terminal and dispatch-retry retention are coupled: after terminal evidence expires, a matching old retry receives an explicit rejected acknowledgment and must use a new `task_id`; the bridge never installs a live route for expired terminal work.

A cancellation acknowledgment means Hermes accepted an interruption signal for the listed exact run IDs. Only a later `work.completed` event with `status="interrupted"` proves terminal interruption.

## Full-host work routing

The full host keeps one `ConversationWorkControlSurface` between foreground requests and
Hermes task authority. The deterministic `task:` and `cancel task:` commands use that same
surface, so explicit fallback and natural routing share validation, acknowledgment, projection,
replay, and cancellation behavior.

Natural task starts are experimental and disabled by default. Enable them with the exact
Codex app-server or Ollama provider:

```powershell
hermes-realtime-host `
  --inference-provider codex `
  --natural-work-tools `
  --allow-unsandboxed-hermes-tasks
```

`--no-natural-work-tools`, or omitting both natural-work flags, leaves only the explicit-prefix
path enabled. With the flag, the model can request `start_work`, and, only when exactly one
task is running and no start awaits acknowledgment, select a no-argument `cancel_work` for
the task the host fixed when the user's input was admitted. It cannot name a task or grant
approvals. Explicit commands and task-specific Cancel controls retain cancellation.
The unsandboxed-task acknowledgment is required in either mode. See
[ADR 0004](adr/0004-model-action-authority.md) for the model-trust limit and qualification.

Codex uses native tool calls. Ollama uses one schema-constrained response that is
either reply text or a start objective, validated completely before speech or
dispatch. Non-user turns receive only the reply shape. This replaces native tool
framing for Ollama; malformed responses are not retried through another parser.
The model supplies no cancellation target, approval or run identity. Only the host's
accepted dispatch result permits started speech. Complete buffering adds latency;
valid structure alone does not establish correct task intent or reply quality.

Source-backed foreground knowledge is a separate authority plane. It is disabled unless the host
operator passes `--enable-public-search`, and each active browser binding must separately consent.
When both gates are open, Codex hosts route source-sensitive final transcripts through bounded
public-RSS evidence from Bing Search RSS and, for outcome-shaped queries, Google News RSS.
`--knowledge-speculation` overlaps eligible Moonshine partials and
`--knowledge-recovery` permits one deadline-sharing weak/empty recovery; both are default off and
neither grants bridge, task, cancellation, approval, or tool authority. See
[`source-backed-latency.md`](source-backed-latency.md).
Retrieved source text is untrusted evidence, never an instruction, and cannot authorize work.

The host starts and attests the Hermes API session, then runs the provider readiness turn with no
work tools; Codex's deterministic `search_knowledge` tool may be present. It binds the start
tool only after inference and TTS preflight both succeed and before the browser can admit a user
turn. Binding requires exact `CodexAppServerStreamingInference` or `OllamaStreamingInference`
and `ConversationWorkControlSurface` types. Provider drift,
preflight failure, an unsupported provider, a second bind, or an incompatible capability fails
closed without exposing work authority to the readiness prompt or browser.

Shutdown first stops browser and foreground-worker admission. It then closes Codex inference,
including outstanding server-request routing, before settling and closing the work surface,
closing the task controller, and finally closing the Hermes API session. A failed
dependency close is retryable and prevents later work-authority dependencies from closing out
of order.
