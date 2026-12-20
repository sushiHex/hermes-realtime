# Deterministic equivalence

[Project hub](../README.md#documentation) · [Qualification status](implementation-status.md#qualification-producer-status)

The source-only `deterministic_equivalence` producer compares conversation behavior
across capture states using the archived candidate's real host, HTTP ingress,
LiveKit transport, evidence controller, and SQLite writer. It uses the existing
[qualification composition](../tests/support/qualification.py) and
[full-host driver](../tests/integration/test_qualification_full_host_ingress.py).
Deterministic inference, speech generation, transcription, and synthetic PCM are
controlled inputs. Production lifecycle and evidence owners remain authoritative.

## Comparison boundary

The fixed sequence covers disabled capture, available-but-unconsented capture,
consented capture, a blocked writer, a writer completion fault, active-response
shutdown in the three capture states, and a deliberately changed typed input.

The validator compares ordered commitments to the adapter's committed context,
generated text, and transport-confirmed text. It also checks real terminal
settlement, cancellation, foreground cleanup, ordered close observations, and host
return. The writer-fault arm must preserve the conversation facts and retain its
failed host return. An unchanged committed context in the changed-input control
fails validation. Missing, duplicate, incomplete, or unexpected observations fail.

Raw comparison records stay in the child process. Capture arms exercise a real
temporary SQLite store, removed with the owned workspace after process cleanup.
A fresh in-memory HMAC key binds each
content observation to its kind; only commitments and closed lifecycle facts cross
the inherited pipe. The key is discarded with the child. Commitments support
comparison within one invocation and cannot be compared across invocations.
No transcripts, PCM, credentials, or exception text enter the summary.

## Candidate and process ownership

The existing archive oracle verifies the clean commit, tree, and repeated archive
bytes. The runner executes a fresh materialization outside the repository, verifies
its files before and after execution, and checks that source imports resolve inside
that materialization. The executing runner must match the archived runner blobs.

A suspended root enters a Windows Job before it resumes. The owner retains process
handles, creation identities, image hashes, and ancestry. Python, LiveKit, and
Windows console helpers have explicit roles; an unexpected descendant fails.
Every checkpoint rechecks Job membership and the signaling listener's ownership.
Signaling binds loopback; media uses the existing SDK's network selection. This
scenario makes no general RTC network-isolation claim.

The parent drains bounded canonical frames while the child runs. A single scenario
deadline bounds collection. Success requires the expected final frame, successful
child exit, retained-handle waits, zero active Job members, closed handles, and
removal of the owned temporary tree. Cleanup may retry after failure, but a cleanup
retry cannot turn a failed invocation into an accepted result.

## Worker exit observations

[Issue #24](https://github.com/sushiHex/hermes-realtime/issues/24) records an
abnormal worker exit after the complete scenario exchange. The parent now prints
one content-free `[archived-worker]` diagnostic after execution and its owned Job
finalization attempt, including on failure. It records the version, fixed scenario
name, whether the full exchange was accepted, the exit code observed before Job
cleanup (or null if unavailable), and fixed child milestones.

A separate inherited pipe carries at most eight bytes: `done_acknowledged`,
`server_stop_entered`, `server_stop_returned`, `protocol_closed`,
`atexit_entered`, `livekit_dispose_entered`, `livekit_dispose_returned`, and
`atexit_callbacks_returned`. The parent samples available bytes without an EOF wait, extra
reader thread, or additional timeout. Unknown, duplicate, or reordered bytes
produce null; an empty list means no milestone was observed. No provider output,
paths, credentials, traces, or exception text enter this diagnostic.

The `atexit_entered` callback is registered after scenario imports and runs before their
previously registered exit callbacks. Reaching it does not prove that library
callbacks or interpreter finalization completed. The `atexit_callbacks_returned`
callback is registered before any scenario runs, so it runs after every exit
callback registered later, including the LiveKit FFI dispose callback registered
when its client initializes. The qualification worker brackets the already-initialized
LiveKit singleton's existing `_dispose` method after the scenario. The SDK's exit
callback still invokes the original method in its original registration order.
Only its first invocation on that exact client emits the two dispose milestones;
reentrant calls and other instances pass through. Diagnostic write failures cannot
replace its arguments, return, or exception. The observer does not import or
initialize the SDK, reset its disposed flag, or invoke disposal early.

An entry without a return narrows the unobserved interval to that method invocation;
a return without the final sentinel places it later. Missing milestones remain unknown,
including when the SDK was unused or could not be observed. These boundaries do not
identify a failing native library or exclude a concurrent native thread fault, and
none proves interpreter finalization completed.
Normal worker exit, complete observations, and owned cleanup remain independent
requirements for a successful qualification receipt. Diagnostics cannot supply
missing acceptance evidence or convert an abnormal exit into success.

The LiveKit stop wait retains its existing five-second authority. Both protocol
pipe endpoints close even if server termination or its wait fails. A diagnostic
reader disappearing cannot suppress that cleanup.

## Running the producer

On Windows, install the locked development environment with `uv sync --frozen --dev`.
Supply a trusted LiveKit executable and its independently verified SHA-256:

```powershell
uv run --frozen --group dev python -m scripts.qualify_deterministic_equivalence `
  --candidate . --baseline origin/main `
  --livekit-executable $livekitExecutable --livekit-sha256 $livekitSha256
```

The command requires a clean committed candidate and nonoptimized 64-bit Python.
It prints one content-free summary only after independent acceptance. The summary
binds the source commit, tree, archive digest, observation digest, and counts.
It is a single-scenario summary, not `qualification-report-v1`.

## Evidence limits

This source-only scenario does not establish installed-wheel provenance, native
speech-provider quality, physical microphone input, audible playback, browser
readiness, or complete Slice 0 qualification. The other governed producers and
their human observations remain separate requirements. The supplied Python
environment is a development dependency environment; this result does not attest
the complete DLL or provider-artifact closure of a release installation.

Python-private capabilities prevent ordinary callers from promoting supplied
records or flags into a producer receipt. They do not protect against a hostile
process with the same operating-system identity and interpreter authority.
