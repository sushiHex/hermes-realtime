# Native web evidence

The optional `hermes.web-evidence/v1` contract presents web-only background results
from bounded, same-run passages. It reuses the selected lookup route's package and
tool-free formatter. It does not enable the selected lookup policy, replace native
tools, change approval policy, or add a dispatcher.

Enable it explicitly in the `hermes-realtime` plugin's settings with
`web_evidence: true` and a `presentation` mapping containing `provider`, `base_url`,
`model`, `api_key_env`, and optionally `api_mode`. The formatter must match the
actual native model route. Credentials remain in the native environment; they do
not cross the completion handoff. Omitting `web_evidence` leaves it disabled.

The host independently opts in with `HermesApiConfig.web_evidence_contract`, or
the launcher's `hermes_web_evidence_contract`, set to `hermes.web-evidence/v1`.
The maintained native preview derives that host choice from the explicit staged
plugin setting. This contract and `lookup_policy` cannot both be selected.

## Handoff

1. Authenticated `GET /hermes-realtime/v1/web-evidence/ready` returns exactly
   `ready`, `contract`, and a process-generation identifier.
2. Before dispatch, the host durably records the contract and generation. It
   sends `X-Web-Evidence-Contract` and `X-Web-Evidence-Generation` on the existing
   native `POST /v1/runs`. The acknowledgment must bind those values and the exact
   accepted run through `X-Web-Evidence-Run`. An idempotent resend retains the
   recorded generation; it cannot silently adopt a replacement producer.
3. The plugin binds the admitted run to Hermes's exact native task. Worker hooks
   use Hermes's run-scoped approval key, not a reusable conversation/session ID
   or an HTTP context variable. Hermes retains execution authority.
4. Authenticated terminal `GET /v1/runs/{run_id}` carries one bounded
   `X-Web-Evidence-Attestation`. The host validates its exact contract, generation,
   run and SHA-256 of the raw published output before projecting voice/detail.
   It uses the existing Runs event consumer; there is no second SSE subscription.

Attestation version 2 has exactly these fields: `version`, `contract`,
`generation`, `run_id`, `disposition`, `reason`, `output_sha256`, `input_sha256`,
`input_bytes`, `catalog_sha256`, `catalog_count`, `passage_count`,
`truncated_count`, and `missing_count`. It contains no source text or URLs.
Version 1 (no `reason`) is no longer accepted.

| Disposition | `reason` | Meaning |
| --- | --- | --- |
| `presented` | `null` | The bounded passage-backed formatter produced the published output. |
| `no_web` | `null` | No web tool ran, which includes a project job whose web call was refused before it ran; ordinary native output is preserved. |
| `mixed_ungrounded` | `null` | Web and other effect tools were used, or a web job's project call was refused; ordinary output is preserved without a grounding claim. |
| `ungrounded` | `unobserved` | No middleware call observed the final answer of a no-web or mixed run; ordinary output is preserved without a grounding claim. |
| `refused` | one refusal reason | Evidence capture or presentation could not establish this contract; the host withholds the result. |

Hermes can take a short reply for an unfinished one and ask the model again in the same turn.
A `no_web` or `mixed_ungrounded` decision is then withdrawn: the turn's next complete reply
decides again and supplies the attested hash. If the run has used only the web by then, that
reply goes to the presenter. Only another model request of the same Hermes turn withdraws a
decision, and only before the terminal status read. A tool call, or another turn under the same
run, does not. A web-only reply has to be passed on before the presenter replaces it, so the
observer asks Hermes's own check (`trailing_continue_intent`, with `agent.stall_guards` on). If
Hermes will go on, the reply is passed on undecided, at most twice in a run (withdrawn decisions
count too) and only within the presenter's 120 seconds from admission. If Hermes stops there after
all, the run is `refused` with reason `unobserved`. An empty or cut-off next reply is refused as
`final_response`. If the check or its setting cannot be read, the reply goes to the presenter.

Completed Codex replies containing only validated commentary or reasoning, and text Hermes
recognizes as a leaked Codex tool call, are passed through for native continuation. A chat
reply containing only a thinking block is also passed through. These cases use
Hermes's own retry budgets. The web-only deadline still applies. The observer ties the
incomplete reply to the native turn that received it and waits for that turn's final answer.
A tool call from that turn clears the pending reply. A different turn cannot replace a
pending reply or a decision bound to a turn through model middleware. After the observer
retires the row, independent requests proceed without access to that record.
If Hermes ends the run with a reply still pending, the host withholds its terminal text as `final_response`,
including the error Hermes returns when Codex exhausts its retries and any summary Hermes
produces outside middleware while that reply is pending. Ambiguous Codex phases and empty
chat replies are refused. The Ollama/GLM stop heuristic is outside this continuation check.

For `no_web` and `mixed_ungrounded` the hash covers the reply as Hermes publishes it: without
think and tool tags and the whitespace around the text. The observer uses Hermes's own function
for that. If it cannot be read, the hash covers the reply as the model wrote it.

`ungrounded` is decided at the terminal status read. Hermes's turn-budget summary
(`handle_max_iterations`) makes its final model call outside LLM middleware, so the
observer never sees that answer; any other unobserved call path lands here too. The
unobserved final gets the disposition an observed final would have had without
presentation: a no-web or mixed run is delivered `ungrounded`, and a web-only run is
`refused` with reason `unobserved`, because web-only output reaches the user only
through the passage-backed presenter. The observer binds the decision to the
SHA-256 of the exact completed output it reads from the status body. Any row retired
before that read while not yet bound to an output, undecided or refused, is kept
source-free until it, so a refusal still reports its reason. Nothing previously refused
is ever delivered this way. With no incomplete reply pending, a final that Hermes builds
outside middleware in a no-web run (for example an error text) is delivered `ungrounded`
and relies on the host's ordinary result-envelope checks.

Refusal reasons form a closed set: `binding` (task, run or presentation ownership
mismatch), `capture` (a web result could not be read), `closed` (stopped, cancelled
or unloaded), `deadline`, `final_response` (the observed final answer was not a
complete stop), `input_bound`, `insufficient` (no usable passage, or no displayable
source), `internal`, `presentation_failed`, `route` (formatter route does not match the
native route), `source_changed`, `too_long` (the formatter's answer was cut: the lead or
the source list reached its schema bound, the support did and nothing complete in it
fits, the formatter reported a length or `max_output_tokens` stop,
or its stream passed the text bound), and `unobserved` (a web-only run's final answer
was never observed, or a completed status had no bindable output). The
first reason of a refusal is the one reported. The plugin's content-free
`[web-evidence]` line carries the same `category` and `reason`, plus where and why it
refused: `phase` (the observer hook or final-response step), `cause` (the fixed
category literal when declared, `undeclared` for any other literal, `none` for a
non-`ValueError`), `error_class` (from a fixed allowlist, else `other`), the
presenter's `stage`, `selected_source_count` and `rendered_detail_length` when
reached. `tests/test_web_evidence_cause_ratchet.py` requires every literal category
raised on the refusal path to be declared; the host's
`[hermes-web-evidence]` line carries `reason` too, or `attestation` when the
attestation is missing or unbound. The host speaks and shows a fixed notice per
reason, and says "Please try again" only for `deadline`, `presentation_failed`
and `source_changed`; `too_long` asks for a shorter answer instead. A host older than
its plugin does not know `too_long`, reads the attestation as unbound and shows the
unverified notice: that skew fails closed and is not otherwise handled.

With a [project copy](native-work-preview.md#reading-one-project) configured, this plugin also
decides, before each web or project call, which of the two the run may use. A call that comes
after its run was closed is refused and the run is attested `refused`, but that refusal prints
no `[web-evidence]` line with phase `tool-binding`. Every call refused this way leaves one
`[hermes-tool-guard]` line instead, with only its `kind`: `web_after_project`,
`project_after_web`, or `untied` for a call that could not be tied to one running job.

Tool discovery metadata does not make a run mixed. Attempted, failed or malformed
web retrieval cannot be classified as `no_web`, except a web call that was refused before it
ran because its job had started with project files. Missing, evicted, malformed,
duplicated or mismatched metadata is unavailable; it never permits a raw-draft
fallback. Non-presented dispositions have no input/catalog hashes and zero
evidence counts. Run records write version 3 when this selection is pending;
versions 1 and 2 remain readable. Restart settlement still stops admitted runs
rather than publishing historical results.

## Bounds and limits

The immutable formatter input includes the objective, the per-request `limits`, the
displayable catalog, retained passage prefixes, and missing/truncation indicators. A
source is displayable only when its URL passes the host's own detail-text predicate
(`displayable_detail_text`, which the completed-result validator also applies), is one
footer line (no whitespace and no Unicode line break, which the detail check alone
would admit), and its footer alone fits the 600-character footer budget. Other sources and their passages
are left out of the input, the render and every attested count and hash; the full
captured catalog still decides `source_changed`. No displayable source refuses as
`insufficient`. Native draft prose is omitted
from synthesis; its hash remains local diagnostic metadata. Its
complete UTF-8 representation is at most 16 KiB. Presentation runs inside the
native task's lifetime, with a plugin-owned 120-second allowance measured from
admission. That allowance does not shorten ordinary or mixed native work.
Cancellation/unload closes owned formatter work and prevents late publication.

The formatter makes one model call. If the service answers it with a rate limit (HTTP 429,
the SDK's `RateLimitError`), it makes exactly one more inside the same allowance. No other
failure gets a second call: not another status, a dropped connection, or a stream that fails
after it was answered. The wait before the second call is the longest one the service names,
in a `Retry-After` header (seconds or a date) or in the `resets_at` time that a used-up Codex
quota carries in its error body. If it names none, or one that is not ahead, the wait is two
seconds. A wait that does not fit in what is left of the allowance is refused at once, so a
quota that starts again in some hours costs no time. Stop, cancellation and unload end the
wait as they end a call. The second attempt reads the credential again, and the local
diagnostic evidence then describes that attempt alone, with `attempts` set to 2. Refusals keep
their reason. The `[web-evidence]` line names `presentation-retry` as the `phase` when the
second attempt is what failed; a delivered answer still prints no line.

The formatter returns one `answer` object with required `lead` and `support`
strings, plus `source_ids`. The lead is a standalone gist of at most 220 characters,
used verbatim as canonical speech text. Display composes that same lead and any
nonempty support into one narrative, followed by the validated sources footer.
The combined display still fits the existing 1800-character detail bound, by
construction: `limits.sources` is the largest count whose worst-case footer (the
longest URLs) fits 600 characters, and `limits.support` is the rest of the bound after
the 220-character lead and its separator. Each schema bound is one past its accepted
bound (lead 221, support `limits.support + 1`, `source_ids` `limits.sources + 1`, with
an `enum` of the shown IDs), because the formatter backend cuts a field at its bound
rather than overflow it. A lead or source list past its accepted bound, a lone surrogate,
a chat `finish_reason` of `length`, or a Codex `incomplete` stop for `max_output_tokens` is
therefore a cut, refused as `too_long` before any other content or source check. Bounds
count code points, as Python `len` does.

If only the support is past its bound, the answer is shown with a shorter support. The
rules for tags, Unicode, sources and links read the complete support first and refuse as
usual. Then the support is cut after its last complete sentence or line that fits, and the
app adds a fixed sentence: "The rest of this answer did not fit here." If sources are
listed, it also says "The sources below are those of the full answer." The room for these
words is taken off the support limit before the cut. A line is complete if a line break
ends it. The end of the text never counts as complete, because the backend may have cut it
there. An end that is in doubt, such as the full stop after a list number or a common
abbreviation, is passed over. If nothing complete fits, the answer is refused as
`too_long`. The lead and the sources do not change, so nothing about the cut is spoken. The
fixed sentence says that something is missing, not what: the part left out can hold a
qualification, or the finding a listed source belongs to.

The instructions are one fixed text followed by this request's numeric budgets (lead,
support and source count), rendered by `presentation_instructions` from the same
validated top-level `limits` object that sets the schema bounds, so instructions, schema
and input always agree; evidence and objective text cannot change a stated budget. The
schema is likewise a per-request copy. The Codex route attests the exact rendered
instructions; chat records their hash. Support is written concisely in priority order:
requested findings first, then material qualifications and uncertainty, then requested
dates, context and attribution. When the requested findings cannot all fit, the presenter
gives a bounded summary and states its scope (for example, the main points) rather than claiming
completeness or weakening uncertainty. Support can be empty when the lead fully
answers the request, including honest uncertainty. Overlong leads are refused, never truncated or independently summarized.
Normal speech normalization still applies after this projection. An empty source
list is permitted for uncertainty and produces no sources footer. Shared wording
and a required support slot do not prove agreement or factual completeness.

The observer bounds active rows, retained source bytes, source membership and
observations before presenting. Exceeding an observation bound refuses
presentation; it does not deny or retry a native tool effect. Settled source text
is discarded. A `no_web` or `mixed_ungrounded` decision can still be withdrawn, so its
text is kept until the run is retired. Terminal metadata is bounded and may become
unavailable on eviction.

These checks establish provenance, bounds, cancellation and output binding.
They do **not** prove factual entailment, date selection, latestness or completeness.
The captured passage is the native tool handler's result before any later result
transformation, not a claim about every byte subsequently shown to the model.
Semantic quality remains tracked in [#386](https://github.com/sushiHex/hermes-realtime/issues/386).
