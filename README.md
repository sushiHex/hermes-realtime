# Hermes Realtime

[![Release gates](https://github.com/sushiHex/hermes-realtime/actions/workflows/release-gates.yml/badge.svg)](https://github.com/sushiHex/hermes-realtime/actions/workflows/release-gates.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Talk to [Hermes Agent](https://github.com/NousResearch/hermes-agent) from your browser. Ask it to research a question, keep talking while it works, then ask what it found. You can interrupt the spoken reply without cancelling the task.

**[Choose a launch path](#choose-a-launch-path)** · [Install](#install-from-source) · [Project dashboard](#project-dashboard) · [Documentation](#documentation) · [Contribute](#development)

> [!IMPORTANT]
> Independent alpha software for development and controlled testing. Windows is the primary desktop target. This project is unaffiliated with Nous Research and LiveKit. Review [privacy and security](#privacy-and-security) before connecting a provider.

## Choose a launch path

| Goal | Start here |
| --- | --- |
| Delegate work to Hermes on Windows | [Native work preview](docs/native-work-preview.md). Follow the managed setup for prerequisites, saved state and startup. Wait for the readiness receipt before connecting. |
| Try voice chat without a Hermes server | [Local conversation demo](#local-conversation-profile). Uses Ollama, Faster Whisper and online Edge TTS. No background tasks or approvals. |
| Configure the host yourself | [Full host and LiveKit setup](docs/local-livekit.md). Choose providers, connect an authenticated Hermes API and optionally enable the companion. |
| Test a running preview without a microphone | [Typed and synthetic audio checks](docs/native-typed-journey.md). Verify task behavior before checking pronunciation or room acoustics. |

## What works

- **Talk or type.** Choose a microphone, voice and output style. Adjust speaker volume or mute playback while keeping microphone input active. Model and effort controls depend on provider support.
- **Delegate and follow up.** The host reports a task as started only after Hermes accepts it. Ask about progress or recall a completed result. Available tools and system access depend on your Hermes profile.
- **Stop speech or stop work.** **Stop speaking** interrupts playback. To cancel work, use the task card or ask Hermes. With several jobs running, the host asks you to confirm the named task. Check the card for the outcome because [a spoken cancellation claim can be wrong](https://github.com/sushiHex/hermes-realtime/issues/582).
- **Resume a conversation.** The full host can retain recent turns across restarts. An optional companion archives eligible turns in Hermes and can return a memory snapshot. The conversation-only demo ends with its process.

See [Implementation status](docs/implementation-status.md) for tested behavior and remaining limits, and the [desktop MVP tracker](https://github.com/sushiHex/hermes-realtime/issues/159) for acceptance work.

## Requirements

Use **Python 3.11**, [uv](https://docs.astral.sh/uv/) and a local LiveKit server. Task-capable setups also require an authenticated Hermes Agent API. Follow the selected guide for provider dependencies and the reviewed Hermes source revision.

This repository does not claim compatibility with a publicly released Hermes Agent version. Linux CI covers generic paths and null capture. Linux evidence storage, general iPhone/WebKit support, physical-room acoustics and production hardening remain unqualified.

## Install from source

Clone the repository and run the commands for your chosen path from its root.

```bash
git clone https://github.com/sushiHex/hermes-realtime.git
cd hermes-realtime
uv sync --frozen --group dev
```

### Local conversation profile

Install the [pinned LiveKit server](docs/local-livekit.md#pinned-development-server), [start it on loopback](docs/local-livekit.md#start-the-local-server), and run Ollama with an installed model. Put FFmpeg on `PATH`. Edge TTS needs network access. In a second terminal, replace `your-installed-model` with a name from `ollama list`.

```bash
uv run --frozen --extra local hermes-realtime-local --ollama-model your-installed-model
```

After provider checks, open the one-use URL in a local browser. Grant microphone access or type a message. Press `Ctrl-C` in the launcher terminal to stop. Keep development LiveKit credentials on loopback and the launch URL private.

### Task-capable host

The functional work-dispatch route is the separately launched, authenticated `hermes-realtime-host`. Follow the [managed preview guide](docs/native-work-preview.md) or [manual host guide](docs/local-livekit.md). If your setup needs a wheel, run `uv build --wheel` and install the resulting file into the target Python 3.11 environment with `uv pip install --python <interpreter> <wheel-file>`. Substitute both paths first.

<details>
<summary>Optional Hermes plugin discovery</summary>

Install the wheel in the environment that owns the `hermes` command. Run `hermes plugins enable hermes-realtime --no-allow-tool-override` and `hermes plugins list --enabled`. The reviewed v0.21.0 `plugins doctor` checks directories, so it cannot verify this entry point.

On the locally exercised Hermes v0.20 source surface, enabling the entry point provides discovery and packaging compatibility only; in-process bridge dispatch remains fail-closed. This check does not establish which Hermes revision the preview uses.

</details>

### Automatic background work

Natural work tools are opt-in. The default start policy, `confirm`, asks before each proposal. For standing authorization, set `--natural-work-tools --task-start-policy automatic` or the corresponding `host_options.natural_work_tools` and `host_options.task_start_policy` plan fields.

Full-host execution requires explicit `--allow-unsandboxed-hermes-tasks` authorization (`allow_unsandboxed_tasks` in a managed plan). Hermes command approvals do not sandbox tasks. Automatic start grants neither downstream tool approval nor model authority to cancel. See [action authority](docs/adr/0004-model-action-authority.md).

### Speech selection

| Full-host setting | Default and options |
| --- | --- |
| Recognition | Moonshine Tiny. Use `--moonshine-model-tier medium` for Medium. Small and Faster Whisper are also available. |
| Synthesis | Kokoro on Windows, Edge TTS elsewhere. Portable Kokoro uses CPU. [Managed Windows CUDA](docs/kokoro-mcp.md) requires an explicit worker configuration and [separate dependencies](requirements/README.md). |
| Pronunciation | No overrides by default. Use `--kokoro-pronunciation TERM=SPOKEN` or `speech.pronunciations` in the plan. Displayed text stays unchanged. |

Managed GPU speech has no automatic CPU fallback. Its reservation controls admission and does not cap actual VRAM use.

## Conversation profiles

The full host defaults to `legacy`. Opt into `natural_v1` for longer pauses, microphone-triggered volume reduction and renderer recovery. Microphone activity first lowers playback volume. The server must confirm speech before playback pauses. **Stop speaking** targets the current stream immediately. See [profile limits](docs/local-livekit.md) before enabling this experimental mode.

## Architecture

![LiveKit connects the browser to the voice host. Hermes Agent runs background tasks and returns progress and results.](docs/assets/architecture.svg)

The host handles audio, playback and foreground conversation through an authorized Codex CLI or local Ollama. Hermes Agent owns tools, task sessions and approvals. Playback, foreground replies, named tasks and the session each have independent cancellation controls.

## Privacy and security

Cloud inference receives conversation context even when speech processing runs locally. Hermes tasks and tools may send objectives or retrieved data to external services. Edge TTS sends assistant reply text to Microsoft's speech service, not microphone audio from this project.

Hermes web tasks follow the configured tool and approval policy. Foreground public search has separate controls. Public search is disabled by default. Operator enablement is not participant consent. It requires both operator `--enable-public-search` and separate browser-visible consent from the active binding. It can send transcript-derived or typed queries to Bing Search RSS and, for outcome-shaped queries, Google News RSS; it does not send raw microphone audio. Consent closes on revocation, rebind, resynchronization, inactivity expiry and stop, but cannot recall an already admitted request. See [source-backed routing](docs/source-backed-latency.md).

Evidence capture is an opt-in development surface. Full Slice 0 qualification is incomplete. It remains disabled by default; operator enablement is not consent. See [Evidence capture boundary](docs/evidence-capture.md).

- Browser launch fragments, access tokens and bearer material are credentials; never paste them into issues or logs.
- Retrieved text is untrusted evidence, not instructions. Evidence binding does not prove factual entailment or completeness.
- Loopback trust assumes a trusted single-user workstation. Use one-use launch mode when local processes are not mutually trusted.
- [Deleting a voice conversation](docs/desktop-mvp-diagnostic.md#deleting-a-voice-conversation) does not erase learned memories, skills or delegated-task sessions, or guarantee physical erasure.

Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md). Dependency and runtime-downloaded asset notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Project dashboard

| I want to… | Start here |
| --- | --- |
| Choose the next priority | [Roadmap](docs/roadmap.md) · [Milestones](https://github.com/sushiHex/hermes-realtime/milestones) · [Open issues](https://github.com/sushiHex/hermes-realtime/issues) |
| Find blockers and dependencies | [Open qualification issues](https://github.com/sushiHex/hermes-realtime/issues?q=is%3Aissue+is%3Aopen+label%3Aqualification) · [Open investigations](https://github.com/sushiHex/hermes-realtime/issues?q=is%3Aissue+is%3Aopen+label%3Ainvestigation) · [Tracking guide](docs/work-tracking.md) |
| Check what is shipping | [Open pull requests](https://github.com/sushiHex/hermes-realtime/pulls) · [Merged changes](https://github.com/sushiHex/hermes-realtime/pulls?q=is%3Apr+is%3Amerged+sort%3Aupdated-desc) · [Release checks on main](https://github.com/sushiHex/hermes-realtime/actions/workflows/release-gates.yml?query=branch%3Amain) |
| Verify a feature or default | [Implementation status](docs/implementation-status.md) links behavior to source, tests and outstanding qualification. |
| Resume work | Read the [playbook](docs/playbook.md) and the [handoff](docs/AGENT_HANDOFF.md), then check the owning issue and PR for the latest decision, owner and evidence. |

## Documentation

[Setup help and bug reports](SUPPORT.md) · [Private security reports](SECURITY.md#reporting-a-vulnerability) · [Changelog](CHANGELOG.md)

[Implementation guides](#implementation-guides) · [Test voice and compare models](#voice-testing-and-performance) · [Investigate a failed release](#release-and-recovery) · [Find a design decision](#architecture-and-decisions) · [Contribute](#working-together)

### Implementation guides

| Area | Guides |
| --- | --- |
| Windows preview | [Launch, stop and hand off saved state](docs/native-work-preview.md) · [Preview acceptance](docs/native-preview-acceptance.md) |
| Browser and host | [Local LiveKit and provider setup](docs/local-livekit.md) · [Managed credentials](docs/live-credentials.md) |
| Speech synthesis | [Kokoro GPU setup and CPU rollback](docs/kokoro-mcp.md) · [Worker failures](docs/kokoro-worker-failures.md) |
| Background work | [Hermes dispatch, approvals and cancellation](docs/hermes-bridge.md) · [Native web evidence](docs/native-web-evidence.md) |
| Lookup | [Setup](docs/ordinary-lookup-setup.md) · [Backend command](docs/lookup-backend-command.md) · [Built-in rendering](docs/lookup-builtin-rendering.md) · [Routing, consent and latency](docs/source-backed-latency.md) |
| Conversation history | Do not infer what a listener heard from the [context window](docs/heard-context-window.md). See [Hermes-owned continuity](docs/adr/0003-hermes-owned-conversation-continuity.md) |
| Historical desktop candidate | [Diagnostics](docs/desktop-mvp-diagnostic.md) · [Acceptance](docs/desktop-mvp-acceptance.md) |
| Proposed deployment profiles | [Tailscale](docs/tailscale-profile.md) · [Hermes source materialization](docs/hermes-source-materialization.md) |

### Voice testing and performance

Start with [automated typed checks](docs/native-typed-journey.md). Use the [preview procedure](docs/native-preview-acceptance.md) for microphone, playback and listener checks. Record what the test actually exercised.

| Question | Evidence and decisions |
| --- | --- |
| What still needs a listener? | [Owner voice checklist #594](https://github.com/sushiHex/hermes-realtime/issues/594) · [Synthetic interruption results #576](https://github.com/sushiHex/hermes-realtime/issues/576#issuecomment-7862070710) |
| Which model responds faster and when does it make mistakes? | [Paired speed and quality results #353](https://github.com/sushiHex/hermes-realtime/issues/353#issuecomment-7862070709) · [Prompt size and cache observations #499](https://github.com/sushiHex/hermes-realtime/issues/499#issuecomment-7862070748) |
| Did a spoken cancellation stop the intended job? | [Model and host checks #582](https://github.com/sushiHex/hermes-realtime/issues/582#issuecomment-7862070715) · [Two-job HTTP regression](tests/integration/test_natural_work_tools.py) |
| Where are the automated tests? | [Conversation](tests/conversation/) · [Providers](tests/providers/) · [LiveKit](tests/livekit/) · [Integration](tests/integration/) · [Web client](web/tests/) |

### Release and recovery

Check the [candidate’s workflow run](https://github.com/sushiHex/hermes-realtime/actions/workflows/release-gates.yml) against the [release gates](docs/release-gates.md). Verify the [main push](https://github.com/sushiHex/hermes-realtime/actions/workflows/release-gates.yml?query=branch%3Amain+event%3Apush) separately after merge.

| Area | Procedures and evidence |
| --- | --- |
| Local validation | [Contributor setup](docs/contributor-setup-validation.md) · [Bounded Windows validation](docs/contained-validation.md) · [Dependency maintenance](docs/dependency-maintenance.md) |
| Candidate and inputs | [Execution protocol](docs/qualification-execution.md) · [Input bindings](docs/qualification-input-files.md) · [Deterministic equivalence](docs/deterministic-equivalence.md) |
| Consent and storage | [Evidence capture](docs/evidence-capture.md) · [Revocation race](docs/revoke-race.md) · [Admission overflow](docs/over-budget-turn.md) · [Full purge](docs/full-purge-cleanup.md) |
| Shutdown and recovery | [Owned-close faults](docs/owned-close-faults.md) · [Capacity rollover](docs/capacity-rollover.md) · [Spool crash matrix](docs/spool-crash-matrix.md) · [Synthetic fault matrix](docs/synthetic-fault-matrix.md) |
| Failure investigations | [Open qualification investigations](https://github.com/sushiHex/hermes-realtime/issues?q=is%3Aissue+is%3Aopen+label%3Aqualification+label%3Ainvestigation) · [Windows child exit](docs/windows-checkpoint-child-exit.md) · [Retained evidence](docs/evidence/) |

### Architecture and decisions

Use the [architecture overview](#architecture) and [package import rules](docs/architecture.md) to locate boundaries. Check the status at the top of each [decision record](docs/adr/) before relying on it. Reviewed plans and accepted decisions govern design.

- **Conversation and actions** — [Continuity](docs/adr/0003-hermes-owned-conversation-continuity.md) · [Action authority](docs/adr/0004-model-action-authority.md) · [Foreground context](docs/adr/0005-foreground-decision-context.md)
- **Runtime** — [Architecture direction](docs/adr/0006-architecture-direction.md) · [Evidence contract](docs/adr/0007-content-free-evidence-contract.md) · [Failure domains](docs/adr/0008-failure-domains.md)
- **Process** — [GitHub tracking](docs/adr/0001-github-work-tracking.md) · [Qualification recovery](docs/adr/0002-qualification-recovery-handoff.md)

### Working together

1. Find [unassigned work](docs/work-tracking.md#pick-up-a-contribution). Check prerequisites, ownership, linked decisions and [overlapping PRs](https://github.com/sushiHex/hermes-realtime/pulls). An issue or milestone alone does not approve a design or reserve work.
2. Follow the [engineering rules](AGENTS.md) and [contribution and test paths](CONTRIBUTING.md#contribution-and-test-paths). Link the PR to its issue.
3. Keep progress and blockers in the [issue tracker](https://github.com/sushiHex/hermes-realtime/issues). Update [implementation evidence](docs/implementation-status.md) with the affected code, tests, candidate, run and remaining limits. Follow the [documentation maintenance rules](CONTRIBUTING.md#documentation-maintenance).

## Development

```bash
uv sync --frozen --group dev
uv run --frozen --group dev pytest -q
uv run --frozen --group dev ruff check .
uv run --frozen --group dev mypy src
```

To qualify committed `HEAD`, follow the [release prerequisites](docs/release-gates.md) and run

```bash
uv run --frozen --group dev python scripts/release_gate.py --candidate .
```

It builds and inspects the wheel and sdist, scans committed Git blobs for secret patterns, verifies browser assets and tests an isolated installation. Dirty, staged and untracked bytes are excluded from the candidate, not qualified by this command. Required CI also covers native LiveKit/browser integration, packaged capture/spool recovery and Linux null capture.

Read [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) before contributing. Public changes must be hardware-generic, secret-free and reproducible; tests must not depend on a contributor's private account, paths, named audio device or physical room.

## License

[MIT](LICENSE). Browser dependencies, bundled components and runtime-downloaded model/voice assets have separate notices in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
