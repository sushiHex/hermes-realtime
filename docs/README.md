# Hermes Realtime project hub

<a id="collaborator-guide"></a>

[Project overview and installation](../README.md) · [Implementation status](implementation-status.md) · [Agent handoff](AGENT_HANDOFF.md) · [Release gates](release-gates.md)

## Project dashboard

| I want to… | Start here |
| --- | --- |
| Choose the next priority | [Roadmap](roadmap.md) · [Milestones](https://github.com/sushiHex/hermes-realtime/milestones) · [Open issues](https://github.com/sushiHex/hermes-realtime/issues) |
| Find blockers and dependencies | [Open qualification issues](https://github.com/sushiHex/hermes-realtime/issues?q=is%3Aissue+is%3Aopen+label%3Aqualification) · [Open investigations](https://github.com/sushiHex/hermes-realtime/issues?q=is%3Aissue+is%3Aopen+label%3Ainvestigation) · [Tracking guide](work-tracking.md) |
| Check what is shipping | [Open pull requests](https://github.com/sushiHex/hermes-realtime/pulls) · [Merged changes](https://github.com/sushiHex/hermes-realtime/pulls?q=is%3Apr+is%3Amerged+sort%3Aupdated-desc) · [Release checks on main](https://github.com/sushiHex/hermes-realtime/actions/workflows/release-gates.yml?query=branch%3Amain) |
| Verify a feature or default | [Implementation status](implementation-status.md) links behavior to source, tests and outstanding qualification. |
| Resume work | Read the [handoff](AGENT_HANDOFF.md), then check the owning issue and PR for the latest decision, owner and evidence. |

[Run the preview](#implementation-guides) · [Test voice and compare models](#voice-testing-and-performance) · [Investigate a failed release](#release-and-recovery) · [Find a design decision](#architecture-and-decisions) · [Contribute](#working-together)

## Implementation guides

| Area | Guides |
| --- | --- |
| Windows preview | [Launch, stop and hand off saved state](native-work-preview.md) · [Preview acceptance](native-preview-acceptance.md) |
| Browser and host | [Local LiveKit and provider setup](local-livekit.md) · [Managed credentials](live-credentials.md) |
| Speech synthesis | [Kokoro GPU setup and CPU rollback](kokoro-mcp.md) · [Worker failures](kokoro-worker-failures.md) |
| Background work | [Hermes dispatch, approvals and cancellation](hermes-bridge.md) · [Native web evidence](native-web-evidence.md) |
| Lookup | [Setup](ordinary-lookup-setup.md) · [Backend command](lookup-backend-command.md) · [Built-in rendering](lookup-builtin-rendering.md) · [Routing, consent and latency](source-backed-latency.md) |
| Conversation history | [Heard context](heard-context-window.md) · [Hermes-owned continuity](adr/0003-hermes-owned-conversation-continuity.md) |
| Historical desktop candidate | [Diagnostics](desktop-mvp-diagnostic.md) · [Acceptance](desktop-mvp-acceptance.md) |
| Proposed deployment profiles | [Tailscale](tailscale-profile.md) · [Hermes source materialization](hermes-source-materialization.md) |

## Voice testing and performance

Start with [automated typed checks](native-typed-journey.md). Use the [preview procedure](native-preview-acceptance.md) for microphone, playback and listener checks. Record what the test actually exercised.

| Question | Evidence and decisions |
| --- | --- |
| What still needs a listener? | [Owner voice checklist #594](https://github.com/sushiHex/hermes-realtime/issues/594) · [Synthetic interruption results #576](https://github.com/sushiHex/hermes-realtime/issues/576#issuecomment-7862070710) |
| Which model responds faster and when does it make mistakes? | [Paired speed and quality results #353](https://github.com/sushiHex/hermes-realtime/issues/353#issuecomment-7862070709) · [Prompt size and cache observations #499](https://github.com/sushiHex/hermes-realtime/issues/499#issuecomment-7862070748) |
| Did a spoken cancellation stop the intended job? | [Model and host checks #582](https://github.com/sushiHex/hermes-realtime/issues/582#issuecomment-7862070715) · [Two-job HTTP regression #687](https://github.com/sushiHex/hermes-realtime/pull/687) |
| Where are the automated tests? | [Conversation](../tests/conversation/) · [Providers](../tests/providers/) · [LiveKit](../tests/livekit/) · [Integration](../tests/integration/) · [Web client](../web/tests/) |

## Release and recovery

Check the [candidate’s workflow run](https://github.com/sushiHex/hermes-realtime/actions/workflows/release-gates.yml) against the [release gates](release-gates.md). Verify the [main push](https://github.com/sushiHex/hermes-realtime/actions/workflows/release-gates.yml?query=branch%3Amain+event%3Apush) separately after merge.

| Area | Procedures and evidence |
| --- | --- |
| Local validation | [Contributor setup](contributor-setup-validation.md) · [Bounded Windows validation](contained-validation.md) · [Dependency maintenance](dependency-maintenance.md) |
| Candidate and inputs | [Execution protocol](qualification-execution.md) · [Input bindings](qualification-input-files.md) · [Deterministic equivalence](deterministic-equivalence.md) |
| Consent and storage | [Evidence capture](evidence-capture.md) · [Revocation race](revoke-race.md) · [Admission overflow](over-budget-turn.md) · [Full purge](full-purge-cleanup.md) |
| Shutdown and recovery | [Owned-close faults](owned-close-faults.md) · [Capacity rollover](capacity-rollover.md) · [Spool crash matrix](spool-crash-matrix.md) · [Synthetic fault matrix](synthetic-fault-matrix.md) |
| Failure investigations | [Packaged shutdown #689](https://github.com/sushiHex/hermes-realtime/issues/689) · [Voice candidate #688](https://github.com/sushiHex/hermes-realtime/pull/688) · [Windows child exit](windows-checkpoint-child-exit.md) · [Retained evidence](evidence/) |

## Architecture and decisions

Use the [architecture overview](../README.md#architecture) and [package import rules](architecture.md) to locate boundaries. Check the status at the top of each [decision record](adr/) before relying on it. Reviewed plans and accepted decisions govern design.

- **Conversation and actions** — [Continuity](adr/0003-hermes-owned-conversation-continuity.md) · [Action authority](adr/0004-model-action-authority.md) · [Foreground context](adr/0005-foreground-decision-context.md)
- **Runtime** — [Architecture direction](adr/0006-architecture-direction.md) · [Evidence contract](adr/0007-content-free-evidence-contract.md) · [Failure domains](adr/0008-failure-domains.md)
- **Process** — [GitHub tracking](adr/0001-github-work-tracking.md) · [Qualification recovery](adr/0002-qualification-recovery-handoff.md)

## Working together

Start with the [contributor guide](../CONTRIBUTING.md) for local setup and repository boundaries.

1. Find [unassigned work](work-tracking.md#pick-up-a-contribution). Check prerequisites, ownership, linked decisions and [overlapping PRs](https://github.com/sushiHex/hermes-realtime/pulls). An issue or milestone alone does not approve a design or reserve work.
2. Follow the [engineering rules](../AGENTS.md) and [contribution and test paths](../CONTRIBUTING.md#contribution-and-test-paths). Link the PR to its issue.
3. Keep progress and blockers in the [issue tracker](https://github.com/sushiHex/hermes-realtime/issues). Update [implementation evidence](implementation-status.md) with the affected code, tests, candidate, run and remaining limits. Follow the [documentation maintenance rules](../CONTRIBUTING.md#documentation-maintenance).
