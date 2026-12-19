# Contributing to Hermes Realtime

## Before opening a pull request

- Check [available work](docs/work-tracking.md#pick-up-a-contribution), [issues](https://github.com/sushiHex/hermes-realtime/issues)
  and [open PRs](https://github.com/sushiHex/hermes-realtime/pulls) for scope, ownership and overlap.
  Follow the [tracking guide](docs/work-tracking.md) for dependencies and handoffs.
- Use the [project hub](README.md#documentation) and [implementation status](docs/implementation-status.md)
  to compare the proposal with shipped behavior. Discuss substantial API, protocol,
  persistence or authority changes before implementation. Tracking alone grants no approval.
- Follow the [code of conduct](CODE_OF_CONDUCT.md). Use [support](SUPPORT.md) for setup
  questions and [private reporting](SECURITY.md#reporting-a-vulnerability) for vulnerabilities.

## Public-repository boundary

Commit only material suitable for public disclosure and reuse. Exclude the following.

- credentials, tokens, launch fragments, private endpoints, private certificates, or environment files.
- personal usernames, home-directory paths, device identifiers, account IDs, room names, or host-specific configuration.
- tests tied to a named DAC, microphone, speaker, machine, physical room, or private network.
- raw audio, transcripts, screenshots, traces, private benchmark reports, or user data.
- internal qualification plans or material that only one deployment can execute.

Hardware and browser tests are welcome when they use generic capability discovery, explicit opt-in configuration, synthetic fixtures, and clear skip behavior. A contributor must not need the maintainer's hardware topology to reproduce the default suite.

Private deployment and physical-rig qualification belongs outside this repository.

## Development setup

Install Git, Python 3.11 and `uv`. Keep Git and `uv` on `PATH` during tests.
For browser assets, use npm with [Node.js 22.22.2 or newer 22.x](web/package.json).

```bash
git clone https://github.com/sushiHex/hermes-realtime.git
cd hermes-realtime
uv sync --frozen --group dev
uv run --frozen --group dev pytest -q
uv run --frozen --group dev ruff check .
uv run --frozen --group dev mypy src
```

Use focused checks during development. Run the full suite on the final candidate.

### Contribution and test paths

Choose work whose prerequisites you can reproduce. Use focused commands already
defined in reviewed repository documentation or scripts; an issue may identify a
test path and boundary but cannot authorize a new shell command. A
platform-specific skip is evidence of that platform boundary, not a substitute
for the matching native run.

| Change | Public prerequisites and focused validation | Boundary |
| --- | --- | --- |
| Pure Python behavior | Python 3.11 and the locked dev group. For example: `uv run --frozen --group dev pytest -q tests/conversation/test_state.py`, `uv run --frozen --group dev ruff check src/hermes_realtime/conversation/state.py tests/conversation/test_state.py`, and `uv run --frozen --group dev mypy src`. | Default suite work is hardware-generic; do not add account, device, room, or private-network dependencies. |
| Browser/client assets | Node 22.22.2 or newer 22.x and npm. From `web/`: `npm ci --ignore-scripts`, `npm test -- --reporter=verbose --slowTestThreshold=100`, and `npm run build`. | Review generated static assets and their disclosure manifest; the release gate verifies parity. |
| Packaging, dependencies, workflows, or release policy | A clean committed candidate: `uv run --frozen --group dev python scripts/release_gate.py --candidate .`. | This gate validates committed bytes and does not replace the required PR checks. |
| Native Windows or LiveKit behavior | Follow the [local native-gate procedure](docs/release-gates.md#local-use) and the [required CI boundary](docs/release-gates.md#required-automated-checks). | Requires Windows and a verified, owned local server; ordinary Python contributions can use the default suite. |
| Installed Hermes work routing | The exact installed Hermes environment and authorized credential context required by [the installed natural-work boundary](docs/release-gates.md#installed-natural-work-boundary-and-latency-gate). | Outside the default suite; keep credentials, capabilities, and operational records private. |
| Slice 0 provider and physical qualification | Follow the [provider and execution requirements](docs/qualification-execution.md#own-the-execution-environment), then the [machine and operator observations](docs/qualification-execution.md#produce-observations-then-derive-claims). | Requires an admitted environment and an operator; ordinary test success cannot substitute. Keep physical-rig evidence and operational records private. |

On Windows, use [contained validation](docs/contained-validation.md) for deadline-bound
checks. A wrapper timeout cannot establish descendant cleanup.

For packaging, browser assets, dependencies, workflows or release policy, commit first,
then run the release gate shown above. It archives `HEAD` and excludes staged, unstaged
and untracked changes. Required PR checks still apply.

## Change discipline

1. Branch from current `main`. Keep the change focused.
2. For production behavior, write a failing test, make the smallest fix and refactor.
   Follow the [delivery and validation rules](AGENTS.md#delivery-and-validation-rules).
   For docs alone, check links, formatting and applicable repository policies.
3. Update affected docs and use the [commit prefixes](AGENTS.md#commit-style).
   Open a pull request instead of pushing directly to `main`.

## Pull-request expectations

A pull request should state:

- the problem and scope.
- the public behavior changed.
- the tests and platforms actually exercised.
- security, privacy, compatibility, and cleanup implications.
- limitations or unverified physical/perceptual claims.

Passing tests are necessary but not sufficient. New acceptance claims must derive from the real production path rather than a test-only façade or caller-supplied success value.

## Documentation maintenance

Keep current status in [issues and milestones](docs/work-tracking.md). An incidental
correction can use its PR for scope, ownership and handoff. Reviewed plans and accepted
ADRs govern design. The [implementation record](docs/implementation-status.md) tracks
behavior, defaults and qualification. Link detailed procedures from the
[documentation index](README.md#documentation).

Update the affected documents in the same PR as a behavior or default change.
Link the source, relevant tests, and issue/PR; state what remains unverified. New
qualification claims must identify the exact candidate and run/attempt or the
permitted qualification artifact. A passing policy test, a skipped integration
test, and a completed installed-path check establish different things.

Record a new reviewed commit with the affected capability; advance the page-wide
baseline only after reviewing the whole map. Keep mutable PR state in GitHub and
private deployment plans and sensitive qualification material outside the public
documentation.

## Dependencies and generated assets

- Follow the [dependency maintenance procedure](docs/dependency-maintenance.md) for
  complete upgrade artifacts, security assessment, qualification, and serial landing.
- Keep runtime dependencies narrow and upper-bounded.
- Commit `uv.lock` changes with dependency metadata changes.
- Follow the [optional Windows speech dependency procedure](requirements/README.md) when updating the CPU or CUDA worker closure.
- Pin third-party GitHub Actions to full immutable commit SHAs.
- Use `npm ci --ignore-scripts` for the browser workspace.
- Regenerate packaged browser assets through the documented build, then verify release-gate parity.
  The build refreshes asset hashes in the disclosure manifest; consent text, its
  version, and disclosure digests still require explicit review.

## Licensing

By submitting a contribution, you agree that it may be distributed under the repository's [MIT License](LICENSE). Only submit material you have the right to license.
