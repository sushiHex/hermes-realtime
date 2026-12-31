# Native work voice preview

`preview_cutover.py` prepares a source and wheel bound preview, then reuses the
Windows process owner for launch and cleanup. It does not select tools from a
task objective. A `native` plan stages the capability profile through
`native_work_profile`; a `lookup` plan keeps the separate ordinary-lookup
readiness gate and interactive lookup gateway.

## Setup order

These steps take a PC to a preview that is ready to launch. They need 64-bit Windows,
[Git](https://git-scm.com/downloads/win) and
[uv](https://docs.astral.sh/uv/getting-started/installation/), which fetches Python 3.11.
See also the [support limits](#support-limits). Run them in one PowerShell window.

`<preview-root>` is a new folder that only your account can read, for example under your user
profile, outside every checkout and synced folder. It will hold credentials. Keep its path
under 100 characters: files below it add about 140, and by default Windows allows 260 in all.
The [example plan](../scripts/preview-plan.example.json) calls it `C:/preview` and uses the
names these commands create in it.

1. Get the source, the host Python and the
   [pinned LiveKit server](local-livekit.md#pinned-development-server). Clone with history, not
   `--depth 1`: the source check also reads the parent commit.

   ```powershell
   $root = "<preview-root>"
   $checkout = "$root\hermes-realtime"
   git clone https://github.com/sushiHex/hermes-realtime $checkout
   Set-Location -LiteralPath $checkout
   uv sync --frozen --dev --extra local
   $previewPython = "$checkout\.venv\Scripts\python.exe"
   uv run --frozen python -m scripts.local_livekit install
   ```

   The last command prints the path for `executables.livekit`.
2. Build the wheel and install it alone into the runtime target. `copy` gives the target its
   own files instead of links into uv's cache.

   ```powershell
   uv build --wheel
   $wheel = (Get-Item dist\hermes_realtime-*.whl).FullName
   uv pip install --no-deps --link-mode copy --python $previewPython `
     --target "$root\runtime" $wheel
   ```
3. Install Hermes at an exact commit in an environment of its own, then the wheel's
   dependencies beside it. The gateway runs the wheel's code from the runtime target, which
   holds no dependencies. Without them the gateway cannot start, and the run ends as
   `child_exited_during_start`.

   ```powershell
   $hermes = "$root\hermes-home\hermes-agent"
   git init $hermes
   git -C $hermes config core.autocrlf false
   git -C $hermes config core.longpaths true
   git -C $hermes fetch --depth 1 https://github.com/NousResearch/hermes-agent `
     29112bef099274229cadff79cdff7bf7b99c4b77
   git -C $hermes checkout --detach FETCH_HEAD
   uv sync --project $hermes --python 3.11 --extra all --locked
   uv pip install --reinstall-package hermes-realtime `
     --python "$hermes\.venv\Scripts\python.exe" $wheel "pyjwt==2.13.0"
   ```

   The last argument keeps the PyJWT version this Hermes commit pins, which the install would
   otherwise replace. These commands set no variable and start nothing. Hermes's own
   [installer](desktop-mvp-diagnostic.md#1-install-hermes-at-the-exact-commit) also works, with
   its Python under `venv` instead of `.venv`, but it sets `HERMES_HOME` and `PATH` for your
   user, runs `hermes setup` and offers to start a gateway. If you use it, set
   `$env:HERMES_HOME` to a separate folder first, start no gateway and skip the rest of that
   guide.
4. Install the [Codex CLI](#codex-cli), sign in, and install [vram-mcp](#vram-mcp).

   ```powershell
   mkdir "$root\codex"
   $codex = "https://github.com/openai/codex/releases/download/rust-v0.180.0"
   curl.exe --fail --location --output "$root\codex.tar.gz" `
     "$codex/codex-package-x86_64-pc-windows-msvc.tar.gz"
   tar -xzf "$root\codex.tar.gz" -C "$root\codex"
   & "$root\codex\bin\codex.exe" login
   uv venv --python 3.11 "$root\vram-mcp"
   uv pip install --python "$root\vram-mcp\Scripts\python.exe" `
     "git+https://github.com/sushiHex/vram-mcp@5c88cc6c8215d7adbbab1003632bb4765af4bdc6"
   mkdir "$root\vram-mcp-state"
   ```
5. Download the two [speech models](#speech-caches). If a speech library cannot load because
   `MSVCP140.dll` is missing, install Microsoft's
   [Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)
   (x64).
6. Write the plan. It comes before the speech receipt and the profile, which both use it.
   Copy the example, put your folder in place of every `C:/preview`, written with `/`, and
   choose [free ports](#livekit-and-ports).

   ```powershell
   copy scripts\preview-plan.example.json "$root\plan.json"
   git -C $checkout rev-parse HEAD "HEAD^{tree}"
   git -C $hermes rev-parse HEAD "HEAD^{tree}"
   $record = (Get-ChildItem -LiteralPath "$root\runtime" -Recurse -Filter RECORD).FullName
   Get-FileHash -LiteralPath $wheel, $record, "$root\vram-mcp\Scripts\vram-mcp.exe" |
     ForEach-Object { "$($_.Hash.ToLower())  $($_.Path)" }
   ```

   These print, in order, both `revision` and `tree` pairs, `realtime.wheel_sha256`,
   `realtime.record_sha256` and `native_status.sha256`. Set `realtime.wheel` to the wheel's
   path and `executables.livekit` to the path from step 1. If Git is not in
   `C:\Program Files\Git`, set `realtime.git_executable` to your `git.exe`. The plan only
   records that path; the checks run the `git` on your `PATH`.
7. Write the [profile source](#hermes-source-and-profile): the settings, then the secrets,
   which never appear on screen. The companion port comes from the plan.

   ```powershell
   mkdir -Force "$root\profile"
   copy scripts\native-profile-config.example.yaml "$root\profile\config.yaml"
   $port = (Get-Content -Raw -LiteralPath "$root\plan.json" | ConvertFrom-Json).ports.companion
   $secret = { & $previewPython -c "import secrets; print(secrets.token_urlsafe(32))" }
   @("API_SERVER_KEY=$(& $secret)",
     "HERMES_REALTIME_COMPANION_PORT=$port",
     "HERMES_REALTIME_COMPANION_TOKEN=$(& $secret)") |
     Set-Content -Encoding ascii -LiteralPath "$root\profile\.env"
   ```

   Running this again starts both files over: it replaces the two keys and drops everything
   you added. Then set the [model provider](#model-provider) in `config.yaml` and after that
   add its key to `.env`, with the key of the [web backend](#web-tools-backend-and-credential)
   you choose if it needs one.
8. For managed GPU speech only, prepare the worker and its configuration
   ([managed Kokoro](kokoro-mcp.md)).
9. Run the [commands](#commands) from the checkout root.

## Prerequisites

What the setup installs, and what each part must satisfy. The preview needs no Hermes core
patch: Hermes v0.20 and later provide the `/v1/runs` surface the bridge uses, and the
additive patch applies only to v0.19 ([bridge requirements](hermes-bridge.md)). The plan
starts from the [example plan](../scripts/preview-plan.example.json), the profile from the
redacted [profile skeleton](../scripts/native-profile-config.example.yaml). The example is a
CPU Kokoro plan: it has no managed GPU worker fields (`kokoro_mcp_config`), so it
does not reproduce an operator's opt-in GPU worker profile. The skeleton is JSON,
which is also valid YAML, and holds no model provider or credential. Digests and
paths are placeholders; a test keeps both accepted by the plan parser and the native
profile validators, and checks that they still refuse a missing field or mismatched
model.

| Interpreter | Plan field | Role and requirements |
| --- | --- | --- |
| Host Python (`$previewPython`) | `executables.host_python` | The checkout's environment, with the `local` extra. Runs this script and the host. `prepare` checks that its `moonshine-voice`, `kokoro-onnx` and `onnxruntime` are the plan's `speech` versions and that it has no `onnxruntime-gpu`. An opt-in managed Kokoro GPU worker runs in its own environment. |
| Hermes Python | `hermes.python` | Hermes at an exact commit, plus the dependencies of the hermes-realtime wheel. Runs the gateway. |
| Isolated runtime | `realtime.runtime_target` | The hermes-realtime wheel alone, installed with `--no-deps`; the host, the gateway and preflight import it from this target. |

Two Hermes pins have different roles. `29112bef` (v0.21.0) is the owner-selected
qualification baseline used by the installed-boundary gates and the recorded
diagnostic (`scripts/real_gate_support.py`). `3c27eb62` (release v2026.8.3) is the
reviewed publisher source for release-candidate qualification
(`scripts/qualification_hermes_source.py`). The plan binds the revision and tree you
actually install.

The source profile's `config.yaml` must match the plan's background model and
effort, keep `agent.reasoning_overrides` empty, use manual approvals with
unattended consequential effects denied, and set the `hermes-realtime` plugin entry's
`allow_tool_override` to `false`; staging keeps only that plugin. It must not select
an external memory provider: at the pinned Hermes baseline `memory.provider` alone
selects one, and an absent key or its empty-string default means built-in memory only.
Staging and preflight refuse a non-empty `memory.provider` with the fixed error
`memory_provider_selected`, and a `memory` section or `memory.provider` of the wrong
exact type with `memory_provider_refused`. The category alone, never the provider's
name or settings, is retained as `failure_category` in `prepare`'s
`preparation-refused.private.json` and in the preflight `[voice-preview]` status line.
The `prepared.private.json`
receipt records `memory_provider_config_inspection` (`absent` or `builtin`). This is a
configuration inspection only; no runtime readback of the gateway's effective memory
state exists. `native_status.command` is the launcher of
the public [vram-mcp](https://github.com/sushiHex/vram-mcp) server; the staged
profile exposes only its `vram_status` tool. It returns the GPU's current use, the names of the
programs using it and the loaded Ollama models. The plugin always has it leave out those
programs' command lines, whatever the job asked for.

Staging also sets the plugin's `read_only_tools` setting to `true`, and preflight refuses
a profile without it. The plugin then blocks every Hermes tool call in that gateway
except web search, web extract, `vram_status`, Hermes's two tool-list helpers and, only with
a [project copy](#reading-one-project) configured, the three project tools, and, only when
[switched on](#reading-this-pcs-basic-numbers), `this_pc_status`.
Nothing can approve a blocked call. The block also covers the memory and skill tools, with
one exception: while a voice companion review is running, that review may use `memory`,
`skills_list`, `skill_view` and `skill_manage` in addition to those reads. A background job,
or a review that Hermes starts by itself after one, cannot save anything.

The plugin does the blocking, so nothing is blocked if Hermes does not load it. The real
protection against that is the start order: the plugin installs the block before it opens the
companion port, and the preview host starts only once that port is open. The gateway may
still answer authenticated requests until the launch gives up waiting, after 15 minutes.

Under `plugins`, the staged profile holds only `enabled`, `entries` and
`hook_callback_timeout`. Staging leaves out any other key of the source profile, such as
`disabled`, which would keep the plugin from loading, and preflight refuses one. Both refuse
a top-level `HERMES_SAFE_MODE` key, with which Hermes loads no plugins.
`hook_callback_timeout` must be `0`: with a time limit, Hermes refuses a job's tool call
without asking the plugin whenever it is still asking about another job's.

After a tool call, Hermes looks for an `AGENTS.md`, `CLAUDE.md` or `.cursorrules` near any
file location in the arguments and adds it to the result, but only from below its working
folder. Staging therefore creates `empty-working-folder` in the staged profile and points
`terminal.cwd` at it, replacing any value from the source profile. Preflight refuses a
`terminal.cwd` that is missing, relative or not an empty folder, so put nothing there. With
`read_only_tools` on, the plugin also removes file locations from allowed calls and all
arguments from blocked ones, so Hermes does not look them up at all. That second step does
not cover a call that Hermes gives up on after a timeout or a stop: nothing is added to its
result, but Hermes still resolves the path, over the network if it names another host.

Two Hermes runtimes hand the whole turn to another program that runs its own tools, where the
plugin cannot block anything: the Codex app server and GitHub Copilot over ACP. Staging and
preflight refuse a profile with `codex_app_server`, `copilot-acp` or an `acp://` address in
any value, even inside a longer name or a sentence. Only `model_catalog.excluded_providers`
may name one, because it hides a provider, and so may the path of a
[project copy](#reading-one-project), because it only names a file. They read neither `.env`
nor what a `${NAME}` reference stands for, which Hermes fills in when it loads the profile.
So write provider names, API modes and addresses out in `config.yaml`, and set
`model.provider` there: without it, Hermes takes `HERMES_INFERENCE_PROVIDER` from `.env`.

They also refuse a profile whose `skills.inline_shell` is anything but absent or `false`:
with it on, a companion review could save a skill holding a shell command and run it by
viewing it.

Each of these refusals has its own category, reported in the same two places as the memory
ones:

| Category | What was refused |
| --- | --- |
| `plugin_settings_refused` | A setting under `plugins`, including a missing `allow_tool_override: false`, or `HERMES_SAFE_MODE` |
| `working_folder_refused` | `terminal.cwd`, or a `terminal` section that is not a mapping |
| `model_runtime_refused` | A value that names one of the two runtimes |
| `skill_commands_refused` | `skills.inline_shell`, or a `skills` section that is not a mapping |
| `project_snapshot_refused` | `project_snapshot` that is malformed or under the plugin's old `config` key, or whose copy is missing or changed |
| `project_web_evidence_refused` | A project copy without `web_evidence: true` |
| `this_pc_status_refused` | `this_pc_status` that is neither `true` nor `false`, or is under the plugin's old `config` key |
| `native_web_presentation_config` | `web_evidence: true` without a usable `presentation` |
| `project_agent_settings_refused` | A project copy with `agent.stall_guards` or `agent.intent_ack_continuation` on or missing, or an `agent` section that is not a mapping |

An output prepared before these rules existed cannot be finalized or launched. Prepare again
into a new output.

### Codex CLI

`executables.codex` is the absolute path to an installed Codex CLI executable. The setup
installs `rust-v0.180.0`, the version this preview was run with on `gpt-6.1-terra`; an older
one may not offer that model. The preview itself does not check the CLI version. Release
qualification does: it still admits only the `rust-v0.145.0` Windows package, by archive
SHA-256 (`scripts/qualification_codex_files.py`). Sign in with a ChatGPT account;
`codex login status` reports it. The live-credential route requires file-based CLI credential
storage, and keyring-only storage is unsupported
([live credentials](live-credentials.md)). The signed-in account must have the plan's
`models.foreground`, `gpt-6.1-terra` in the example, and on that route its
`models.background` too.

### vram-mcp

The commit in the setup is a pin to copy, not a qualification of that revision.
`native_status.sha256` is the launcher's own SHA-256: the installer generates the launcher,
so its bytes are specific to each installation. `native_status.state_dir` must be an existing
directory. `python_user_base` is `null` unless the install is a Python user-base install, in
which case it must also be an existing directory (`scripts/native_work_profile.py`).

### Realtime source, wheel and runtime target

`realtime.source` must be the checkout whose `scripts/preview_cutover.py` you run, with
`HEAD` at `realtime.revision` and `realtime.tree`, and the wheel must be built from that
commit. The checkout must be completely clean, untracked files included: keep the plan, the
output directory and every other working file outside it (`.venv/` and `dist/` are ignored,
so they may stay there). `realtime.record_sha256` is the SHA-256 of
`hermes_realtime-<version>.dist-info\RECORD` inside `realtime.runtime_target`. The runtime
target may hold only that install. A bytecode cache there is an unexpected file and refuses
preparation: leave `UV_COMPILE_BYTECODE` unset when installing, and run everything that
imports from the target with `-B`.

### Hermes source and profile

`hermes.source` must be at `hermes.revision` with no modified or untracked Python files. On
Windows `git status` there always lists one file under `contributors/emails`, because two
names differ only in case; that is accepted. Keep no `.env` in that checkout: the gateway
reads one there for any key the profile's `.env` lacks. `hermes.profile_source` is a curated
directory, not a live Hermes home. It may contain only `config.yaml`, `.env`,
`SOUL.md`, `skills`, `hooks` and `plugins`, without links, within 4096 files and
64 MiB. `finalize` refuses any other entry, including a Hermes `auth.json`, so a
provider sign-in stored there cannot be carried, and each start removes the `auth.json`
that Hermes wrote in [the home it is served from](#the-hermes-home-every-copy-shares):
supply the background model's
credential through `.env` or the `key_cmd` route. `prepare` reads only `config.yaml` and
the companion lines of `.env`; everything else is checked at `finalize`, so an accepted
`prepare` does not show that the profile source is acceptable.

The `.env` is copied unread into the staged profile by `finalize`. It must hold one
`API_SERVER_KEY` of at least 32 random characters, `HERMES_REALTIME_COMPANION_PORT`
equal to the plan's `ports.companion`, and a `HERMES_REALTIME_COMPANION_TOKEN` of 24 to
512 random characters. Use new random values, and save the file as UTF-8 without a byte
order mark. Do not set `API_SERVER_HOST` or `API_SERVER_PORT` in it: Hermes lets `.env`
override the host and port the owner passes from the plan, and the preview then waits for a
gateway that listens elsewhere.

### Model provider

Background work needs a provider and its credential. `hermes setup` writes them to a Hermes
home that the preview does not read. To use an OpenAI API key, first change the `model` line
of the profile source's `config.yaml` to this:

```json
  "model": {"default": "gpt-6-luna", "provider": "openai-api"},
```

Only then add `OPENAI_API_KEY=<key>` to its `.env`. Use that exact provider name: Hermes
refuses `openai`. With only this key and no provider override, omitting `model.provider` can
send your OpenAI key to OpenRouter. `prepare` checks neither the key nor whether it may use
the model.
`model.default` must equal the plan's `models.background`, which cannot contain `/`, so a
model that a provider names with one, as OpenRouter does, cannot be used. The optional
live-Codex `key_cmd` route uses the Codex CLI's sign-in instead of a key; see
[live credentials](live-credentials.md).

### LiveKit and ports

`executables.livekit` must be the shared verified server that
`uv run --frozen python -m scripts.local_livekit path` prints; the owner refuses another copy
as `livekit_path_binding` after `launch`. The owner starts its own LiveKit process on
`ports.livekit`, with its media on `ports.livekit_rtc_tcp` and `ports.livekit_rtc_udp`. Give
both media ports or neither: without them LiveKit uses 7881 and 7882, as a development
LiveKit server does too. Choose ports from 1024 to 49151, other than 7880 to 7882; by
default Windows hands out higher ones to any program, and after a restart it can reserve
blocks of them for itself. All must be free at launch. `output` must not exist yet and its
parent directory must.

The owner checks the ports before it starts anything. It refuses one in use as
`selected_port_occupied`, and one that Windows does not let it open as
`selected_port_unavailable`. `netsh interface ipv4 show excludedportrange protocol=tcp`, and
the same with `udp`, lists the reserved ones. Choose another port in the plan, for the
companion also in the profile source's `.env`, and prepare a new output.

Who holds a port comes from the Windows kernel's own tables. Reading them takes milliseconds and
has no time limit, so this check doesn't time out on a busy PC. A `failure_category` that starts
with `port_table_` means Windows gave no complete answer. The check then refuses, and a
`[port-table]` line on stderr names the table and the reason.

### Speech caches

`prepare` copies speech assets only from the two existing cache directories the plan
names. It downloads nothing, so populate them once. `$root` and `$previewPython` are the
[setup's](#setup-order).

**Moonshine.** Download the model for the plan's `speech.stt_tier` into the directory
the plan names as `speech_assets.moonshine_cache`, using the host Python:

```powershell
& $previewPython -I -B -m moonshine_voice.download --stt --language en `
  --model-arch 5 --root "$root\speech-assets\moonshine"
```

`--model-arch` takes the package's numeric streaming architecture: `2` for `tiny`,
`4` for `small`, `5` for `medium`. The command needs network access to
`download.moonshine.ai`. It checks each file against the size and CRC32C in the
package's own catalog, and also tries to fetch the English spelling model. Files land
under `download.moonshine.ai\model\`, the layout the host later reads
through `MOONSHINE_VOICE_CACHE`. With a complete cache the host start downloads nothing
for Moonshine; if the spelling files are missing, the package tries to fetch them at
host start and continues without them. `prepare` does not check that the cache holds
the plan's tier, so download only that one architecture into a dedicated directory; a
cache for another tier is found only at host start. This repository does not pin
Moonshine model hashes: the receipt pins the bytes you downloaded. Before writing the
receipt, check that an interrupted download left no `.partial` or `.lock` file in the
directory; an empty file is refused as `speech_asset_size`.

**Kokoro.** `speech_assets.kokoro_cache` must be a directory named by the pinned model
SHA-256, `beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a`, holding
`kokoro-v1.0.onnx` and `voices-v1.0.bin` from the kokoro-onnx
[`model-files-v1.1` release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1).
A host that has already spoken with Kokoro under this account has them in
`.cache\hermes-realtime\kokoro\<model-sha256>\` under the user profile. Otherwise
download them:

```powershell
$kokoro = "$root\speech-assets\kokoro\" +
  "beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a"
mkdir $kokoro
foreach ($name in "kokoro-v1.0.onnx", "voices-v1.0.bin") {
  curl.exe --fail --location --output "$kokoro\$name" `
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/$name"
}
```

Their exact sizes and SHA-256 values are pinned in
`src/hermes_realtime/providers/kokoro.py`, and the receipt command refuses any other bytes.

**Receipt.** `prepare` requires a speech asset receipt at the plan's
`speech_assets.receipt`.
The first of the [commands](#commands), `make-speech-receipt`, writes it
from the caches that already exist; it never downloads anything. Use a dedicated
Moonshine cache directory,
not a shared one: every file in it is admitted and staged. The two cache roots must
not contain each other. The receipt is a version 1
JSON object with `moonshine_tier`, `moonshine_package_version`, `moonshine_cache_root`
and `kokoro_cache_root` (resolved absolute paths equal to the plan's caches),
`kokoro_model_sha256`, `kokoro_model_bytes`, `kokoro_voice`, `kokoro_voice_sha256`,
`kokoro_voice_bytes`, and `files` and `file_sizes`, which map the same absolute
file paths to SHA-256 and byte size. It lists every regular file under the Moonshine
cache and exactly the pinned Kokoro model and voice files, whose directory is named by
the pinned model SHA-256. The command refuses links, pin mismatches including file
name case, an empty Moonshine cache, the consumer's count, size and path bounds, and
an existing receipt (it never overwrites).

### Web tools backend and credential

The native profile gives Hermes background work the `web` toolset (`web_search` and
`web_extract`). Hermes chooses the backend, not this repository, from the `web` section
of the profile's `config.yaml`, which staging copies unchanged. At the `29112bef`
baseline (`tools/web_tools.py`):

1. `web.search_backend` and `web.extract_backend` select a backend per tool.
2. Otherwise `web.backend` selects one for both. If only one per-tool key is set and
   `web.backend` is empty, the other tool uses Firecrawl.
3. With no stored selection, Hermes picks the first available of: an Exa, Parallel or
   Keenable API key; a Firecrawl API key or self-hosted Firecrawl URL; the managed tool
   gateway; a SearXNG URL; a Brave Search key; the `ddgs` package if it is importable;
   then any plugin-registered provider.
4. With none of those, it uses the keyless tier. If `web.keyless_fallback` is `false`,
   it selects Firecrawl, which fails without a key.

A stored selection is never replaced by another configured backend. These keyless
behaviors still apply to it:

- A selected Exa, Parallel, Firecrawl or Keenable backend with no key uses that
  vendor's keyless endpoint, unless `web.provider_tier.<name>` is `paid`. The value
  `free` forces the keyless endpoint even when a key is set.
- A failed keyed call is retried once through the keyless tier, unless
  `web.keyless_rescue` is `false`.
- A keyless call that is rate limited can be answered by another keyless vendor, so
  the backend you selected is not always the one that served a result.

Setting `web.keyless_fallback: false` turns the whole keyless tier off, including the
retry.

A keyed backend needs that provider's own API key, or for SearXNG and self-hosted
Firecrawl a service URL, in the environment variable Hermes names for it. Put it in the
profile source's `.env`. The owner starts the gateway with a reduced environment, so a
key exported in your shell does not reach it. Never put a key in the plan,
`config.yaml`, a command line or an issue.

The keyless tier needs no credential. It sends search queries and requested URLs to
third-party public endpoints without an account or user identifier, from this
machine's network address.

The example profile selects `parallel`, which needs no key. Keep a selection that can open
pages: Exa, Parallel, Firecrawl or Keenable. Without one and without a web key, this setup
gets `ddgs`, which the wheel's dependencies install. It only searches and cannot open pages.

The owner sets `HERMES_DISABLE_LAZY_INSTALLS=1` for the gateway, so Hermes does not add
packages to its own environment while running. Install any client package the selected
backend needs into the Hermes environment first.

No search backend is pinned or qualified for the native profile, and nothing here reports
which one Hermes used. With each observation, record the `web` keys of `config.yaml` and
which backend keys `.env` sets, never their values. Web-only results can additionally be
presented from bounded same-run passages with a validated sources list; that is the separate
opt-in described in [native web evidence](native-web-evidence.md).

### Support limits

- **Clean-machine walkthrough.** On 2026-12-23 steps 1 to 7, `make-speech-receipt`, `prepare` and
  `finalize` were followed in new folders on a PC that already had Git, uv and its Python 3.11.
  It used LiveKit 1.13.4, before the move to 1.14.1. The source came from a local clone, the
  provider key was a placeholder and `codex login` was left out. Nobody has yet launched a
  preview from these steps, or followed them on a clean machine
  ([#295](https://github.com/sushiHex/hermes-realtime/issues/295)).
- **Machine.** 64-bit Windows only. No minimum Windows version, memory or processor has been
  measured. In that run the setup and one output took 2.8 GB, and uv's download cache 0.8 GB;
  each further output takes 0.6 GB. The example plan's speech runs on the CPU, but a PC without
  an NVIDIA GPU is untried, and there `vram_status` has no GPU to report.
- **Browser and sound.** The page needs a browser on the same PC, a microphone, and speakers
  or a headset. The automated browser tests use Chrome; no other browser is recorded.
- **Accounts.** The conversation needs a ChatGPT account signed in to the Codex CLI, and
  background work needs its own [model provider](#model-provider). Which ChatGPT plans offer
  the example's models is not recorded.
- **Moonshine tier.** The plan parser accepts `stt_tier` `base`, but the host supports
  only `tiny`, `small` and `medium`. Do not select `base`.
- **Managed GPU speech.** The example plan is CPU-only. The GPU worker environment,
  the scoped vram-mcp server and its operator profile are set up as
  [managed Kokoro](kokoro-mcp.md) describes; the operator profile's values are
  specific to one machine. The host Python needs the `kokoro-mcp` extra, and `prepare`
  does not detect its absence: it shows only when the host starts.

## Plan reference

The version 1 JSON plan binds the Hermes Realtime source revision/tree, wheel
and installed runtime RECORD, Hermes source revision/tree, profile directory,
model and speech settings, executable paths, and owned/protected ports. Native
plans also provide `native_status` with `command`, `sha256`, `state_dir`, and
`python_user_base` (a path or `null`). The status command hash and existing
state directory are checked before the native profile is staged. Lookup plans
set `native_status` to `null`. Native plans verify `model.default` and
`agent.reasoning_effort` against the declared background settings and require an
empty `agent.reasoning_overrides` mapping; they do not reimplement Hermes
provider-specific override resolution.

The native profile grants full MCP trust only to the reviewed, status-only server;
its exact tool include list excludes model loads and all other server actions.
`VRAM_MCP_AUDIT=0` avoids a separate tool audit payload; native run lifecycle and
this operator's bounded receipts remain available. Both profiles keep manual
consequential-effect approvals. Spoken source names are requested only when the
user asks for them; rich task results retain attribution.

DEV preparation reuses the scoped source/wheel/installed-byte and RECORD
comparator. Full source-archive qualification remains in release CI. Git and the existing
interpreter environment remain trusted DEV prerequisites.

The plan has these required top-level keys: `version`, `output`, `state_root`
(see [conversation state](#conversation-state)), `realtime`,
`hermes`, `profile_mode`, `native_status`, `speech_assets`, `ports`, `models`,
`speech`, `executables`, and `host_options`. The optional `readiness_policy` is
`kernel_listeners` by default, or explicitly `dev_owned_services`. `speech_assets` has `receipt`,
`moonshine_cache`, and `kokoro_cache` absolute paths. The receipt binds each
cached speech file by size and SHA-256, along with the Moonshine tier and Kokoro
model/voice asset identity. Verified assets are copied into the isolated profile
cache before preflight; Moonshine receives that staged cache through
`MOONSHINE_VOICE_CACHE`, and Kokoro uses its normal profile-local cache path.
Nested keys are strict too:

- `realtime`: `source`, `revision`, `tree`, `wheel`, `wheel_sha256`,
  `runtime_target`, `record_sha256`, `git_executable`.
- `hermes`: `source`, `revision`, `tree`, `python`, `profile_source`.
- `ports`: `api`, `companion`, `livekit`, `host`, `protected` (the first four
  are distinct owned ports; `protected` is a list); optionally, both or neither,
  `livekit_rtc_tcp` and `livekit_rtc_udp`.
- `models`: `foreground`, `foreground_effort`, `background`, `background_effort`.
- `speech`: `stt_provider`, `stt_tier`, `tts_provider`, `tts_voice`,
  `tts_threads`, `tts_chunk_chars`, `moonshine_version`, `kokoro_version`,
  `onnxruntime_version`; optionally `pronunciations`.
- `executables`: `codex`, `livekit`, `host_python`.
- `host_options`: `allow_unsandboxed_tasks`, `natural_work_tools`,
  `task_start_policy` (`confirm` or `automatic`), `conversation_profile`.

Source revisions/trees are full lowercase Git object IDs; SHA-256 values are
64 lowercase hex characters. Paths are absolute. Model, effort, voice, tier,
and version strings use the validated label format; the speech providers are
`moonshine` and `kokoro`. The plan contains no auth fields.

The optional `speech.pronunciations` object forwards explicit operator term-to-spoken-text
choices to Kokoro's existing pronunciation lexicon. Omission or an empty object keeps
the lexicon empty. It accepts at most 64 case-insensitively unique whole terms, each
1–64 characters, with spoken replacements of 1–128 characters; both must be trimmed
and contain no control characters. The host must support the option when entries are
provided. These substitutions affect synthesis only, leaving displayed text intact;
they do not infer abbreviation meanings or provide phoneme overrides. For example,
an operator can explicitly map `A P I` to `API` without expanding its meaning. Keep
such choices profile-specific; text projection alone does not qualify pronunciation.

### Reading one project

This is for tests only. Use only synthetic or public data that is approved to be sent to the
model provider, and no private projects: the model receives every line the worker reads.

Background work can answer questions about one project from a fixed copy of its committed
text. The three project tools serve the copy loaded at startup and open no files afterwards.
That says nothing about other enabled tools, which keep their own access. Build the copy and
review the printed `included` and `left_out` lists:

```powershell
& $previewPython scripts/project_snapshot.py build --repository "<absolute-top-folder>" --commit <full-commit-id> --name "<short-name>" --output "<absolute-new-file>"
```

Then set `project_snapshot` in the source profile's `plugins.entries.hermes-realtime.settings`
to `{"path": "<absolute-new-file>", "sha256": "<printed-sha256>"}`, with forward slashes in the
path. Staging adds the `hermes-realtime-project` toolset, and validation refuses the setting or
the toolset alone. It also refuses a copy that is missing or changed.

One job may use the project copy or the web, never both, so that project text cannot leave in a
web address. The job's first project or web call decides, even if that call fails, and it holds
until the job ends. A call of the other kind does not run: the worker is told what was not done,
and you can ask for that part as a separate job. `vram_status`, `this_pc_status` and the tool-list
helpers count as neither, and a call that cannot be tied to one running job gets neither. The voice model writes
each job's request, so a web job's request can still repeat something an earlier project job
answered.

The rule covers the tools Hermes offers. With a project copy, the plugin takes any tool that the
provider would run itself out of the request, so a job on an xAI route with `web.backend: xai`
has no web search. A provider or model that searches on its own, such as an OpenRouter model id
ending in `:online` or a search set in a provider's `extra_body`, cannot be seen, so do not use
one with a project copy.

The copy therefore needs `web_evidence` set to `true`, with its `presentation`
([native web evidence](native-web-evidence.md)), and `read_only_tools`, which staging sets.
Staging also sets `agent.stall_guards` and `agent.intent_ack_continuation` to `false`. With
either on, Hermes can tell a worker to go on after a short reply. Web evidence follows that, but
a project copy has not been tested with either one on. Preflight therefore refuses a project
copy with either agent setting on or missing, and one without web evidence. The categories of
these refusals are in the table [above](#prerequisites).

Symbolic links, submodules, files over 1 MiB and files that are not plain UTF-8 text (listed as
`binary`, including UTF-16 and Latin-1) are left out. So is a file, in any letter case, if:

- it or a folder it is in has the usual name of a login, key or state file, such as `.env`,
  `.netrc`, `.npmrc`, `auth.json`, `token.json`, `id_rsa`, `.ssh`, `.aws`, `*.pem`, `*.key` or
  `*.tfstate`, also as a copy such as `.env.local` or `server.key.bak`; or
- its path contains `secret`, `credential`, `service-account`, `.private.`, `password`, `passwd`,
  `private-key`, `api-key` or `access-token`, also with `_` or nothing for the hyphen, and the
  file has no ending or a data ending: `.json`, `.toml`, `.ini`, `.yml`, `.yaml`, `.csv`,
  `.txt`, `.xml`, `.properties`, `.conf`, `.cfg` or `.log`.

Anything else is copied, for example a script in a `secrets` folder, a secret inside an ordinary
file, or `.env.example`. Look for such files in `included` before you approve the copy.

Every result labels project text as untrusted data; the label is a warning to the model, not a
barrier. The worker reads that commit until you pin a new copy. If the copy is missing or changed
when a gateway starts, the plugin registers nothing and does not load. The `read_only_tools`
block is then missing too, so stop that gateway.

Nothing can be excluded when you build. To drop a file or get under a limit, commit a version
without it in your own clone and build from that commit.

A build is refused as a whole, with one word: more than 4,096 files, counting those that would be
left out, such as images (`file_count`); more than 32 MiB of files up to 1 MiB each, those listed
as `binary` included (`total_size`); a finished copy over 64 MiB (`snapshot_size`); a path with a
backslash, colon, control character or invalid UTF-8 (`path`); a folder inside a repository
(`not_top_folder`); an id that is not a commit (`commit`); a relative or missing folder, a
relative output, a short commit id or an unusable name (`arguments`); an output that exists or
cannot be written (`output_exists`, `output`); or git missing, slow or answering unexpectedly
(`git_unavailable`, `git_timeout`, `git_output`). A name is 1 to 64 ASCII letters, digits, dots,
underscores, hyphens and spaces, and starts with a letter or digit. `git_output` also means a
partial clone (`--filter`): use a full clone. `git_failed` means the folder is not a repository,
lacks that commit, or belongs to another account: `safe.directory` is ignored, so use your own
clone. Git LFS files are copied as their small pointer text. A refused build, or a copy refused
when a gateway starts, writes one `[project-snapshot-refused]` line to stderr with its `kind`.

Text a job reads stays in Hermes's session records, so deleting the copy does not delete it.
With a small context window, more than four full results at once also make Hermes write whole
results to its `cache/spillover` folder. The tool asks the model not to do that; nothing
enforces it.

### Reading this PC's basic numbers

To let background work answer questions such as "how much free disk space do I have", set
`this_pc_status` to `true` in the source profile's `plugins.entries.hermes-realtime.settings`. It
is off by default. **The numbers go to the model provider:** total and free space of each fixed
drive, total and free memory, how long Windows has been running and since when, and the local date
and time with its UTC offset. The `this_pc_status` tool takes no arguments and returns nothing
else: no files, programs, drive labels, or account, computer or network names. The same job may
also search the web, and nothing stops the model from putting a number in a search or an address.
Only drives that Windows classes as fixed are listed: never network drives, usually not USB sticks, but often
external hard disks. Recognized `subst` letters are left out, and a drive that cannot be read is listed as
`unreadable`. A drive that does not answer holds up the whole result until Hermes gives up on the
call. Sizes are in GB of 1024 MB, and in TB from 1024 GB up. As for every read tool, the guard
drops a path argument before the tool sees it, so such a call gets the same fixed result.
Memory is what Windows can use, a little less than is installed. With Fast Startup on, shutting
down does not set the running time back to zero, but a restart does, so the start time is that of
the last restart. Staging adds the `hermes-realtime-this-pc` toolset, and validation refuses the
setting or the toolset alone. If a gateway starts with a wrong value, without `read_only_tools` or
off Windows, the plugin does not load and writes one `[this-pc-status-refused]` line to stderr with
its `kind`. The `read_only_tools` block is then missing too, so stop that gateway.

## Commands

The commands use `$previewPython` from the [setup](#setup-order) and install nothing.
`<output>` is the plan's `output` and `<previous-output>` is the earlier run's.

```powershell
& $previewPython -I -B scripts/preview_cutover.py make-speech-receipt `
  --plan "<preview-root>\plan.json"
& $previewPython -I -B scripts/preview_cutover.py prepare --plan "<preview-root>\plan.json"
# Complete the staged profile and bind the launch. A first run needs nothing else.
# Optionally add: --previous "<previous-output>" to record that the earlier run stopped.
& $previewPython -I -B scripts/preview_cutover.py finalize `
  --prepared "<output>\prepared.private.json"
# Launch independently of the calling terminal or agent controller:
& $previewPython -I -B scripts/preview_cutover.py launch --active "<output>\active.private.json"
# Later, request graceful stop and wait for cleanup settlement:
& $previewPython -I -B scripts/preview_cutover.py stop --output "<output>"
```

Each command prints one `[voice-preview]` status line with a JSON `category`. A
refused `prepare` prints only a general `failure_category`; the specific one is in
`<output>\preparation-refused.private.json`. The refused output directory remains, so
use a new one, with a short name, for the next attempt. `launch` starts the owner, whose own
output goes to `owner.private.log` and `owner.stderr.private.log` in `<output>`; both are
private and are kept. The owner then writes `ready-receipt.private.json` when the preview is
ready and `result-receipt.private.json` when it has stopped, both in `<output>`. If it refuses
before it starts anything, as for [a port it cannot have](#livekit-and-ports), it writes
neither: the reason is the `failure_category` in the last line of `owner.private.log`, and
`failure_kind: TimeoutExpired` there means that a check took too long, as on a busy PC. Such a
start uses up nothing: run the same `launch` again once the reason is gone. It keeps the earlier
logs as `owner.refused-1.private.log` and `owner.stderr.refused-1.private.log`, then `-2`, up to
nine. `earlier_start_log_open` means the earlier start hasn't ended yet, or another program has
its log open; `output_exists` means this output already had a run. Open
`http://127.0.0.1:<ports.host>/` in a local browser once the ready receipt exists. The owner
waits about 15 minutes for the gateway and two more for the host. If either is not ready by
then, it stops everything and puts the reason in the result receipt as `failure_category`.
If Windows Firewall asks about LiveKit, choose **Cancel**
([why](local-livekit.md#start-the-local-server)); 1.14.1 is still to be tested that way (#702).
The [acceptance procedure](native-preview-acceptance.md) lists what to observe and record
from there.

### Detect and recover a stopped preview

A ready receipt records startup; it does not establish that the owner is still
running after a reboot. Check availability without starting or stopping anything:

```powershell
& $previewPython -I -B scripts/preview_recovery.py status --output "<previous-output>"
```

`owner_absent` detects a missing owner. Exit 0 and `ready: true` require a live
owner, the supervisor's ready receipt, all three service roles in its current
process tree, the host's bound readiness receipt, and credential-free host HTTP
readiness. Strict plans verify all four listener process owners against their
roles, with API and companion listeners owned by the same gateway process.
DEV plans require bounded loopback TCP connections to API, companion and LiveKit
and report `listener_ownership: unavailable`. If any of those endpoints is
unreachable, DEV returns `recovery_endpoint_not_accepting`.

The ready receipt follows the supervisor's authenticated, role-bound gateway
health check at startup. Status probes current availability without sending
credentials. Terminal or stop markers take precedence and are checked again
after the probes. Invalid bindings or unavailable observations fail with exit 1
and a bounded `refused` category. Use the browser for conversation acceptance.

For a stopped owner, recover with one command and a fresh output destination:

```powershell
& $previewPython -I -B scripts/preview_recovery.py restart `
  --previous "<previous-output>" --output "<new-output>"
```

This reuses the previous hash-bound plan, changes only `output`, preserves its
`state_root`, and runs the maintained previous-stop verifier, `prepare`, `finalize`
and `launch`. Source, wheel, installed runtime, credentials and speech assets must
still satisfy the original plan; this command does not upgrade a preview. It does
not stop a running owner or kill any process. It accepts only a clean stopped run
or a proven abandoned run with an empty or absent task journal. A reused/live PID,
foreign listener, held lock, uncertain task, failed cleanup receipt or drifted
input refuses recovery. Never edit a receipt or clear a task journal to pass.

Success returns `ready: true` after the new supervisor authenticates gateway
health against its role, writes its readiness receipt, and passes the same
availability checks used by `status`. A terminal receipt or a 180-second
readiness bound returns failure. After a readiness timeout, the newly launched
owner may still be running. Inspect its receipts before retrying. The plan's ports are reused
too: if Windows has since reserved one, the new owner refuses and writes no receipt, so this
command fails only at that bound, and the reason is in the new `owner.private.log`.
Failures print the fixed operator action
`inspect_previous_and_new_receipts`; consult the private preparation/result receipts
and use the existing `stop` command for any new owner still running. Failed
preparation leaves the destination for inspection; choose a new destination for a
later attempt. Recovery never copies, deletes, adopts or resets saved state; the launch it
makes settles the archive claim like any other start
([the shared Hermes home](#the-hermes-home-every-copy-shares)).

Synthetic tests exercise recorded abandoned-run recovery through the actual
preparation and finalization functions, with process observations, preflight and
launch replaced. They prove refusal and byte preservation, not a real reboot,
provider readiness, microphone acceptance or GPU recovery.

### A host that ends itself

A host that can no longer work ends itself with status 75 after saving the conversation
(the `[host-fatal-exit]` line in the
[diagnostic notes](desktop-mvp-diagnostic.md)). The owner replaces it in place: same run
directory, same gateway, same LiveKit server, same address. It first ends what that host
left running, by process ID and only inside its own Job, and waits for the host's port
and its two locks to be free. The new host then settles the same run record, so on the
next connection the user hears once that a task was stopped. Open the preview address
again.

Each replacement prints one `[voice-preview]` line with category `host_restart`, an
`outcome` (`restarted`, `refused` or `budget_spent`), the count of `restarts` so far and
the number `remaining`. One owner run replaces the host at most three times; the count is
not refilled by time. When it is spent the run ends as `refused` with
`failure_category` `host_restart_budget_spent`. A replacement that cannot be made safely
ends the run too: `host_restart_survivors`, `host_restart_port_held`,
`host_restart_store_held`, `host_restart_record_held`, `host_restart_tree_unbounded` or
`host_restart_process_unobservable` (a leftover process that could not be observed is not
known to be gone), or
the category of whatever
stopped the new host from becoming ready. `result-receipt.private.json` records
`host_restarts`. A host that exits with any other status, and any exit of the gateway or
the LiveKit server, ends the run as before (`owned_child_exited`).

### Conversation state

The saved conversation lives in the plan's `state_root`, not in a run directory. It
holds the voice tail (`voice-tail-v1.json`), its forget record
(`voice-tail-v1.deletes.json`) and their lock file. Every run whose plan names the
same `state_root` continues the same conversation; nothing is copied between runs,
and nothing in a run directory is needed to restore it. An absent or empty
`state_root` is a first run.

The host takes the store's lock when it opens the tail and holds it until it closes.
Windows releases the lock when the process ends, however it ends, so the next run
acquires the store after a clean stop, a `refused` stop receipt or a crash alike. A
second host on a held store fails to start. `serve` also probes the lock before it
owns anything and refuses with `state_root_held`; that probe is a courtesy, and the
host's own lock is what keeps two hosts off one conversation. The next host removes
any temporary a killed writer left in the store.

`state_root` is an absolute path on a local fixed disk. A UNC or device path, a
path equal to, inside or around the plan's `output`, and a volume that is not a
fixed disk (`state_root_not_local`) are refused. Two things cannot be detected and
are the operator's to avoid:

- **Two state roots are two conversations.** Use one `state_root` in every plan.
  Copying or restoring the directory by hand forks or rolls back the conversation.
- **Do not put it in a synced folder** (a cloud-drive client, a backup agent that
  replaces files). The lock and the atomic replace are not dependable there.

The Hermes run record (`hermes-runs-v1.json`) stays in each run's own `state/`. A
task never outlives the run that started it, so no later run has one to settle.

#### The Hermes home every copy shares

The gateway of every copy is served from one Hermes home, `<state_root>/hermes-home`.
Updating the preview changes the copy, not that home. It holds:

- what Hermes wrote: its session database with the archived voice conversation and the
  background task sessions, the companion's record of which voice rows are stored, memory,
  the skills a review learned with their usage records, run status, caches and logs;
- the inputs of the copy that started last: `config.yaml`, `.env`, `SOUL.md`, `hooks` and
  `plugins`. Each start replaces them, and removes one the copy no longer has. A start that
  is interrupted there is completed by the next. `.env` is a credential, so protect
  `state_root` like a run directory.

Each start also removes Hermes's `auth.json`. Hermes notes there which keys it gave up on,
and a key the copy supplies is meant to be tried again.

The copy's own skills stay in the copy. Its staged config names that folder first in
`skills.external_dirs`, before any the source profile named. A voice review can read those
skills and cannot change them, and a skill the next copy drops is gone. A review cannot
learn a skill under a name a copy already supplies. If a copy brings a name Hermes had
already learned, both stay and Hermes refuses to load that name until one is renamed.
What is proved to be refused is a review's own edits, not a change by anything else. Hermes's
bookkeeping files in a supplied skills folder (`.bundled_manifest`, `.curator_suppressed`)
are ignored now: Hermes reads only those in its own skills folder.

`serve` locks the home (`hermes-home.lock`) before it uses up the run directory, and
refuses with `archive_home_held` while another run has it. The owner and its gateway both
hold the lock, and Windows gives it back when both have ended, however they end, so no start
changes the inputs under a gateway that is still running. The MCP servers Hermes starts do not
hold it; of the home they only have a log file open. `archive_home_directory`,
`archive_home_lock_file` and `archive_home_input` mean that the home, its lock file or an
installed input is a link or not what it should be; nothing was followed or removed.

The saved conversation remembers which rows an archive holds. At each start, one
`[voice-preview]` line with category `archive_claim` says how that memory compares with the
home. Voice starts whatever it says.

| `state` | Meaning | Archiving |
| --- | --- | --- |
| `no_claim` | No row is claimed | Works |
| `held` | The home has stored rows of this conversation | Continues after them |
| `pending` | The last run ended while a row was being stored | The companion settles it |
| `released` | The home is shown to hold nothing of it; the claim was dropped | Starts again, with a gap |
| `store_missing`, `rows_without_record` | A database without its companion record | Refused |
| `store_ambiguous`, `store_unreadable` | More than one companion store, or one nobody can read | Refused |
| `quarantined`, `deleted` | The companion stopped or deleted this conversation | Refused |
| `delete_pending` | A delete is still to be carried out | The host carries it out |
| `tail_held`, `tail_unreadable`, `tail_unwritable` | The saved conversation could not be settled | As it was |

Only `released` changes anything. The claimed rows become a recorded gap in the archive. The
rows not yet archived are kept, except that answers waiting before the first user row join the
gap. This happens once when a preview made by an earlier version is updated: rows archived
only in that copy's own home are not carried over. They stay in that copy, and the gap says
they are missing here. Memory and skills learned in that copy stay behind with them.

Limits:

- **Deleting a conversation reaches this home only.** The folders of earlier copies keep
  what they archived. Remove those folders to remove it. Deleting from an older build that
  uses its own home reaches only that home, and this one keeps its rows.
- **A delete can stay pending.** After a released claim, a delete is not reported complete
  before the companion settles it, because an earlier copy may hold the rows. The saved
  conversation cannot tell that from one that lost its first row before anything was sent, as
  when too many rows were waiting, so a delete of that one waits for the companion too, and
  stays pending if the companion never held the conversation. Until such a delete completes,
  the page keeps showing `pending`, and it uses one of the 64 places for pending deletes. It
  does not hold up archiving of the next conversation.
- **One conversation holds at most 4,096 archived rows** (#712). A home that lasts can
  reach that; archiving of the conversation then stops.
- **A Hermes update that adds a column to its message table** changes how stored rows are
  recognised, and the conversation is quarantined (#712).
- **Learned skills age.** After a week Hermes's own housekeeping may archive a learned skill
  that was not used for 90 days. It does not delete it.
- **Do not use this home with Hermes directly.** That is excluded, not detected: Hermes run
  by hand does not ask for the lock. The tools a voice background job is allowed cannot
  create a scheduled job, a board task or a delegation. Hermes would run one that something
  else put there.

#### Adopting a conversation saved by an earlier version

Earlier versions kept the tail in each run directory. To carry one stopped run's
conversation into an empty `state_root`, once:

```powershell
& $previewPython -I -B scripts/preview_cutover.py adopt-state `
  --plan "<preview-root>\plan.json" --source "<previous-output>"
```

It reads `state\voice-tail-v1.json` and, when present, its forget record from the
source run, and never modifies that run. It refuses when either host lock of the
source is held (`adopt_source_held`), when the store's lock is held
(`state_root_held`), and when the store already holds anything other than this same
adoption (`state_root_not_empty`). Under the store's lock it writes a marker
(`adoption.private.json`), then the forget record, then the tail, each through a
temporary file, `fsync` and an atomic replace. It then checks both hashes and that the
source did not change, and removes the marker. Its status line reports only
`state_adopted`, `already_adopted` and `deletes_carried` (whether a forget record was
carried). It prints no digest and no size of the conversation.

While the marker is there the store belongs to the adoption: `serve` refuses with
`state_root_incomplete`, and running `adopt-state` again completes it, from the same
source or another. Nothing is inferred from which records exist. A host killed
between writing its forget record and its tail, even on a first run before any tail
exists, leaves a store the next host opens and completes; no command is needed.

| Killed | Left in the store | Next step |
| --- | --- | --- |
| Before the marker | Nothing but the lock file, or an unfinished temporary | Run it again |
| After the marker, at any later point | The marker, and whatever was written so far | Run it again; it completes and removes the marker |
| After the marker is removed | The adopted conversation | Nothing. Running it again reports `already_adopted` |

The source run keeps its copy. Do not adopt it into a second `state_root`.

Adopt before the first launch on a new `state_root`. Once a host has started there
the store is no longer empty, and adoption refuses. `finalize --previous` guards
this for the run it is given: when that run still holds a tail in its own `state/`
and the store has none, it refuses with `previous_conversation_not_adopted`.

### Previous-run evidence

`prepare` and its `preflight` are offline. `finalize` completes the staged profile
and binds the launch. `--previous <run directory>` is optional and carries no
conversation: it only records in the handoff that the named run was verified
stopped. Without it the handoff says `no_previous_handoff`. With it, `finalize`
refuses unless the prior
run has a settled stop receipt, no owned survivors/listeners, and an empty task
journal. A prior run whose owner died before writing any receipt is accepted as
`abandoned_stop_verified` only when every recorded PID, including the supervisor's,
is dead, no port of its hash-bound plan or the new plan is listening, neither host
lock file is held, and its task journal is empty or absent. The host writes that
journal before its first Hermes dispatch, so absence means nothing was submitted.
A receipt that is present but not a settled regular file is refused as before, and
one that appears during the checks is refused as `previous_receipt_appeared`. An
abandoned run pairs readiness policy as a clean stop does: a prior run whose plan
selected `dev_owned_services` is refused as `previous_readiness_policy` unless the
new plan selects it too. `finalize` only reads the prior run. A run that cannot
pass these checks does not strand the conversation: finalize without `--previous`.

A recorded process counts as dead only when Windows reports that no process has its
identifier, or its handle is signaled. One that cannot be opened or observed, for
example a reused identifier now owned by a process the operator account may not
open, is refused as `previous_process_unobservable`, and one still running as
`previous_process_alive`. Process start times are not recorded.

The handoff reports `previous_stop.state_temporaries`: how many temporaries a
killed host writer left beside the host records in the prior run's `state/`. It is a
count only; the files are not read, copied or removed. They can hold task request
text, and in a run of an earlier version conversation text, until that directory is
deleted.

`launch` probes the bound host interpreter and starts its verified base Python
with CPython's standard virtual-environment launcher variable. This preserves
the same virtual environment without the Windows venv redirector's extra Job.
It uses the existing windowless Windows Job breakaway flags, NUL input and
exclusive private output files. It reports
only `launch_requested`, not readiness; wait for the owner's readiness receipt.
The actual `serve` process refuses inherited Job membership before creating its
own containment. It also verifies its actual executable image and virtual
environment against the plan-bound interpreter, consuming the launch identity
before service children start. There is no attached-launch fallback when Windows refuses
breakaway or membership cannot be determined. `serve` checks the prepared bindings
again, owns the gateway, LiveKit,
and host children, and reports readiness only after their checks pass. Stop
through the command so the owner can settle children and write its receipt; do
not edit private receipts to advance a run. The owner first ends the trees of its
three children and then everything else in its Job, such as a process that outlived
the host. The receipt counts the latter as `ended_through_job`. If something is
still left, the stop is `refused`, and `owned_survivor_states` says how many there
were of each kind and state. Ordinary `Start-Process` is not the
persistent launch path. Console hiding alone does not establish lifetime
independence; the windowless flags and actual owner membership check serve
different purposes. See Microsoft's [Job Objects contract](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects).

On Windows, the preview owner preserves `PROGRAMFILES` as an OS runtime path in
its reduced child environment. NVIDIA capacity queries require it on the
observed host; this does not copy provider credentials. Use the maintained
`launch` command, which resolves the active receipt path and supplies the verified
owner-runtime binding; direct `serve` without that binding refuses.


## DEV service readiness

The source-bound plan can explicitly select `readiness_policy: dev_owned_services`
for a trusted local development account. This checks authenticated gateway health
against the owned gateway process tree and containment, then checks the exact host
readiness receipt against its owned process tree and containment and requires HTTP
readiness. Host startup already completes its authenticated LiveKit verifier room
connection before writing that receipt. The owned LiveKit process must stay alive.
Actual conversation media connects later when the browser session starts.

This DEV policy uses bounded loopback TCP availability checks for planned ports
before startup, during readiness, and after owned cleanup. It cannot establish
complete listener ownership or exclude every competing listener. Readiness and
stop receipts therefore report `listener_ownership: unavailable`;
`remaining_owned_listeners` and `protected_listeners_unchanged` are `null`.
Separate `remaining_accepting_endpoints` and `protected_endpoints_unchanged` fields
report TCP availability only. Protected-endpoint comparison is optional metadata;
when unavailable it is `null` and establishes neither personal-service identity
nor continuity. It does not authorize cleanup of another process.
Process containment, source/runtime/profile binding,
cooperative stop and saved-state preservation still apply.

A DEV stop receipt can finalize another explicitly selected DEV preview after
owned processes and accepting endpoints are gone. It cannot finalize a strict
preview or satisfy release qualification. Existing plans retain strict kernel
listener checks, and generic qualification/release code remains strict.
