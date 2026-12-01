import ast
import base64
import os
import shutil
import subprocess
from pathlib import Path
from runpy import run_path

import pytest


def _release_workflow() -> str:
    return (
        Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release-gates.yml"
    ).read_text(encoding="utf-8")


def test_job_budgets_leave_room_for_the_hermetic_release_tail_only() -> None:
    budgets: dict[str, int] = {}
    job: str | None = None
    for line in _release_workflow().splitlines():
        if line.startswith("  ") and not line.startswith("   ") and line.endswith(":"):
            job = line.strip().removesuffix(":")
        if line.startswith("    timeout-minutes:"):
            assert job is not None and job not in budgets
            budgets[job] = int(line.partition(":")[2])
    assert budgets == {
        "packaged-capture": 30,
        "candidate-wheel": 20,
        "linux-null-capture": 20,
        "release-candidate": 60,
        "native-livekit": 30,
    }


def _logical_requirements(path: Path) -> list[str]:
    logical: list[str] = []
    current = ""
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        current += line.removesuffix("\\").strip()
        if not line.endswith("\\"):
            logical.append(current)
            current = ""
    assert not current
    return logical


def _gate_test_commands(source: str) -> list[tuple[str, set[str]]]:
    commands: list[tuple[str, set[str]]] = []
    for node in ast.walk(ast.parse(source)):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("run", "run_native_stage", "run_default_suite")
        ):
            continue
        literal_args = {
            argument.value
            for argument in node.args
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str)
        }
        if "pytest" in literal_args:
            kind = "pytest"
        elif "vitest" in literal_args or (
            len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "NPM"
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "test"
        ):
            kind = "vitest"
        else:
            continue
        timing_splats = {
            argument.value.id
            for argument in node.args
            if isinstance(argument, ast.Starred) and isinstance(argument.value, ast.Name)
        }
        commands.append((kind, timing_splats))
    return commands


def test_cuda_worker_installation_is_hash_closed() -> None:
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts" / "setup-kokoro-cuda-worker.sh").read_text(encoding="utf-8")
    requirements = (
        root / "requirements" / "kokoro-cuda-worker-win-py311.txt",
        root / "requirements" / "kokoro-onnx-package-win-py311.txt",
    )

    assert script.count("--require-hashes") == 2
    for path in requirements:
        assert path.is_file()
        entries = _logical_requirements(path)
        assert entries
        assert all("--hash=sha256:" in entry for entry in entries)


def test_native_release_gate_rejects_short_hmac_key_warnings() -> None:
    script = (Path(__file__).resolve().parents[1] / "scripts" / "release_gate.py").read_text(
        encoding="utf-8"
    )

    assert '"error::jwt.warnings.InsecureKeyLengthWarning"' in script


def test_browser_bundle_legal_notices_are_release_gated() -> None:
    root = Path(__file__).resolve().parents[1]
    build_script = (root / "web" / "build.mjs").read_text(encoding="utf-8")
    release_gate = (root / "scripts" / "release_gate.py").read_text(encoding="utf-8")

    assert 'legalComments: "external"' in build_script
    assert "metafile: true" in build_script
    assert '"package-lock.json"' in build_script
    assert '"assets/app.js.LEGAL.txt"' in build_script
    assert '"hermes_realtime/client/static/assets/app.js.LEGAL.txt"' in release_gate


def test_linux_candidate_wheel_requires_browser_build_and_committed_asset_parity() -> None:
    workflow = _release_workflow()
    wheel = workflow.split("  candidate-wheel:\n", maxsplit=1)[1].split(
        "  linux-null-capture:\n",
        maxsplit=1,
    )[0]

    assert 'node-version: "22.22.2"' in wheel
    assert "npm ci --ignore-scripts" in wheel
    assert "npm test -- --reporter=verbose --slowTestThreshold=100" in wheel
    assert "npm run build" in wheel
    parity = (
        "git diff --exit-code -- src/hermes_realtime/client/static "
        "src/hermes_realtime/evidence/disclosure_manifest_v1.json"
    )
    validation = "validate_disclosure_manifest(Path('src'))"
    assert parity in wheel
    assert "from scripts.release_gate import validate_disclosure_manifest" in wheel
    assert wheel.index("npm run build") < wheel.index(parity) < wheel.index(validation)
    assert wheel.index('python-version: "3.11"') < wheel.index(validation)
    assert wheel.index(validation) < wheel.index("uv build --wheel")


def test_native_release_gate_runs_the_synthetic_full_host_audio_tracer() -> None:
    script = (Path(__file__).resolve().parents[1] / "scripts" / "release_gate.py").read_text(
        encoding="utf-8"
    )
    livekit_block = script.split("def check_livekit(", maxsplit=1)[1].split(
        "def run_script_mypy(", maxsplit=1
    )[0]
    selection = script.split("NATIVE_STAGE_TESTS = (", maxsplit=1)[1].split("\n)\n", maxsplit=1)[0]

    assert livekit_block.count("*NATIVE_STAGE_TESTS,") == 1
    assert (
        selection.count('"tests/integration/test_qualification_full_host_synthetic_audio.py"')
        == 1
    )


def test_browser_owned_livekit_verifies_the_listener_process_id() -> None:
    source = (
        Path(__file__).resolve().parent / "integration" / "test_browser_self_acceptance.py"
    ).read_text(encoding="utf-8")

    assert "def _livekit_listener_pid() -> int:" in source
    assert "_livekit_listener_pid() != process.pid" in source


def test_release_gate_delegates_to_one_materialized_candidate_path() -> None:
    script = (Path(__file__).resolve().parents[1] / "scripts" / "release_gate.py").read_text(
        encoding="utf-8"
    )

    assert "def gate_materialized_candidate(" in script
    legacy_gate = script.split("def gate(\n", maxsplit=1)[1].split(
        "\ndef expect_failure", maxsplit=1
    )[0]
    assert legacy_gate.count("gate_materialized_candidate(") == 1


def test_release_gate_runs_real_speech_presence_calibration_extra() -> None:
    script = (Path(__file__).resolve().parents[1] / "scripts" / "release_gate.py").read_text(
        encoding="utf-8"
    )

    assert '"speech-verification"' in script
    assert '"tests/providers/test_speech_presence.py"' in script
    assert 'speech_verification_env["HERMES_RELEASE_SPEECH_VERIFICATION"] = "1"' in script


def test_materialized_gate_runs_static_checks_before_the_first_test_suite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    release_gate = run_path(str(root / "scripts" / "release_gate.py"))
    gate = release_gate["gate_materialized_candidate"]
    environment = {"BASE": "retained"}
    calls: list[tuple[tuple[str, ...], Path, dict[str, str]]] = []

    class ReachedTests(Exception):
        pass

    def observe_run(*command: str, cwd: Path, env: dict[str, str]) -> None:
        calls.append((command, cwd, dict(env)))
        if "pytest" in command:
            raise ReachedTests

    namespace = gate.__globals__
    monkeypatch.setitem(namespace, "clean_environment", lambda: environment)
    monkeypatch.setitem(namespace, "reject_ambient_paths", lambda _root: None)
    monkeypatch.setitem(namespace, "scan_for_secrets", lambda _root: None)
    monkeypatch.setitem(namespace, "snapshot_packaged_static", lambda *_args: None)
    monkeypatch.setitem(namespace, "run", observe_run)
    with pytest.raises(ReachedTests):
        gate(root, livekit=False)

    commands = [command for command, _, _ in calls]
    ruff = ("uv", "run", "--frozen", "--group", "dev", "ruff", "check", ".")
    runtime_mypy = ("uv", "run", "--frozen", "--group", "dev", "mypy", "src")
    assert commands.count(ruff) == commands.count(runtime_mypy) == 1
    script_indices = [
        index for index, command in enumerate(commands) if "--follow-imports=skip" in command
    ]
    assert len(script_indices) == 1
    first_suite = len(commands) - 1
    assert commands.index(ruff) < commands.index(runtime_mypy) < script_indices[0] < first_suite
    for command in (ruff, runtime_mypy):
        _, cwd, env = calls[commands.index(command)]
        assert cwd == root and env == environment
    _, cwd, env = calls[script_indices[0]]
    assert cwd == root
    assert env == environment | {
        "MYPYPATH": os.pathsep.join((str(root / "src"), str(root / "scripts")))
    }


def test_every_gate_suite_records_per_test_durations() -> None:
    # Issue #13: timeout diagnostics are not a consistent source of comparable
    # healthy-run timing; some restate only the configured authority, others
    # also report elapsed failure duration. The durations of runs that *passed*
    # are the baseline a recurrence is measured against, so they are captured
    # on every run rather than switched on after a third failure.
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts" / "release_gate.py").read_text(encoding="utf-8")
    release_gate = run_path(str(root / "scripts" / "release_gate.py"))

    # Uncapped with an explicit floor. A slowest-N tail ranks raw phase
    # duration and can drop a shorter phase that sits behind a narrower internal
    # bound; retaining every phase above the floor is what keeps a recurrence
    # comparable with healthy runs.
    assert release_gate["PYTEST_DURATIONS"] == ("--durations=0", "--durations-min=0.005")
    assert release_gate["VITEST_DURATIONS"] == (
        "--",
        "--reporter=verbose",
        "--slowTestThreshold=100",
    )

    commands = _gate_test_commands(script)

    # Pin the current suite inventory and timing authority together. A new test
    # command therefore requires an explicit policy-test update, and a command
    # without the appropriate shared timing arguments fails independently.
    assert len(commands) == 4
    assert sum(kind == "pytest" for kind, _ in commands) == 3
    assert sum(kind == "vitest" for kind, _ in commands) == 1
    assert all(
        ("PYTEST_DURATIONS" if kind == "pytest" else "VITEST_DURATIONS") in splats
        for kind, splats in commands
    )


def test_gate_timing_inventory_recognizes_direct_vitest_launchers() -> None:
    commands = _gate_test_commands(
        'run("npx", "vitest", "run")\nrun("uv", "run", "pytest", "-q")\nrun(NPM, "test")\n'
    )

    assert [kind for kind, _ in commands] == ["vitest", "pytest", "vitest"]


def test_release_workflow_uses_reviewed_node24_action_pins() -> None:
    workflow = _release_workflow()
    node24_pins = (
        "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",  # v7.0.1
        "actions/setup-python@5fda3b95a4ea91299a34e894583c3862153e4b97",  # v7.0.0
        "actions/setup-node@820762786026740c76f36085b0efc47a31fe5020",  # v7.0.0
        "astral-sh/setup-uv@bec219d24cd3e171d82865faccec33120bb574f4",  # v10.1.0
    )

    expected_uses = (5, 5, 3, 4)
    for pin, expected_count in zip(node24_pins, expected_uses, strict=True):
        assert workflow.count(f"uses: {pin}") == expected_count
    # v6.1.0, node24. The only uses of actions/cache; see
    # tests/test_release_workflow_livekit_cache.py for what they may carry.
    cache = "55cc8345863c7cc4c66a329aec7e433d2d1c52a9"
    assert workflow.count(f"uses: actions/cache@{cache}") == 2
    assert workflow.count("actions/cache") == 2
    assert workflow.count("prune-cache: true") == 4
    assert workflow.count('version: "0.11.28"') == 4

    setup_uv = "      - uses: astral-sh/setup-uv@bec219d24cd3e171d82865faccec33120bb574f4\n"
    hermetic_setup_uv = setup_uv + (
        "        with:\n"
        '          version: "0.11.28"\n'
        "          enable-cache: true\n"
        "          prune-cache: true\n"
    )
    native_setup_uv = hermetic_setup_uv + "          save-cache: false\n"
    hermetic_job = workflow.split("  release-candidate:", maxsplit=1)[1].split(
        "  native-livekit:", maxsplit=1
    )[0]
    native_job = workflow.split("  native-livekit:", maxsplit=1)[1]
    assert hermetic_job.count(hermetic_setup_uv) == 1
    assert "save-cache: false" not in hermetic_job
    assert native_job.count(native_setup_uv) == 1
    assert native_job.count("save-cache: false") == 1


def test_windows_release_jobs_provision_owner_only_temp_roots() -> None:
    workflow = _release_workflow()
    windows_jobs = (
        workflow.split("  release-candidate:", maxsplit=1)[1].split(
            "  native-livekit:", maxsplit=1
        )[0],
        workflow.split("  native-livekit:", maxsplit=1)[1],
    )

    for job, ntfs_required in zip(windows_jobs, (True, False), strict=True):
        provision_marker = "      - name: Provision owner-only Windows test temp"
        cleanup_marker = "      - name: Remove owner-only Windows test temp"
        assert job.count(provision_marker) == 1
        assert job.count(cleanup_marker) == 1

        provision = job.split(provision_marker, maxsplit=1)[1].split("\n      - name:", maxsplit=1)[
            0
        ]
        assert (
            '$scratchRoot = [IO.Path]::GetPathRoot($env:SystemRoot)' in provision
        ) is ntfs_required
        assert ("$env:RUNNER_TEMP" in provision) is not ntfs_required
        if ntfs_required:
            assert "Get-Volume -FilePath $scratchProbe -ErrorAction Stop" in provision
            assert "$scratchVolumes.Count -ne 1" in provision
            assert "$scratchVolumes[0].FileSystem -cne 'NTFS'" in provision
            assert provision.index("$scratchVolumes") < provision.index('"TEMP=$testTemp"')
        assert "[Security.Principal.WindowsPrincipal]" in provision
        assert "[Security.Principal.WindowsBuiltInRole]::Administrator" in provision
        assert "$authoritySid = 'S-1-5-32-544'" in provision
        assert "icacls.exe" in provision
        assert "/inheritance:r" in provision
        assert "/setowner" in provision
        assert "/grant:r" in provision
        assert '"*${authoritySid}:(OI)(CI)F"' in provision
        assert '"*${authoritySid}"' in provision
        assert '$probe = Join-Path $testTemp "owner-inheritance-probe"' in provision
        assert "_path_grants_only_owner" in provision
        assert "$testTemp $probe" in provision
        assert "Remove-Item -LiteralPath $probe" in provision
        assert provision.index("/inheritance:r") < provision.index("/grant:r")
        assert provision.index("/grant:r") < provision.index("/setowner")
        assert provision.index("/setowner") < provision.index(
            "New-Item -ItemType Directory -Path $probe"
        )
        assert provision.index("New-Item -ItemType Directory -Path $probe") < provision.index(
            "_path_grants_only_owner"
        )
        assert '"TEMP=$testTemp"' in provision
        assert '"TMP=$testTemp"' in provision
        assert "HERMES_OWNER_ONLY_TEST_TEMP" not in provision

        cleanup = job.split(cleanup_marker, maxsplit=1)[1].split("\n      - name:", maxsplit=1)[0]
        assert "if: always()" in cleanup
        if ntfs_required:
            assert '$scratchRoot = [IO.Path]::GetPathRoot($env:SystemRoot)' in cleanup
            assert "storage scratch target differs" in cleanup
            assert cleanup.index("storage scratch target differs") < cleanup.index("Remove-Item")
        else:
            assert (
                '$testTemp = Join-Path $env:RUNNER_TEMP '
                '"hermes-realtime-owner-only-$env:GITHUB_JOB"'
            ) in cleanup
        assert "Remove-Item -LiteralPath $testTemp" in cleanup
        assert "HERMES_OWNER_ONLY_TEST_TEMP" not in cleanup


def test_windows_release_jobs_run_the_candidate_e2e_fast_track() -> None:
    workflow = _release_workflow()
    hermetic_job = workflow.split("  release-candidate:", maxsplit=1)[1].split(
        "  native-livekit:", maxsplit=1
    )[0]
    native_job = workflow.split("  native-livekit:", maxsplit=1)[1]

    assert hermetic_job.count("python scripts/candidate_e2e_fast_track.py") == 1
    assert native_job.count("python scripts/candidate_e2e_fast_track.py") == 1
    assert "--candidate $env:GITHUB_WORKSPACE" in hermetic_job
    assert "--candidate $env:GITHUB_WORKSPACE" in native_job
    assert "--require-livekit" in native_job
    # The hermetic job is the one that runs the default suite, browser build and
    # packaging; the native job stops after the stage that needs the native server.
    assert native_job.count("--require-livekit --native-only") == 1
    assert "--native-only" not in hermetic_job
    assert "--require-livekit" not in hermetic_job
    assert "--livekit-executable $env:LIVEKIT_SERVER" in native_job
    assert "--livekit-executable-sha256 $env:LIVEKIT_SERVER_SHA256" in native_job
    assert "--livekit-pid $process.Id" in native_job
    assert "python scripts/release_gate.py" not in hermetic_job
    assert "python scripts/release_gate.py" not in native_job


def test_native_livekit_process_lifetime_covers_release_gate() -> None:
    workflow = _release_workflow()
    native_job = workflow.split("  native-livekit:", maxsplit=1)[1]
    marker = "      - name: Run native LiveKit integration gate"
    assert native_job.count(marker) == 1
    gate_step = native_job.split(marker, maxsplit=1)[1].split("\n      - name:", maxsplit=1)[0]

    process_assignment = "$process = Start-Process"
    cleanup = "Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue"
    assert gate_step.count(process_assignment) == 1
    assert "-PassThru" in gate_step.split(process_assignment, maxsplit=1)[1].splitlines()[0]
    assert "$env:LIVEKIT_API_KEY = 'dev' + 'key'" in gate_step
    assert "$env:LIVEKIT_API_SECRET = 'local' + '-' + ('x' * 32)" in gate_step
    assert '$env:LIVEKIT_KEYS = "${env:LIVEKIT_API_KEY}: ${env:LIVEKIT_API_SECRET}`n"' in gate_step

    start_index = gate_step.index("Start-Process")
    try_index = gate_step.index("try {")
    readiness_index = gate_step.index("http://127.0.0.1:7880/")
    gate_index = gate_step.index("scripts/candidate_e2e_fast_track.py")
    finally_index = gate_step.index("} finally {")
    stop_index = gate_step.index("Stop-Process")

    assert start_index < try_index < readiness_index < gate_index < finally_index < stop_index
    try_body, finally_body = gate_step.split("} finally {", maxsplit=1)
    assert "scripts/candidate_e2e_fast_track.py" in try_body
    assert try_body.count("try {") >= 2
    assert "catch {}" in try_body
    assert "Start-Sleep -Seconds 1" in try_body
    assert try_body.count("if ($LASTEXITCODE -ne 0)") == 1
    assert 'throw "Native release gate failed with exit code $LASTEXITCODE"' in try_body
    assert "Stop-Process" not in try_body
    assert finally_body.count("Stop-Process") == 1
    assert cleanup in finally_body


def test_native_job_runs_browser_self_acceptance_with_fresh_owned_livekit() -> None:
    workflow = _release_workflow()
    native_job = workflow.split("  native-livekit:", maxsplit=1)[1]
    native_marker = "      - name: Run native LiveKit integration gate"
    browser_marker = "      - name: Run real-browser self-acceptance gate"
    cleanup_marker = "      - name: Remove owner-only Windows test temp"

    assert native_job.count(browser_marker) == 1
    assert (
        native_job.index(native_marker)
        < native_job.index(browser_marker)
        < native_job.index(cleanup_marker)
    )
    browser_step = native_job.split(browser_marker, maxsplit=1)[1].split(
        "\n      - name:", maxsplit=1
    )[0]
    assert "$env:HERMES_REALTIME_BROWSER_SELF_ACCEPTANCE = '1'" in browser_step
    assert "$env:HERMES_REALTIME_BROWSER_LIVEKIT_SERVER = $env:LIVEKIT_SERVER" in browser_step
    assert (
        "$env:HERMES_REALTIME_BROWSER_LIVEKIT_SERVER_SHA256 = $env:LIVEKIT_SERVER_SHA256"
    ) in browser_step
    assert "uv run --frozen --group dev --extra browser-acceptance pytest -q" in browser_step
    assert "tests/integration/test_browser_self_acceptance.py" in browser_step


def test_browser_self_acceptance_retains_captured_observation_output() -> None:
    workflow = _release_workflow()
    native_job = workflow.split("  native-livekit:", maxsplit=1)[1]
    browser_marker = "      - name: Run real-browser self-acceptance gate"
    browser_step = native_job.split(browser_marker, maxsplit=1)[1].split(
        "\n      - name:", maxsplit=1
    )[0]

    # Without -s pytest captures the observation and replays it only on failure, so a
    # passing run retains no healthy marker sequence to compare a recurrence against.
    assert ("uv run --frozen --group dev --extra browser-acceptance pytest -q -s") in browser_step

    browser_source = (
        Path(__file__).resolve().parent / "integration" / "test_browser_self_acceptance.py"
    ).read_text(encoding="utf-8")
    assert '_BROWSER_OBSERVATION_PREFIX = "[browser-acceptance] "' in browser_source
    assert "_browser_observation(" in browser_source


def test_native_browser_step_requires_history_geometry_and_web_dependencies() -> None:
    native_job = _release_workflow().split("  native-livekit:", maxsplit=1)[1]
    step = native_job.split("      - name: Run real-browser self-acceptance gate", maxsplit=1)[
        1
    ].split("\n      - name:", maxsplit=1)[0]
    install = "npm ci --ignore-scripts --prefix web"
    command = next(line.strip() for line in step.splitlines() if "pytest -q" in line)
    test_files = [token for token in command.split() if token.startswith("tests/")]
    assert test_files == [
        "tests/integration/test_browser_self_acceptance.py",
        "tests/integration/test_browser_history_presentation.py",
    ]
    assert step.index(install) < step.index(command)
    assert 'throw "Browser layout dependency install failed"' in step


def test_browser_observation_is_captured_before_the_page_is_torn_down() -> None:
    # A source-shape assertion, because this defect is invisible on a passing run:
    # leaving the `async with async_playwright()` context stops the driver and closes
    # every page, so a capture placed after it reads a dead page, degrades to
    # `"markers":null`, and the gate still reports success.
    lines = (
        (Path(__file__).resolve().parent / "integration" / "test_browser_self_acceptance.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )

    def indent(index: int) -> int:
        return len(lines[index]) - len(lines[index].lstrip())

    context = [i for i, line in enumerate(lines) if "async with async_playwright()" in line]
    capture = [
        i for i, line in enumerate(lines) if line.lstrip().startswith("_browser_observation(")
    ]
    close = [i for i, line in enumerate(lines) if line.strip() == "await _close_browser(browser)"]
    assert len(context) == 1
    assert len(capture) == 1
    assert len(close) == 1
    # The outer finally is the nearest `finally:` above the browser teardown.
    outer_finally = max(i for i in range(close[0]) if lines[i].rstrip().endswith("finally:"))

    assert context[0] < capture[0] < outer_finally
    assert indent(capture[0]) > indent(context[0])
    assert indent(capture[0]) > indent(outer_finally)
    assert [
        i
        for i in range(context[0], capture[0])
        if lines[i].rstrip().endswith("finally:") and indent(i) > indent(outer_finally)
    ]


def test_native_failure_prints_only_bounded_sanitized_logs_from_each_owned_server() -> None:
    root = Path(__file__).resolve().parents[1]
    workflow = _release_workflow()
    native_job = workflow.split("  native-livekit:", maxsplit=1)[1]
    integration_marker = "      - name: Run native LiveKit integration gate"
    browser_marker = "      - name: Run real-browser self-acceptance gate"
    diagnostics_marker = "      - name: Print sanitized LiveKit failure diagnostics"
    cleanup_marker = "      - name: Remove owner-only Windows test temp"

    assert native_job.index(integration_marker) < native_job.index(browser_marker)
    assert native_job.index(browser_marker) < native_job.index(diagnostics_marker)
    assert native_job.index(diagnostics_marker) < native_job.index(cleanup_marker)
    browser_step = native_job.split(browser_marker, maxsplit=1)[1].split(
        "\n      - name:", maxsplit=1
    )[0]
    assert "$env:HERMES_REALTIME_BROWSER_LIVEKIT_LOG_DIR = $env:TEMP" in browser_step

    diagnostics = native_job.split(diagnostics_marker, maxsplit=1)[1].split(
        "\n      - name:", maxsplit=1
    )[0]
    assert "if: failure()" in diagnostics
    assert diagnostics.count(".github/scripts/render_livekit_logs.py") == 1
    for path in (
        "$env:RUNNER_TEMP/livekit.out",
        "$env:RUNNER_TEMP/livekit.err",
        "$env:TEMP/browser-livekit.out",
        "$env:TEMP/browser-livekit.err",
    ):
        assert path in diagnostics

    assert "Get-Content $stdout" not in native_job
    assert "Get-Content $stderr" not in native_job

    browser_source = (root / "tests" / "integration" / "test_browser_self_acceptance.py").read_text(
        encoding="utf-8"
    )
    assert 'os.environ.get("HERMES_REALTIME_BROWSER_LIVEKIT_LOG_DIR")' in browser_source
    assert '"browser-livekit.out"' in browser_source
    assert '"browser-livekit.err"' in browser_source
    assert "stdout=subprocess.DEVNULL" not in browser_source
    assert "stderr=subprocess.DEVNULL" not in browser_source


def test_browser_self_acceptance_accepts_only_explicit_livekit_executable_override() -> None:
    source = (
        Path(__file__).resolve().parent / "integration" / "test_browser_self_acceptance.py"
    ).read_text(encoding="utf-8")

    assert 'os.environ.get("HERMES_REALTIME_BROWSER_LIVEKIT_SERVER")' in source
    assert 'os.environ.get("HERMES_REALTIME_BROWSER_LIVEKIT_SERVER_SHA256", "")' in source
    assert "executable = local_livekit.verified_server()" in source
    assert "local_livekit.server_command(executable)" in source
    assert ".tools/livekit" not in source


def test_native_livekit_gate_binds_the_verified_executable_and_owned_listener() -> None:
    root = Path(__file__).resolve().parents[1]
    workflow = _release_workflow()
    native_job = workflow.split("  native-livekit:", maxsplit=1)[1]
    script = (root / "scripts" / "release_gate.py").read_text(encoding="utf-8")

    assert "--livekit-executable" in script
    assert "--livekit-executable-sha256" in script
    assert "--livekit-pid" in script
    assert "LiveKit executable hash does not match the verified value" in script
    assert "LiveKit signaling listener is not owned by the supplied process" in script
    assert "Get-NetTCPConnection -LocalPort 7880 -State Listen" in native_job
    assert "$env:LIVEKIT_SERVER_SHA256" in native_job
    assert "--livekit-executable $env:LIVEKIT_SERVER" in native_job
    assert "--livekit-executable-sha256 $env:LIVEKIT_SERVER_SHA256" in native_job
    assert "--livekit-pid $process.Id" in native_job


def test_packaged_capture_runs_every_scenario_in_its_own_job() -> None:
    workflow = _release_workflow()
    packaged_job = workflow.split("  packaged-capture:", maxsplit=1)[1].split(
        "  candidate-wheel:", maxsplit=1
    )[0]
    native_job = workflow.split("  native-livekit:", maxsplit=1)[1]
    livekit_arguments = (
        "--livekit-executable $env:LIVEKIT_SERVER --livekit-sha256 $env:LIVEKIT_SERVER_SHA256"
    )
    wheel_arguments = "--candidate-wheel $wheels[0].FullName --wheel-sha256 $wheelDigest"
    scenarios = (
        ("qualify_revoke_race", True),
        ("qualify_capacity_rollover", True),
        ("qualify_over_budget_turn", True),
        ("qualify_spool_crash_matrix", False),
        ("qualify_synthetic_fault_matrix", False),
        ("qualify_full_purge_cleanup", False),
        ("qualify_owned_close_faults", True),
    )

    assert "name: Packaged capture and spool recovery" in packaged_job
    assert "needs: candidate-wheel" in packaged_job
    assert "runs-on: windows-latest" in packaged_job
    assert "name: hermes-realtime-pure-candidate-wheel" in packaged_job
    assert "path: ${{ runner.temp }}/revoke-candidate-input" in packaged_job
    assert "revoke-candidate-input" not in native_job

    offsets = []
    for scenario, needs_livekit in scenarios:
        command = f"uv run --frozen --group dev python -m scripts.{scenario} `"
        assert packaged_job.count(command) == 1
        assert command not in native_job
        invocation = packaged_job.split(command, maxsplit=1)[1].split(
            "\n          if ($LASTEXITCODE", maxsplit=1
        )[0]
        assert "--candidate $env:GITHUB_WORKSPACE" in invocation
        assert wheel_arguments in invocation
        assert (livekit_arguments in invocation) is needs_livekit
        offsets.append(packaged_job.index(command))

    assert offsets == sorted(offsets)


def test_packaged_capture_provisions_its_own_owner_only_temp() -> None:
    workflow = _release_workflow()
    packaged_job = workflow.split("  packaged-capture:", maxsplit=1)[1].split(
        "  candidate-wheel:", maxsplit=1
    )[0]
    provision_marker = "      - name: Provision owner-only Windows test temp"
    cleanup_marker = "      - name: Remove owner-only Windows test temp"

    assert packaged_job.count(provision_marker) == 1
    assert packaged_job.count(cleanup_marker) == 1

    provision = packaged_job.split(provision_marker, maxsplit=1)[1].split(
        "\n      - name:", maxsplit=1
    )[0]
    scratch = '$scratchRoot = [IO.Path]::GetPathRoot($env:SystemRoot)'
    target = ('$testTemp = [IO.Path]::GetFullPath((Join-Path $scratchRoot '
              '"hermes-realtime-owner-only-$env:GITHUB_JOB"))')
    assert scratch in provision and target in provision
    assert "$env:RUNNER_TEMP" not in provision
    assert "[IO.Path]::GetDirectoryName($testTemp)" in provision
    assert provision.index("storage scratch target differs") < provision.index("Remove-Item")
    assert "[Security.Principal.WindowsBuiltInRole]::Administrator" in provision
    assert "$authoritySid = 'S-1-5-32-544'" in provision
    assert "/inheritance:r" in provision and "/grant:r" in provision and "/setowner" in provision
    assert "_path_grants_only_owner" in provision
    assert 'New-Item -ItemType File -Path $scratchProbe' in provision
    assert provision.index("_path_grants_only_owner") < provision.index("$scratchVolumes")
    assert provision.index("$scratchVolumes") < provision.index('"TEMP=$testTemp"')
    assert "Get-Volume -FilePath $scratchProbe -ErrorAction Stop" in provision
    assert "$scratchVolumes.Count -ne 1" in provision
    assert "$scratchVolumes[0].FileSystem -cne 'NTFS'" in provision
    assert '"TEMP=$testTemp"' in provision
    assert '"TMP=$testTemp"' in provision

    cleanup = packaged_job.split(cleanup_marker, maxsplit=1)[1].split(
        "\n      - name:", maxsplit=1
    )[0]
    assert "if: always()" in cleanup
    assert scratch in cleanup and target in cleanup
    assert "[IO.Path]::GetDirectoryName($testTemp)" in cleanup
    assert cleanup.index("storage scratch target differs") < cleanup.index("Remove-Item")
    assert "Remove-Item -LiteralPath $testTemp" in cleanup


@pytest.mark.parametrize("job_name", ["packaged-capture", "release-candidate"])
@pytest.mark.parametrize("volumes,query_fails,accepted", [
    (["NTFS"], False, True), (["ReFS"], False, False),
    (["ntfs"], False, False), ([], False, False),
    (["NTFS", "NTFS"], False, False), ([None], False, False),
    (["NTFS"], True, False),
])
def test_windows_ntfs_scratch_volume_check_fails_closed(job_name, volumes, query_fails, accepted):
    shell = shutil.which("pwsh") or shutil.which("powershell.exe")
    if shell is None:
        pytest.skip("Windows PowerShell or pwsh is required for the workflow prerequisite")
    workflow = _release_workflow()
    following = "candidate-wheel" if job_name == "packaged-capture" else "native-livekit"
    packaged = workflow.split("  " + job_name + ":", 1)[1].split("  " + following + ":", 1)[0]
    assert "$scratchVolumes =" in packaged
    check = packaged.split("$scratchVolumes =", 1)[1].split(
        "Remove-Item -LiteralPath $probe", 1)[0]
    check = "$scratchVolumes =" + check
    # Execute the actual workflow check; the fake volume query performs no I/O.
    rows = ",".join("[pscustomobject]@{FileSystem=" + (
        "$null" if item is None else "'" + item + "'") + "}" for item in volumes)
    fake_query = "throw 'synthetic volume query failure'" if query_fails else "@(" + rows + ")"
    script = ("$ErrorActionPreference='Stop'\n"
              "function Get-Volume { param($FilePath,$ErrorAction) " + fake_query + " }\n"
              "$scratchProbe='synthetic-volume-probe'\ntry {\n" + check
              + "\nWrite-Output 'accepted'; exit 0 } catch { Write-Output 'refused'; exit 1 }")
    result = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-EncodedCommand",
         base64.b64encode(script.encode("utf-16-le")).decode("ascii")],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == (0 if accepted else 1)
    assert result.stdout.strip() == ("accepted" if accepted else "refused")


@pytest.mark.parametrize("job_name", ["packaged-capture", "release-candidate"])
@pytest.mark.parametrize("job,accepted", [
    ("packaged-capture", True), ("nested/other", False), ("../../outside", False),
])
def test_windows_ntfs_scratch_target_is_one_named_child_of_system_volume(job_name, job, accepted):
    if os.name != "nt":
        pytest.skip("Windows path semantics are required for the workflow scratch target")
    shell = shutil.which("pwsh") or shutil.which("powershell.exe")
    if shell is None:
        pytest.skip("Windows PowerShell or pwsh is required for the workflow prerequisite")
    following = "candidate-wheel" if job_name == "packaged-capture" else "native-livekit"
    packaged = _release_workflow().split("  " + job_name + ":", 1)[1].split(
        "  " + following + ":", 1)[0]
    selection = packaged.split("$scratchRoot =", 1)[1].split(
        "if (Test-Path -LiteralPath $testTemp)", 1)[0]
    script = ("$ErrorActionPreference='Stop'\n$env:SystemRoot='C:\\Windows'\n"
              "$env:GITHUB_JOB='" + job + "'\ntry {\n$scratchRoot =" + selection
              + "\nWrite-Output 'accepted'; exit 0 } catch { Write-Output 'refused'; exit 1 }")
    result = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-EncodedCommand",
         base64.b64encode(script.encode("utf-16-le")).decode("ascii")],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == (0 if accepted else 1)
    assert result.stdout.strip() == ("accepted" if accepted else "refused")


def test_linux_null_capture_consumes_the_single_hash_identified_candidate_wheel() -> None:
    workflow = _release_workflow()
    candidate = workflow.split("  candidate-wheel:", maxsplit=1)[1].split(
        "  linux-null-capture:", maxsplit=1
    )[0]
    linux = workflow.split("  linux-null-capture:", maxsplit=1)[1].split(
        "  release-candidate:", maxsplit=1
    )[0]

    assert "runs-on: ubuntu-24.04" in candidate
    assert "uv build --wheel --out-dir candidate" in candidate
    assert "from scripts.qualification_build_worker import canonicalize_wheel_file" in candidate
    canonical_write = "canonicalize_wheel_file(wheel)"
    assert canonical_write in candidate
    assert (
        candidate.index("uv build --wheel --out-dir candidate")
        < candidate.index(canonical_write)
        < min(
            candidate.index("--prepare-inputs"),
            candidate.index("candidate/candidate-wheel.sha256"),
        )
    )
    assert "candidate/candidate-wheel.sha256" in candidate
    assert "requirements/linux-null-capture.txt" in candidate
    assert "--group dev" in candidate
    assert "wheelhouse/" in candidate
    assert "uv export --frozen --no-dev --no-emit-project" in candidate
    assert "$RUNNER_TEMP/linux-runtime-export.txt" in candidate
    assert "linux-runtime/wheels" in candidate
    assert "--prepare-inputs" in candidate
    assert "source/" in candidate
    assert "needs: candidate-wheel" in linux
    assert "sha256sum --check candidate/candidate-wheel.sha256" in linux
    assert "--no-index" in linux
    assert "--require-hashes" in linux
    assert "scripts.qualification_linux_producer" in linux
    assert 'PATH="$PWD/candidate-input/portable-runtime/bin:$PATH"' in linux
    assert "tests/integration/test_linux_null_capture.py" in linux
    assert linux.index("scripts.qualification_linux_producer") < linux.index("actions/setup-python")
    assert linux.index("Validate portable qualification oracles") < linux.index(
        "hermes-realtime-linux-null-capture-receipt-v1"
    )
    assert "linux-null-capture-receipt-v1.json" in linux


def test_release_jobs_checkout_the_exact_event_head() -> None:
    workflow = _release_workflow()
    assert workflow.count("ref: ${{ github.event.pull_request.head.sha || github.sha }}") == 5


def test_committed_test_source_contains_no_credential_shaped_literals() -> None:
    root = Path(__file__).resolve().parents[1]
    release_gate = run_path(str(root / "scripts" / "release_gate.py"))
    test_path = root / "tests" / "evidence" / "test_sqlite_spool.py"

    findings = release_gate["secret_findings"](
        test_path.relative_to(root).as_posix(),
        test_path.read_bytes(),
    )

    assert findings == []


def test_release_gate_registers_crash_worker_as_required_sdist_resource() -> None:
    root = Path(__file__).resolve().parents[1]
    release_gate = run_path(str(root / "scripts" / "release_gate.py"))

    assert "tests/evidence/spool_crash_worker.py" in release_gate["required_sdist_paths"]()


def test_release_gate_registers_task11_benchmark_and_native_full_host_gate() -> None:
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts" / "release_gate.py").read_text(encoding="utf-8")
    release_gate = run_path(str(root / "scripts" / "release_gate.py"))

    required = release_gate["required_sdist_paths"]()
    assert "scripts/benchmark_evidence_admission.py" in required
    assert "scripts/schemas/benchmark-machine-v1.schema.json" in required
    assert "scripts/schemas/benchmark-report-v1.schema.json" in required
    assert '"scripts/benchmark_evidence_admission.py"' in script
    assert '"tests/integration/test_qualification_full_host_ingress.py"' in script


def test_release_gate_registers_all_task12_schemas_and_runners_exactly() -> None:
    root = Path(__file__).resolve().parents[1]
    release_gate_path = root / "scripts" / "release_gate.py"
    release_gate = run_path(str(release_gate_path))
    required = release_gate["required_sdist_paths"]()
    task12_paths = {
        "scripts/qualify_evidence_slice_zero.py",
        "scripts/deterministic_equivalence.py",
        "scripts/equivalence_process.py",
        "scripts/equivalence_worker.py",
        "scripts/qualify_deterministic_equivalence.py",
        "scripts/qualify_hermes_v020_pluginmanager.py",
        "scripts/schemas/benchmark-machine-v1.schema.json",
        "scripts/schemas/benchmark-report-v1.schema.json",
        "scripts/schemas/wheelhouse-manifest-v1.schema.json",
        "scripts/schemas/qualification-input-v1.schema.json",
        "scripts/schemas/qualification-report-v1.schema.json",
        "scripts/schemas/release-manifest-v1.schema.json",
    }

    assert task12_paths <= required
    assert all((root / relative).is_file() for relative in task12_paths)
    targets = release_gate["script_mypy_targets"](root)
    for runner in (
        "scripts/qualify_evidence_slice_zero.py",
        "scripts/deterministic_equivalence.py",
        "scripts/equivalence_process.py",
        "scripts/equivalence_worker.py",
        "scripts/qualify_deterministic_equivalence.py",
        "scripts/qualify_hermes_v020_pluginmanager.py",
    ):
        assert targets.count(runner) == 1


def test_release_gate_registers_shared_source_archive_authority_once_for_sdist_and_mypy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    release_gate = run_path(str(root / "scripts" / "release_gate.py"))
    registered = "scripts/source_archive_authority.py"
    calls: list[tuple[tuple[str, ...], Path, dict[str, str]]] = []

    def observe_run(*command: str, cwd: Path, env: dict[str, str] | None = None) -> None:
        assert env is not None
        calls.append((command, cwd, env))

    monkeypatch.setitem(release_gate["run_script_mypy"].__globals__, "run", observe_run)
    release_gate["run_script_mypy"](root, {"BASE": "retained"})

    assert tuple(release_gate["required_sdist_paths"]()).count(registered) == 1
    assert len(calls) == 1
    command, cwd, environment = calls[0]
    assert cwd == root
    assert command[:6] == ("uv", "run", "--frozen", "--group", "dev", "mypy")
    assert command.count(registered) == 1
    assert environment["BASE"] == "retained"
    assert environment["MYPYPATH"] == os.pathsep.join((str(root / "src"), str(root / "scripts")))


def test_release_gate_registers_task13_orchestrator_for_sdist_and_script_mypy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    release_gate = run_path(str(root / "scripts" / "release_gate.py"))
    registered = "scripts/task13_artifact_orchestrator.py"
    calls: list[tuple[tuple[str, ...], Path, dict[str, str]]] = []

    def observe_run(*command: str, cwd: Path, env: dict[str, str] | None = None) -> None:
        assert env is not None
        calls.append((command, cwd, env))

    monkeypatch.setitem(release_gate["run_script_mypy"].__globals__, "run", observe_run)

    release_gate["run_script_mypy"](root, {"BASE": "retained"})

    assert tuple(release_gate["required_sdist_paths"]()).count(registered) == 1
    assert len(calls) == 1
    command, cwd, environment = calls[0]
    assert cwd == root
    assert command[:6] == ("uv", "run", "--frozen", "--group", "dev", "mypy")
    assert "--follow-imports=skip" in command
    assert command.count(registered) == 1
    assert environment["BASE"] == "retained"
    assert environment["MYPYPATH"] == os.pathsep.join((str(root / "src"), str(root / "scripts")))


def test_release_gate_registers_fast_track_for_sdist_and_script_mypy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    release_gate = run_path(str(root / "scripts" / "release_gate.py"))
    registered = "scripts/candidate_e2e_fast_track.py"
    calls: list[tuple[tuple[str, ...], Path, dict[str, str]]] = []

    def observe_run(*command: str, cwd: Path, env: dict[str, str] | None = None) -> None:
        assert env is not None
        calls.append((command, cwd, env))

    monkeypatch.setitem(release_gate["run_script_mypy"].__globals__, "run", observe_run)
    release_gate["run_script_mypy"](root, {"BASE": "retained"})

    assert tuple(release_gate["required_sdist_paths"]()).count(registered) == 1
    assert len(calls) == 1
    command, cwd, environment = calls[0]
    assert cwd == root
    assert command.count(registered) == 1
    assert environment["BASE"] == "retained"


def test_release_gate_type_checks_the_desktop_mvp_rehearsal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    release_gate = run_path(str(root / "scripts" / "release_gate.py"))
    registered = "scripts/rehearse_desktop_mvp.py"
    calls: list[tuple[str, ...]] = []

    def observe_run(*command: str, cwd: Path, env: dict[str, str] | None = None) -> None:
        del cwd, env
        calls.append(command)

    monkeypatch.setitem(release_gate["run_script_mypy"].__globals__, "run", observe_run)
    release_gate["run_script_mypy"](root, {"BASE": "retained"})

    assert len(calls) == 1
    assert calls[0].count(registered) == 1


def test_canonical_baseline_diff_uses_exact_no_ext_diff_argv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    release_gate = run_path(str(root / "scripts" / "release_gate.py"))
    head = "a" * 40
    baseline = "b" * 40
    calls: list[tuple[str, ...]] = []

    class Result:
        def __init__(self, stdout: bytes = b"", returncode: int = 0) -> None:
            self.stdout = stdout
            self.returncode = returncode

    def observe(command: tuple[str, ...], **_: object) -> Result:
        calls.append(command)
        if command[1:4] == ("rev-parse", "--git-path", "info/attributes"):
            return Result(".git/info/attributes")
        if command[1:3] == ("rev-parse", "--verify"):
            return Result((head if command[3] == "HEAD^{commit}" else baseline).encode() + b"\n")
        if command[1] == "merge-base":
            return Result()
        if "diff" in command:
            return Result(b"canonical patch")
        raise AssertionError(command)

    monkeypatch.setattr(release_gate["subprocess"], "run", observe)
    release_gate["canonical_baseline_diff_sha256"](root, baseline)

    assert calls[-1] == (
        "git",
        "-c", f"core.attributesFile={__import__('os').devnull}",
        "-c", "diff.suppressBlankEmpty=false",
        "-c", "core.quotePath=true",
        "diff",
        "--binary",
        "--full-index",
        "--no-renames",
        "--no-ext-diff",
        "--no-textconv",
        "--no-color",
        "--no-relative",
        "--output-indicator-new=+",
        "--output-indicator-old=-",
        "--output-indicator-context= ",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        "--diff-algorithm=myers",
        "--unified=3",
        "--inter-hunk-context=0",
        "--indent-heuristic",
        f"-O{__import__('os').devnull}",
        f"{baseline}..{head}",
    )
