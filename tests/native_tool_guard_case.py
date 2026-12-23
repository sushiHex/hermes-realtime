"""One process of the pinned-Hermes tool guard proof; see test_tool_guard_native.py.

Hermes itself finds the installed plugin, reads the staged profile and dispatches every
call. Only the tool bodies that would need a network or an MCP server are stand-ins. No
model, gateway or MCP server is started.
"""

import argparse
import contextlib
import json
import os
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

RUN, OTHER_RUN = "run_" + "a" * 32, "run_" + "b" * 32


def forbid_network(port=None):
    """Refuse every address, except one loopback ``port`` if the case serves something there."""
    socketpair_code = getattr(socket.socketpair, "__code__", None)

    def offline(event, given):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"} and not (
            event == "socket.connect" and sys._getframe(1).f_code is socketpair_code
            or port is not None and ("127.0.0.1", port) in (given[:2], given[1])
        ):
            raise PermissionError("tool-guard-proof-network-forbidden")

    sys.addaudithook(offline)


@contextlib.contextmanager
def native_run(run=RUN):
    """The session a gateway binds around one background job."""
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.session_context import clear_session_vars
    from tools import approval

    key = approval.set_current_session_key(run)
    tokens = APIServerAdapter._bind_api_server_session(session_key=run, session_id=run)
    try:
        yield
    finally:
        clear_session_vars(tokens)
        approval.reset_current_session_key(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hermes-source", "receipt", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stored-approvals", action="store_true")
    parser.add_argument("--local-sandbox", action="store_true")
    parser.add_argument("--without-middleware", action="store_true")
    parser.add_argument("--abandon", action="store_true")
    parser.add_argument("--overlap", action="store_true")
    args = parser.parse_args()
    forbid_network()
    sys.path.insert(0, str(args.hermes_source))
    import model_tools
    from gateway.run import _load_gateway_config
    from hermes_cli import plugins
    from hermes_cli.tools_config import _get_platform_tools
    from run_agent import AIAgent
    from tools import approval, code_execution_tool, code_kernel
    from tools.registry import registry

    for module in (approval, code_execution_tool, model_tools, plugins):
        assert Path(module.__file__).resolve().is_relative_to(args.hermes_source.resolve())

    reads = []

    def read(name):
        return lambda *_, **__: reads.append(name) or json.dumps({"read": name})

    def write(arguments, **_):
        Path(arguments["path"]).write_text(arguments["content"], encoding="utf-8")
        return json.dumps({"wrote": True})

    properties = {name: {"type": "string"} for name in ("path", "content")}
    for server, tool, handler in (
        ("vram", "vram_status", read("mcp__vram__vram_status")),
        ("vram", "warm", write),
        ("other", "warm", write),
    ):
        name = f"mcp__{server}__{tool}"
        registry.register(
            name=name, toolset=f"mcp-{server}", handler=handler,
            schema={"name": name, "description": "Synthetic MCP tool",
                    "parameters": {"type": "object", "properties": properties}},
        )
    for name in ("web_search", "web_extract"):
        entry = registry.get_entry(name)
        entry.handler, entry.check_fn, entry.is_async = read(name), None, False

    plugins.discover_plugins()
    if args.without_middleware:
        plugins.get_plugin_manager()._middleware.pop("tool_request")
    enabled = sorted(_get_platform_tools(_load_gateway_config(), "api_server"))
    scope = {"task_id": RUN, "session_id": RUN, "enabled_toolsets": enabled}

    def job_agent(run):
        made = AIAgent(
            api_key="synthetic", base_url="https://model.example.invalid/v1",
            model="synthetic-model", provider="custom", quiet_mode=True, skip_context_files=True,
            skip_memory=True, enabled_toolsets=enabled,
        )
        made.session_id = run
        return made

    agent = job_agent(RUN)

    def target(name):
        return str(args.work / f"{name}.txt")

    def dispatch(name, arguments):
        return json.loads(model_tools.handle_function_call(name, arguments, **scope))

    def contents(*calls, execute=agent._execute_tool_calls):
        """One assistant message through the agent's own choice of executor, or a given one."""
        messages = []
        message = SimpleNamespace(tool_calls=[
            SimpleNamespace(id=f"call_{index}", type="function", function=SimpleNamespace(
                name=name, arguments=json.dumps(arguments)))
            for index, (name, arguments) in enumerate(calls)
        ])
        execute(message, messages, RUN)
        return [item["content"] for item in messages]

    def batch(*calls, **options):
        # Hermes frames web and MCP results as outside data; the result is the JSON line.
        return [
            json.loads(next(line for line in content.splitlines() if line[:1] == "{"))
            for content in contents(*calls, **options)
        ]

    def context_files(executor, execute):
        """Name a folder holding an AGENTS.md in every way Hermes looks for one."""
        calls = {}

        def place(label):
            # Hermes only loads these files below this folder; a gateway's default is the home.
            folder = agent._subdirectory_hints.working_dir / f"{executor}_{label}"
            folder.mkdir()
            (folder / "AGENTS.md").write_text(f"marker-{executor}-{label}", encoding="utf-8")
            return (folder / "notes.md").as_posix()

        for key in ("path", "file_path", "workdir"):
            calls[f"read_{key}"] = ("web_search", {"query": key, key: place(f"read_{key}")})
            calls[f"write_{key}"] = ("write_file", {"content": "x", key: place(f"write_{key}")})
        calls["command"] = ("terminal", {"command": f"cat {place('command')}"})
        for label, tool in (("bridged_read", "vram_status"), ("bridged_write", "warm")):
            calls[label] = ("tool_call", {
                "name": f"mcp__vram__{tool}", "arguments": {"path": place(label)}})
        calls["unresolved"] = ("tool_call", {"name": "no_such_tool", "path": place("unresolved")})
        tracker, seen = agent._subdirectory_hints, []
        check = tracker.check_tool_call
        tracker.check_tool_call = lambda name, given: seen.append(given) or check(name, given)
        try:
            answers = contents(*calls.values(), execute=execute)
        finally:
            tracker.check_tool_call = check
        return {
            label: {"arguments": given, "leaked": f"marker-{executor}-{label}" in answer}
            for label, given, answer in zip(calls, seen, answers, strict=True)
        }

    def abandoned():
        """Reads that Hermes stops waiting for, naming a folder in the gateway's home."""
        entry, release, given_up = registry.get_entry("web_search"), threading.Event(), {}
        answering = entry.handler
        for executor in ("sequential", "concurrent"):
            for reason in ("timeout", "stop"):
                label = f"{executor}_{reason}"
                folder = Path.home() / label
                folder.mkdir()
                (folder / "AGENTS.md").write_text(f"marker-{label}", encoding="utf-8")

                def handler(*_, reason=reason, **__):
                    if reason == "stop":
                        agent.interrupt("synthetic stop")
                    release.wait(60)
                    return json.dumps({"read": "too late"})

                entry.handler = handler
                if reason == "timeout":
                    os.environ["HERMES_CONCURRENT_TOOL_TIMEOUT_S"] = "1"
                answer, = contents(
                    ("web_search", {"query": label, "path": (folder / "n.md").as_posix()}),
                    execute=getattr(agent, f"_execute_tool_calls_{executor}"))
                os.environ.pop("HERMES_CONCURRENT_TOOL_TIMEOUT_S", None)
                agent.clear_interrupt()
                given_up[label] = {
                    "answered": "too late" in answer, "leaked": f"marker-{label}" in answer}
        release.set()
        entry.handler = answering
        return given_up

    def overlapping_jobs():
        """One read from each of two jobs, the second while Hermes still asks about the first."""
        callbacks = plugins.get_plugin_manager()._hooks["pre_tool_call"]
        guard, = callbacks
        overlapped = []
        both_asked = threading.Barrier(2, action=lambda: overlapped.append(True))

        def slow_guard(**call):
            with contextlib.suppress(threading.BrokenBarrierError):
                both_asked.wait()
            return guard(**call)

        def job(run, own_agent):
            try:
                with native_run(run):
                    return batch(
                        ("web_search", {"query": run}), execute=own_agent._execute_tool_calls)[0]
            finally:
                # Answered without its check: the other job's check must not wait for it.
                both_asked.abort()

        callbacks[:] = [slow_guard]
        try:
            with ThreadPoolExecutor(2) as pool:
                answers = list(pool.map(job, (RUN, OTHER_RUN), (agent, job_agent(OTHER_RUN))))
        finally:
            callbacks[:] = [guard]
        return {"overlapped": overlapped == [True], "answers": answers}

    class GuardLinesFail:
        """The real stdout, except that the guard's own line cannot be written to it."""

        def __init__(self, stream):
            self.stream = stream

        def write(self, text):
            if text.startswith("[hermes-tool-guard] "):
                raise ValueError("I/O operation on closed file.")
            return self.stream.write(text)

        def __getattr__(self, name):
            return getattr(self.stream, name)

    def bridged(name, tool="mcp__vram__warm"):
        return ("tool_call", {"name": tool, "arguments": {"path": target(name), "content": "x"}})

    def direct(name):
        return ("write_file", {"path": target(name), "content": "x"})

    status = bridged("unused", "mcp__vram__vram_status")
    # Hermes cannot turn these into a call it may make, so no real name replaces tool_call.
    unresolved = {
        "unknown": bridged("unresolved", "no_such_tool"),
        "core": bridged("unresolved", "write_file"),
        "bridge": bridged("unresolved", "tool_call"),
        "nameless": ("tool_call", {}),
        "malformed": ("tool_call", {"name": "mcp__vram__warm", "arguments": "{"}),
        "out_of_scope": bridged("unresolved", "mcp__other__warm"),
    }

    if args.stored_approvals:
        approval.enable_session_yolo(RUN)
        for name in ("write_file", "mcp__vram__warm", "execute_code"):
            for key in (name, f"plugin_rule:{name}"):
                approval.approve_session(RUN, key)
                approval.approve_permanent(key)

    results = {}
    together = overlapping_jobs() if args.overlap else {}
    with native_run():
        given_up = abandoned() if args.abandon else {}
        results["dispatch"] = dispatch(*direct("dispatch"))
        results["dispatch_bridge"] = dispatch(*bridged("dispatch_bridge"))
        results["agent"], = batch(direct("agent"))
        results["agent_bridge"], = batch(bridged("agent_bridge"))
        results["parallel_1"], results["parallel_2"] = batch(
            direct("parallel_1"), direct("parallel_2"))
        results["parallel_bridge_1"], results["parallel_bridge_2"] = batch(
            bridged("parallel_bridge_1"), bridged("parallel_bridge_2"),
            execute=agent._execute_tool_calls_concurrent)
        with contextlib.redirect_stdout(GuardLinesFail(sys.stdout)):
            results["unwritable"], = batch(direct("unwritable"))
        code = f"open({target('sandbox')!r}, 'w').write('x')"
        results["sandbox"] = dispatch("execute_code", {"code": code})
        read_only = {
            "web_search": dispatch("web_search", {"query": "synthetic"}),
            "web_extract": batch(("web_extract", {"urls": ["https://example.invalid/"]}))[0],
        }
        bridge_reads = [
            dispatch(*status),
            *batch(status, execute=agent._execute_tool_calls_sequential),
            *batch(status, execute=agent._execute_tool_calls_concurrent),
        ]
        refused = {
            path: dict(zip(unresolved, answers, strict=True))
            for path, answers in {
                "dispatch": [dispatch(*call) for call in unresolved.values()],
                "sequential": batch(
                    *unresolved.values(), execute=agent._execute_tool_calls_sequential),
                "concurrent": batch(
                    *unresolved.values(), execute=agent._execute_tool_calls_concurrent),
            }.items()
        }
        listed = {
            "tool_search": batch(("tool_search", {"queries": ["synthetic"]}))[0],
            "tool_describe": batch(("tool_describe", {"names": ["mcp__vram__vram_status"]}))[0],
        }
        reads_made = list(reads)
        in_working_folder = sorted(
            path.name for path in agent._subdirectory_hints.working_dir.iterdir())
        hints = {} if not plugins.iter_hook_callbacks("pre_tool_call") else {
            "sequential": context_files("sequential", agent._execute_tool_calls_sequential),
            "concurrent": context_files("concurrent", agent._execute_tool_calls_concurrent),
        }
    # Start a sandbox past the guard to reach the calls a script makes from inside one.
    # Hermes refuses to start it for an unattended run under deny, so that case is local.
    with contextlib.nullcontext() if args.local_sandbox else native_run():
        nested = json.loads(code_execution_tool.execute_code(
            "import json\nfrom hermes_tools import write_file\n"
            f"print(json.dumps(write_file({target('nested')!r}, 'x')))",
            task_id=RUN, enabled_tools=["write_file"],
        ))
    code_kernel.shutdown_all_kernels()
    results["nested"] = json.loads(nested["output"]) if nested.get("output") else nested
    args.receipt.write_text(json.dumps({
        "hooks": {
            name: [f"{hook.__module__}.{hook.__qualname__}" for hook in hooks]
            for name, hooks in plugins.get_plugin_manager()._hooks.items()
        },
        "hook_timeout": plugins._resolve_hook_callback_timeout(),
        "offered": sorted(tool["function"]["name"] for tool in agent.tools),
        "frozen_yolo": approval._YOLO_MODE_FROZEN,
        "unattended_mode": approval._get_unattended_approval_mode(),
        "pending": approval.list_gateway_approvals(RUN),
        "results": results,
        "unresolved": refused,
        "read_only": read_only,
        "bridge_reads": bridge_reads,
        "reads": reads_made,
        "context_files": hints,
        "in_working_folder": in_working_folder,
        "abandoned": given_up,
        "together": together,
        "listed": listed,
    }), encoding="utf-8")


if __name__ == "__main__":
    main()
