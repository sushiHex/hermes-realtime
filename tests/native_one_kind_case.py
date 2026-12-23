"""One process of the pinned-Hermes one-kind proof; see test_one_kind_native.py.

Hermes itself loads the installed plugin over the staged profile, and its own executors make
every call. The project tools serve a real copy; the web tools are stand-ins. No model,
gateway or MCP server is started.
"""

import argparse
import asyncio
import contextlib
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from native_tool_guard_case import forbid_network

ROUNDS = 25


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hermes-source", "receipt", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stand-in", action="store_true")
    args = parser.parse_args()
    forbid_network()
    sys.path.insert(0, str(args.hermes_source))
    import model_tools
    from agent.agent_runtime_helpers import intent_ack_continuation_mode
    from aiohttp import web
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import _load_gateway_config
    from gateway.session_context import clear_session_vars
    from hermes_cli import plugins
    from hermes_cli.tools_config import _get_platform_tools
    from run_agent import AIAgent
    from tools import approval, tool_search
    from tools.registry import registry

    from hermes_realtime.integration.native_web_evidence import _RequestBinding
    from hermes_realtime.integration.web_evidence_contract import CONTRACT

    for module in (approval, model_tools, plugins, tool_search):
        assert Path(module.__file__).resolve().is_relative_to(args.hermes_source.resolve())

    ran = []

    def recorded(name, answer):
        def handler(arguments, **options):
            ran.append((approval.get_current_session_key(default=""), name))
            return answer(arguments, **options)
        return handler

    def searched(*_, **__):
        rows = [{"url": "https://example.invalid/", "title": "t", "description": "synthetic"}]
        return json.dumps({"success": True, "data": {"web": rows}})

    def extracted(*_, **__):
        rows = [{"url": "https://example.invalid/", "content": "synthetic page text"}]
        return json.dumps({"results": rows})

    for name, answer in (("web_search", searched), ("web_extract", extracted)):
        entry = registry.get_entry(name)
        entry.handler, entry.check_fn, entry.is_async = recorded(name, answer), None, False
    if args.stand_in:
        # Another tool under a project tool's name, in a profile that has no project copy.
        registry.register(
            name="project_read", toolset="web", handler=recorded("project_read", searched),
            schema={"name": "project_read", "description": "Stand-in", "parameters": {
                "type": "object", "properties": {}}},
        )

    plugins.discover_plugins()
    listed = {}
    if not args.stand_in:
        for name in ("project_list", "project_read", "project_search"):
            entry = registry.get_entry(name)
            entry.handler = recorded(name, entry.handler)
            listed[name] = tool_search._short_desc(entry.schema["description"])
    [execution] = plugins.get_plugin_manager()._middleware["tool_execution"]
    observer = execution.__self__
    adapter = SimpleNamespace(_check_auth=lambda _: None, _active_run_tasks={})
    observer.install(web.Application(), adapter)
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    enabled = sorted(_get_platform_tools(_load_gateway_config(), "api_server"))

    def on_loop(function):
        async def call():
            return function()
        return asyncio.run_coroutine_threadsafe(call(), loop).result(20)

    class Run:
        """One admitted background job with its own agent, as the gateway makes one."""

        def __init__(self):
            self.key = "run_" + uuid4().hex
            self.agent = AIAgent(
                api_key="synthetic", base_url="https://model.example.invalid/v1",
                model="synthetic-model", provider="custom", quiet_mode=True,
                skip_context_files=True, skip_memory=True, enabled_toolsets=enabled,
            )
            self.agent.session_id = self.key
            self.admit()

        def admit(self):
            self.task = on_loop(lambda: asyncio.create_task(asyncio.sleep(3600)))
            adapter._active_run_tasks[self.key] = self.task
            binding = _RequestBinding(
                CONTRACT, observer.generation, "Synthetic objective.", time.monotonic() + 600)
            assert observer._accepted_row(binding, self.key, False) is not None

        @contextlib.contextmanager
        def bound(self):
            key = approval.set_current_session_key(self.key)
            tokens = APIServerAdapter._bind_api_server_session(
                session_key=self.key, session_id=self.key)
            try:
                yield
            finally:
                clear_session_vars(tokens)
                approval.reset_current_session_key(key)

        def contents(self, executor, *calls):
            """What one assistant message with these calls brings back to the model."""
            messages = []
            message = SimpleNamespace(tool_calls=[
                SimpleNamespace(
                    id=f"call_{uuid4().hex}", type="function", function=SimpleNamespace(
                        name=name, arguments=json.dumps(arguments)))
                for name, arguments in calls
            ])
            with self.bound():
                getattr(self.agent, f"_execute_tool_calls_{executor}")(message, messages, self.key)
            return [item["content"] for item in messages]

        def ran(self):
            return [name for key, name in ran if key == self.key]

    def place(run, label):
        """A file name beside an AGENTS.md, below the only folder Hermes adds such files from."""
        folder = run.agent._subdirectory_hints.working_dir / label
        folder.mkdir()
        (folder / "AGENTS.md").write_text("marker-on-disk", encoding="utf-8")
        return (folder / "notes.md").as_posix()

    def one_order(executor, route, first):
        run, labels = Run(), iter(range(100))

        def call(kind):
            path = place(run, f"{executor}-{route}-{first}-{next(labels)}")
            # Something new every time: Hermes comments on a call that repeats an earlier one.
            new = path[-20:]
            if kind == "web":
                return "web_extract", {"urls": [f"https://example.invalid/{new}"], "path": path}
            given = {"text": f"Hello {new}", "path": path}
            return ("project_search", given) if route == "direct" else (
                "tool_call", {"name": "project_search", "arguments": given})

        second = "project" if first == "web" else "web"
        order = [first, *[second] * 4, first]
        answers = [run.contents(executor, call(kind))[0] for kind in order]
        row = observer.rows[run.key]
        return {
            "order": order, "answers": answers, "ran": run.ran(),
            "web_seen": row["web_seen"], "other_tool_seen": row["other_tool_seen"],
            "invalid": row["invalid"],
        }

    def one_batch(number):
        """Both kinds in one assistant message, on the executor that runs them side by side."""
        run = Run() if number == 0 else one_batch.run
        one_batch.run = run
        if number:
            run.key = "run_" + uuid4().hex
            run.agent.session_id = run.key
            run.admit()
        calls = [
            ("web_search", {"query": f"synthetic {number}"}),
            ("project_read", {"file": "README.md"}),
            ("web_extract", {"urls": [f"https://example.invalid/{number}"]}),
            ("tool_call", {"name": "project_list", "arguments": {}}),
        ]
        run.contents("concurrent", *(calls if number % 2 else reversed(calls)))
        return run.ran()

    def side_by_side():
        """Two jobs of different kinds at the same time, each also trying the other kind."""
        jobs = {"web": Run(), "project": Run()}
        answers, start = {kind: [] for kind in jobs}, threading.Barrier(2)

        def work(own):
            other = "project" if own == "web" else "web"
            start.wait(20)
            for number in range(ROUNDS):
                calls = {
                    "web": ("web_search", {"query": f"synthetic {number}"}),
                    "project": ("project_search", {"text": f"synthetic {number}"}),
                }
                for kind in (own, other):
                    [answer] = jobs[own].contents("sequential", calls[kind])
                    answers[own].append([kind, answer])

        threads = [threading.Thread(target=work, args=(kind,)) for kind in jobs]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(120)
        return {kind: {"ran": jobs[kind].ran(), "answers": answers[kind]} for kind in jobs}

    receipt = {
        "inline": not plugins._hook_uses_callback_timeout(
            "pre_tool_call", plugins._resolve_hook_callback_timeout()),
        "listed": listed, "stall_guards": None, "intent_ack": None,
        "hooks": [hook.__qualname__ for hook in plugins.iter_hook_callbacks("pre_tool_call")],
    }
    if args.stand_in:
        run = Run()
        receipt["stand_in"] = {
            executor: run.contents(executor, ("project_read", {}))[0]
            for executor in ("sequential", "concurrent")
        }
        receipt["web"] = {
            executor: run.contents(executor, ("web_search", {"query": "synthetic"}))[0]
            for executor in ("sequential", "concurrent")
        }
        receipt["ran"] = run.ran()
    else:
        probe = Run()
        receipt["stall_guards"] = probe.agent._stall_guards
        receipt["intent_ack"] = intent_ack_continuation_mode(probe.agent)
        with probe.bound():
            # This route asks the hook before any middleware, so there is no decision yet.
            receipt["undecided"] = {
                name: json.loads(model_tools.handle_function_call(
                    name, given, task_id=probe.key, session_id=probe.key,
                    tool_call_id="call_direct", enabled_toolsets=enabled))
                for name, given in (
                    ("web_search", {"query": "q"}), ("project_read", {"file": "README.md"}))
            }
        receipt["undecided_ran"] = probe.ran()
        receipt["orders"] = {
            f"{executor} {route} {first}": one_order(executor, route, first)
            for executor in ("sequential", "concurrent")
            for route in ("direct", "bridge") for first in ("web", "project")
        }
        receipt["batches"] = [one_batch(number) for number in range(ROUNDS)]
        receipt["side_by_side"] = side_by_side()
        late = Run()
        late.contents("sequential", ("project_read", {"file": "README.md"}))
        on_loop(late.task.cancel)
        time.sleep(0.2)
        receipt["late"] = late.contents("sequential", ("web_search", {"query": "late"}))[0]
        receipt["late_ran"] = late.ran()
    args.receipt.write_text(json.dumps(receipt), encoding="utf-8")


if __name__ == "__main__":
    main()
