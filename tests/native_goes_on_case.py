"""One process of the pinned-Hermes unfinished reply proof; see test_goes_on_native.py.

Hermes itself loads the installed plugin over the staged profile and makes a whole turn for each
admitted job: its own loop, detectors, executors and presenter call. The model is a script that
the test serves on loopback, the only address allowed, and the tools are stand-ins.
"""

import argparse
import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from native_tool_guard_case import forbid_network, native_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hermes-source", "receipt", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--jobs", nargs="+", required=True)
    args = parser.parse_args()
    forbid_network(args.port)
    os.environ["XAI_API_KEY"] = os.environ["SYNTHETIC_KEY"] = "synthetic"
    sys.path.insert(0, str(args.hermes_source))
    from aiohttp import web
    from gateway.run import _load_gateway_config
    from hermes_cli import plugins
    from hermes_cli.tools_config import _get_platform_tools
    from run_agent import AIAgent
    from tools import approval
    from tools.registry import registry

    from hermes_realtime.integration.native_web_evidence import _RequestBinding
    from hermes_realtime.integration.web_evidence_contract import CONTRACT, attestation_outcome

    for module in (approval, plugins):
        assert Path(module.__file__).resolve().is_relative_to(args.hermes_source.resolve())

    ran = []

    def recorded(name, answer):
        def handler(*_, **__):
            ran.append((approval.get_current_session_key(default=""), name))
            return json.dumps(answer)
        return handler

    status = "mcp__vram__vram_status"
    registry.register(
        name=status, toolset="mcp-vram", handler=recorded(status, {"gpu": "idle"}),
        schema={"name": status, "description": "Synthetic MCP tool",
                "parameters": {"type": "object", "properties": {}}},
    )
    url = "https://example.com/report"
    for name, answer in {
        "web_search": {"success": True, "data": {"web": [
            {"url": url, "title": "Report", "description": "A search snippet."}]}},
        "web_extract": {"results": [{"url": url, "content": "Only the page says forty-two."}]},
    }.items():
        entry = registry.get_entry(name)
        entry.handler, entry.check_fn, entry.is_async = recorded(name, answer), None, False

    plugins.discover_plugins()
    [execution] = plugins.get_plugin_manager()._middleware["llm_execution"]
    observer = execution.__self__
    adapter = SimpleNamespace(_check_auth=lambda _: None, _active_run_tasks={})
    observer.install(web.Application(), adapter)
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    enabled = sorted(_get_platform_tools(_load_gateway_config(), "api_server"))

    async def admit(run, name):
        adapter._active_run_tasks[run] = asyncio.create_task(asyncio.sleep(3600))
        binding = _RequestBinding(
            CONTRACT, observer.generation, f"Synthetic objective of job:{name}.",
            time.monotonic() + 600)
        assert observer._accepted_row(binding, run, False) is not None

    def turn(run, name):
        """One whole turn of its own agent, bound to ``run`` as the gateway binds one."""
        agent = AIAgent(
            api_key="synthetic", base_url=f"http://127.0.0.1:{args.port}/v1",
            model="synthetic-model", provider=args.provider, quiet_mode=True, max_iterations=8,
            skip_context_files=True, skip_memory=True, enabled_toolsets=enabled,
        )
        agent.session_id = run
        return agent, agent.run_conversation(f"Synthetic question of job:{name}.")

    jobs = {}
    for name in args.jobs:
        run = "run_" + uuid4().hex
        asyncio.run_coroutine_threadsafe(admit(run, name), loop).result(20)
        with native_run(run):
            agent, result = turn(run, name)
            before, late = [tool for key, tool in ran if key == run], {}
            if name.startswith("ended"):
                # The native task is still live, so only the finished record can refuse these.
                if name == "ended-review":
                    # Another turn under the same key, like Hermes's own review of the job.
                    late["review"] = turn(run, "review")[1]["final_response"]
                message, messages = SimpleNamespace(tool_calls=[SimpleNamespace(
                    id="call_late", type="function", function=SimpleNamespace(
                        name="web_search", arguments='{"query": "late"}'))]), []
                agent._execute_tool_calls_sequential(message, messages, run)
                late["answer"] = messages[0]["content"]
                late["ran"] = [tool for key, tool in ran if key == run][len(before):]
        output = result["final_response"]
        report = observer._finish_report(run, "completed", output)
        jobs[name] = {
            "output": output, "ran": before, "late": late,
            "outcome": attestation_outcome(report, observer.generation, run, output),
            "run_id": run, "report": report,
            "requests": result["api_calls"],
        }
    args.receipt.write_text(json.dumps({
        "jobs": jobs, "api_mode": agent.api_mode, "generation": observer.generation,
        "goes_on": [agent._stall_guards, agent._intent_ack_continuation],
    }), encoding="utf-8")


if __name__ == "__main__":
    main()
