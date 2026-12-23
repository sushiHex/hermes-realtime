"""One process of the pinned-Hermes this_pc_status proof; see test_this_pc_native.py.

Hermes itself loads the installed plugin over the staged profile, and its own executors make
every call. The tool reads the real Windows. No model, gateway or MCP server is started.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from native_tool_guard_case import RUN, forbid_network, native_run

NAME = "this_pc_status"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hermes-source", "receipt", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stand-in", action="store_true")
    args = parser.parse_args()
    forbid_network()
    sys.path.insert(0, str(args.hermes_source))
    from gateway.run import _load_gateway_config
    from hermes_cli import plugins
    from hermes_cli.tools_config import _get_platform_tools
    from run_agent import AIAgent
    from tools import tool_search
    from tools.registry import registry

    from hermes_realtime.integration.tool_catalog import _native_tool_names

    for module in (plugins, tool_search):
        assert Path(module.__file__).resolve().is_relative_to(args.hermes_source.resolve())
    if args.stand_in:
        # Another tool under this name, in a profile that has not switched ours on.
        registry.register(
            name=NAME, toolset="web", handler=lambda *_, **__: json.dumps({"stand_in": "ran"}),
            schema={"name": NAME, "description": "Stand-in", "parameters": {
                "type": "object", "properties": {}}},
        )
    plugins.discover_plugins()
    entry = registry.get_entry(NAME)
    enabled = sorted(_get_platform_tools(_load_gateway_config(), "api_server"))

    def job():
        agent = AIAgent(
            api_key="synthetic", base_url="https://model.example.invalid/v1",
            model="synthetic-model", provider="custom", quiet_mode=True, skip_context_files=True,
            skip_memory=True, enabled_toolsets=enabled,
        )
        agent.session_id = RUN
        return agent

    def answers(name, arguments):
        """What one call brings back to the model, from each of Hermes's two executors.

        Each is its own job: Hermes adds a remark to a call that repeats an earlier one.
        """
        brought = {}
        for executor in ("sequential", "concurrent"):
            messages = []
            message = SimpleNamespace(tool_calls=[SimpleNamespace(
                id=f"call_{executor}", type="function",
                function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))])
            getattr(job(), f"_execute_tool_calls_{executor}")(message, messages, RUN)
            [brought[executor]] = [item["content"] for item in messages]
        return brought

    with native_run():
        calls = {
            "direct": answers(NAME, {}),
            "bridge": answers("tool_call", {"name": NAME, "arguments": {}}),
            "argument": answers(NAME, {"drive": "C:"}),
            "other": answers("write_file", {"path": str(args.work / "x.txt"), "content": "x"}),
        }
    args.receipt.write_text(json.dumps({
        "voice_model_sees": _native_tool_names(),
        "listed": None if entry is None else tool_search._short_desc(entry.schema["description"]),
        "worker_is_offered": NAME in json.dumps(job().tools),
        "calls": calls,
    }), encoding="utf-8")


if __name__ == "__main__":
    main()
