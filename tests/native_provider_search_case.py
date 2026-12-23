"""One process of the pinned-Hermes provider search proof; see test_one_kind_native.py.

Hermes itself loads the installed plugin over the staged profile and makes two whole turns on
an xAI route: one for an admitted job and one that belongs to none, like its own review after
a job. The model is a stand-in that the test serves on loopback, the only address allowed.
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

from native_tool_guard_case import OTHER_RUN, RUN, forbid_network, native_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hermes-source", "receipt", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    forbid_network(args.port)
    os.environ["XAI_API_KEY"] = "synthetic"
    sys.path.insert(0, str(args.hermes_source))
    from aiohttp import web
    from gateway.run import _load_gateway_config
    from hermes_cli import plugins
    from hermes_cli.tools_config import _get_platform_tools
    from run_agent import AIAgent

    from hermes_realtime.integration.native_web_evidence import _RequestBinding
    from hermes_realtime.integration.web_evidence_contract import CONTRACT

    assert Path(plugins.__file__).resolve().is_relative_to(args.hermes_source.resolve())
    plugins.discover_plugins()
    [execution] = plugins.get_plugin_manager()._middleware["llm_execution"]
    observer = execution.__self__
    adapter = SimpleNamespace(_check_auth=lambda _: None, _active_run_tasks={})
    observer.install(web.Application(), adapter)
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()

    async def admit():
        adapter._active_run_tasks[RUN] = asyncio.create_task(asyncio.sleep(3600))
        binding = _RequestBinding(
            CONTRACT, observer.generation, "Synthetic objective.", time.monotonic() + 600)
        assert observer._accepted_row(binding, RUN, False) is not None

    asyncio.run_coroutine_threadsafe(admit(), loop).result(20)
    enabled = sorted(_get_platform_tools(_load_gateway_config(), "api_server"))
    answers = {}
    for run in (RUN, OTHER_RUN):
        agent = AIAgent(
            api_key="synthetic", base_url=f"http://127.0.0.1:{args.port}/v1",
            model="synthetic-model", provider="xai", quiet_mode=True, max_iterations=2,
            skip_context_files=True, skip_memory=True, enabled_toolsets=enabled,
        )
        agent.session_id = run
        with native_run(run):
            answers[run] = agent.run_conversation(f"Synthetic question for {run}.")[
                "final_response"]
    row = observer.rows[RUN]
    receipt = {
        "answers": answers, "rows": len(observer.rows),
        "disposition": row["disposition"], "invalid": row["invalid"],
    }
    args.receipt.write_text(json.dumps(receipt), encoding="utf-8")


if __name__ == "__main__":
    main()
