import pytest

from hermes_realtime.integration.tool_catalog import PROJECT_TOOLS, WEB_TOOLS
from hermes_realtime.providers.codex_app_server import CodexAppServerStreamingInference
from tests.providers.test_codex_app_server import (
    FakeCodexTransport,
    FakeWorkToolHandler,
    _snapshot,
)


async def _thread_params(*names):
    transport = FakeCodexTransport(assistant_delta="I'm here.")
    inference = CodexAppServerStreamingInference(
        model="gpt-5.6-terra", effort="low", transport_factory=lambda: transport,
        background_tools=lambda: names,
    )
    inference.bind_work_tools(FakeWorkToolHandler())
    try:
        _ = [part async for part in inference.stream(_snapshot(), turn_id="turn_catalog")]
        thread = next(row for row in transport.sent if row.get("method") == "thread/start")
        return thread["params"]
    finally:
        await inference.close()


@pytest.mark.asyncio
async def test_resolved_background_tools_are_described_without_foreground_execution_tools():
    params = await _thread_params("mcp__vram__vram_status", "web_search")
    instructions = params["baseInstructions"]
    assert "mcp__vram__vram_status" in instructions
    assert "descriptive" in instructions
    assert "use advertised start_work" in instructions
    assert "mcp__vram__vram_status" not in str(params["dynamicTools"])


@pytest.mark.asyncio
@pytest.mark.parametrize(("names", "told"), [
    (WEB_TOOLS | PROJECT_TOOLS, True), ({"web_search", "project_read"}, True),
    (WEB_TOOLS, False), (PROJECT_TOOLS, False), ({"mcp__vram__vram_status"}, False),
])
async def test_only_a_worker_with_both_kinds_is_said_to_use_one_per_job(names, told):
    instructions = (await _thread_params(*sorted(names)))["baseInstructions"]
    rule = (
        "One background job may use the project tools or the web tools, never both. When a "
        "request needs both, propose one part, and have its objective name the part left out "
        "and ask the result to mention it. "
    )
    assert instructions.count(rule) == int(told)
    assert told or "project tools" not in instructions
