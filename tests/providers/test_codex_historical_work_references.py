"""Historical booleans never export an inventory or change advertised authority."""

import json

import pytest
from test_codex_app_server import FakeCodexTransport, FakeWorkToolHandler

from hermes_realtime.conversation.context import (
    ActiveTaskSummary,
    ConversationContextSnapshot,
    ConversationMessage,
)
from hermes_realtime.conversation.streaming import (
    AcceptedStartInferenceRequest,
    ConversationInferenceRequest,
)
from hermes_realtime.conversation.turn import ForegroundTurn
from hermes_realtime.providers.codex_app_server import CodexAppServerStreamingInference


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "active,retired", [(True, False), (False, True), (True, True), (False, False)],
)
async def test_historical_facts_are_independent_minimal_boolean_references(active, retired):
    transport = FakeCodexTransport()
    inference = CodexAppServerStreamingInference(
        model="unused", effort="low", transport_factory=lambda: transport,
    )
    inference.bind_work_tools(FakeWorkToolHandler())
    request = ConversationInferenceRequest(
        revision=1, messages=(ConversationMessage("user", "Synthetic question"),),
        active_tasks=(ActiveTaskSummary("task_retained", "Synthetic retained objective"),)
        if active else (), retired_start_proposal=retired,
    )
    try:
        [part async for part in inference.stream(request, turn_id="turn_historical_facts")]
    finally:
        await inference.close()
    sent = next(row["params"] for row in transport.sent if row.get("method") == "turn/start")
    prompt = sent["input"][0]["text"]
    payload = json.loads(prompt.splitlines()[-1])
    expected = {}
    if active:
        expected["accepted_work_observed"] = True
    if retired:
        expected["unaccepted_start_proposal_retired_by_this_input"] = True
    if expected:
        assert payload["historical_work_references"] == expected
    else:
        assert "historical_work_references" not in payload
    assert "task_retained" not in prompt
    assert "Synthetic retained objective" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["unbound", "legacy", "private", "ack"])
async def test_historical_facts_are_omitted_without_ordinary_admitted_status_route(kind):
    active = (ActiveTaskSummary("task_retained", "Synthetic retained objective"),)
    messages = (ConversationMessage("user", "Synthetic question"),)
    if kind == "legacy":
        request = ConversationContextSnapshot(revision=1, messages=messages, active_tasks=active)
    elif kind == "ack":
        request = AcceptedStartInferenceRequest(
            revision=1, messages=messages, active_tasks=active, task_id="task_retained",
        )
    else:
        if kind == "private":
            messages = (ConversationMessage("user", r"Research C:\Users\owner\private.txt today."),)
        request = ConversationInferenceRequest(
            revision=1, messages=messages, active_tasks=active, retired_start_proposal=True,
        )
    transport = FakeCodexTransport()
    inference = CodexAppServerStreamingInference(
        model="unused", effort="low", transport_factory=lambda: transport,
    )
    if kind != "unbound":
        inference.bind_work_tools(FakeWorkToolHandler())
    try:
        [part async for part in inference.stream(request, turn_id="turn_historical_omitted")]
    finally:
        await inference.close()
    sent = next(row["params"] for row in transport.sent if row.get("method") == "turn/start")
    assert "historical_work_references" not in sent["input"][0]["text"]


def test_legacy_prompt_cannot_gain_historical_facts_from_a_misbound_status_flag():
    request = ConversationContextSnapshot(
        revision=1, messages=(ConversationMessage("user", "Synthetic question"),),
        active_tasks=(ActiveTaskSummary("task_retained", "Synthetic retained objective"),),
    )
    text = CodexAppServerStreamingInference._prompt(
        ForegroundTurn(request), task_status_available=True,
    )
    assert "historical_work_references" not in text
