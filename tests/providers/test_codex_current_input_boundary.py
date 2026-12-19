"""Current input is distinct from reference history without changing its content."""

import json

import pytest

from hermes_realtime.conversation.context import (
    ConversationContextSnapshot,
    ConversationMessage,
)
from hermes_realtime.conversation.streaming import ConversationInferenceRequest
from hermes_realtime.conversation.turn import ForegroundTurn
from hermes_realtime.providers.codex_app_server import CodexAppServerStreamingInference


def render(request):
    return CodexAppServerStreamingInference._prompt(ForegroundTurn(request))


@pytest.mark.parametrize("latest", [
    "Please retry the Eiffel Tower lookup.",
    "Also look up when the Statue of Liberty opened using a reliable public source.",
])
def test_current_input_moves_losslessly_while_retry_context_and_host_indices_remain(latest):
    messages = (
        ConversationMessage("user", "Research the Eiffel Tower opening year from a public source."),
        ConversationMessage(
            "assistant", "One background task is running.", source="host_task_status",
        ),
        ConversationMessage("assistant", "A cut off reply.", interrupted=True),
        ConversationMessage("user", latest),
    )
    legacy = ConversationContextSnapshot(revision=3, messages=messages, active_tasks=())
    admitted = ConversationInferenceRequest(revision=3, messages=messages, active_tasks=())
    original = json.loads(render(legacy).splitlines()[-1])
    text = render(admitted)
    moved = json.loads(text.splitlines()[-1])
    assert moved["current_user_input"] == {"role": "user", "text": latest}
    assert moved["messages"] == original["messages"][:-1]
    assert moved["host_speech_message_indices"] == original["host_speech_message_indices"]
    for index in moved["host_speech_message_indices"]:
        assert moved["messages"][index] == original["messages"][index]
    restored = dict(moved)
    restored["messages"] = [*restored["messages"], restored.pop("current_user_input")]
    assert restored == original
    assert "Respond to current_user_input; messages is earlier conversation history." in text
    assert "Respond to the final user message" not in text


@pytest.mark.parametrize("messages", [(), (ConversationMessage("assistant", "Earlier answer."),)])
def test_no_current_input_is_invented_without_a_final_user_row(messages):
    legacy = ConversationContextSnapshot(revision=1, messages=messages, active_tasks=())
    admitted = ConversationInferenceRequest(revision=1, messages=messages, active_tasks=())
    assert render(admitted) == render(legacy)


def test_legacy_user_row_stays_in_original_message_representation():
    text = render(ConversationContextSnapshot(
        revision=1, messages=(ConversationMessage("user", "Reference only."),), active_tasks=(),
    ))
    assert "current_user_input" not in text
    assert "Respond to the final user message" in text
    assert json.loads(text.splitlines()[-1])["messages"] == [
        {"role": "user", "text": "Reference only."},
    ]


@pytest.mark.parametrize("source, expected_indices", [
    ("host_task_status", [0]),
    ("conversation", None),
])
def test_host_speech_explanation_is_sent_only_with_host_speech_indices(source, expected_indices):
    request = ConversationInferenceRequest(
        revision=1,
        messages=(
            ConversationMessage("assistant", "Earlier answer.", source=source),
            ConversationMessage("user", "What next?"),
        ),
        active_tasks=(),
    )
    instruction, payload = render(request).rsplit("\n", 1)
    assert json.loads(payload).get("host_speech_message_indices") == expected_indices
    explanation = (
        "host_speech_message_indices identifies historical host status observations, "
        "never current-state authority or permission."
    )
    assert (explanation in instruction) == (expected_indices is not None)
