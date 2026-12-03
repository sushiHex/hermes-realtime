"""One-input historical references never retain proposal authority."""

import asyncio
import json
from types import MethodType
from uuid import UUID

import pytest

from hermes_realtime.conversation.commands import ConversationTaskCommandRouter
from hermes_realtime.conversation.context import ConversationMessage
from hermes_realtime.conversation.streaming import ConversationInferenceRequest
from hermes_realtime.conversation.task_proposals import (
    ConversationTaskProposals,
    HostTaskProposalRequest,
)
from hermes_realtime.conversation.turn import ForegroundTurn
from hermes_realtime.conversation.work_tools import WorkCommandAdmission
from hermes_realtime.evidence import CommandDisposition, InputSource
from hermes_realtime.evidence.lifecycle import EvidenceLifecycleOwner


class Surface:
    max_objective_chars = 1024

    def __init__(self):
        self.calls = []

    async def submit_start_command(self, **kwargs):
        self.calls.append(kwargs)
        return WorkCommandAdmission.ADMITTED

    async def submit_cancel_command(self, **kwargs):
        raise AssertionError("no cancellation")

    def natural_cancel_eligible(self, task_id):
        return True


def setup():
    surface = Surface()
    proposals = ConversationTaskProposals(surface=surface, observer=lambda *_: None)
    proposals.bind("participant", 1)
    owner = EvidenceLifecycleOwner(owner_generation=1)
    owner.activate_binding(
        binding_id=str(UUID(int=101, version=4)), binding_generation=1,
        consent_epoch_id=str(UUID(int=102, version=4)),
        logical_session_id=str(UUID(int=103, version=4)),
    )
    router = ConversationTaskCommandRouter(
        surface=surface, observer=lambda *_: None, reserve_observer_capacity=lambda: None,
        task_proposals=proposals, lifecycle_owner=owner.conversation_authority,
        on_command_accepted=lambda _: CommandDisposition.ADMITTED,
    )
    return router, proposals, owner, surface


def final(owner, sequence, source=InputSource.TYPED):
    return owner.mint_final_input(
        source=source, input_incarnation=sequence,
        media_incarnation=7 if source is InputSource.MICROPHONE else None,
        typed_sequence=sequence if source is InputSource.TYPED else None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [InputSource.TYPED, InputSource.MICROPHONE])
async def test_retired_start_reference_is_exact_input_one_shot_without_authority(source):
    router, proposals, owner, surface = setup()
    old = proposals.offer(HostTaskProposalRequest("Synthetic lookup"))
    if source is InputSource.TYPED:
        proposals.typed_input_started(participant="participant", generation=1)
    else:
        proposals.capture_started(participant="participant", generation=1, clean=False)
    incoming = final(owner, 1, source)
    route = router.route if source is InputSource.TYPED else router.route_spoken
    result = await route("How is that lookup going?", incoming)
    authority = result.user_turn_authority
    assert not proposals.has_pending
    assert router.take_retired_start_reference(None) is False
    assert router.take_retired_start_reference(incoming) is False
    assert router.take_retired_start_reference(authority) is True
    assert router.take_retired_start_reference(authority) is False
    assert await proposals.decide(
        participant="participant", generation=1, proposal_id=old.proposal_id,
        objective=old.objective, decision="confirm",
    ) is WorkCommandAdmission.REFUSED
    assert surface.calls == []


def test_retired_start_reference_survives_request_rebuild_only():
    request = ConversationInferenceRequest(
        revision=1, messages=(ConversationMessage("user", "Synthetic question"),),
        active_tasks=(), retired_start_proposal=True,
    )
    assert ForegroundTurn(request).request.retired_start_proposal is True
    assert not hasattr(request.context, "retired_start_proposal")


@pytest.mark.asyncio
@pytest.mark.parametrize("pause_after_capture", [False, True, "before_capture"])
async def test_normal_actions_freeze_reference_for_one_input_only(pause_after_capture, monkeypatch):
    from hermes_realtime.conversation.actions import ConversationUpdateExecutor
    from hermes_realtime.conversation.context import ConversationContextStore
    from hermes_realtime.conversation.foreground import ForegroundTurnCoordinator
    from hermes_realtime.conversation.streaming import StreamingSpeechLoop
    from hermes_realtime.conversation.tasks import ConversationTaskController
    from hermes_realtime.conversation.updates import ConversationUpdateDirector
    from hermes_realtime.conversation.worker import ConversationSessionWorker
    from hermes_realtime.speech import DeliveredSpeechLedger, Transcript
    from tests.conversation.test_actions import MentionPolicy
    from tests.conversation.test_streaming import RecordingPlayback, SegmentSynthesizer
    from tests.conversation.test_updates import ControllerSession
    from tests.conversation.test_worker import FinalOnPushTranscriber, SilenceVad

    router, proposals, owner, surface = setup()
    context = ConversationContextStore()
    requests = []

    class Capture:
        async def stream(self, snapshot, *, turn_id):
            requests.append(snapshot)
            yield "Synthetic reply."

        async def cancel(self, turn_id):
            pass

    speech = StreamingSpeechLoop(
        context=context, foreground=ForegroundTurnCoordinator(), inference=Capture(),
        synthesizer=SegmentSynthesizer(), playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(), task_proposals=proposals,
    )
    controller = ConversationTaskController(
        context=context, session=ControllerSession(), session_id="session_historical",
        id_factory=lambda: "synthetic_reference",
    )
    director = ConversationUpdateDirector(
        context=context, completions=controller, policy=MentionPolicy(),
    )
    actions = ConversationUpdateExecutor(
        director=director, speech=speech,
        retired_start_reference=router.take_retired_start_reference,
    )
    committed = []
    qualification_context = speech._qualification_owner_context
    original_record = type(qualification_context).record_committed_conversation_context_snapshot

    def record(self, value):
        if self is qualification_context:
            committed.append(json.loads(value))
        original_record(self, value)

    monkeypatch.setattr(
        type(qualification_context), "record_committed_conversation_context_snapshot", record,
    )
    worker = ConversationSessionWorker(
        participant_identity="participant", session_generation=1, vad=SilenceVad(),
        stt=FinalOnPushTranscriber(), actions=actions, command_router=router,
        task_proposals=proposals, evidence_lifecycle=owner.conversation_authority,
    )
    worker.start()
    captured, release = asyncio.Event(), asyncio.Event()
    frozen = []
    old_entered, new_entered = asyncio.Event(), asyncio.Event()
    old_release, new_release, old_finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    if pause_after_capture == "before_capture":
        original_respond = actions.respond

        async def queued(self, turn_id, transcript, *args, **kwargs):
            first = transcript.text == "Synthetic input 1"
            (old_entered if first else new_entered).set()
            await (old_release if first else new_release).wait()
            try:
                return await original_respond(turn_id, transcript, *args, **kwargs)
            finally:
                if first:
                    old_finished.set()

        actions.respond = MethodType(queued, actions)
    elif pause_after_capture is True:
        original = speech._respond_with_updates

        async def gated(self, authority, operation, turn_id, transcript, *args, **kwargs):
            frozen.append((transcript.text, kwargs["retired_start_proposal"]))
            if transcript.text == "Synthetic input 1":
                captured.set()
                await release.wait()
            return await original(authority, operation, turn_id, transcript, *args, **kwargs)

        speech._respond_with_updates = MethodType(gated, speech)
    try:
        context.record_user_transcript(Transcript(text="Synthetic lookup", final=True))
        proposals.offer(HostTaskProposalRequest("Synthetic lookup"))
        for sequence in (1, 2):
            if pause_after_capture == "before_capture" and sequence == 2:
                proposals.offer(HostTaskProposalRequest("Synthetic newer lookup"))
            await worker.submit_final_transcript(
                participant_identity="participant", session_generation=1,
                typed_sequence=sequence, text=f"Synthetic input {sequence}",
            )
            if pause_after_capture == "before_capture":
                await asyncio.wait_for((old_entered if sequence == 1 else new_entered).wait(), 2)
                if sequence == 2:
                    old_release.set()
                    await asyncio.wait_for(old_finished.wait(), 2)
                    new_release.set()
                    await worker.wait_for_responses()
            elif pause_after_capture is True and sequence == 1:
                await asyncio.wait_for(captured.wait(), 2)
            else:
                release.set()
                await worker.wait_for_responses()
        expected = (
            {"Synthetic input 1": False, "Synthetic input 2": True}
            if pause_after_capture == "before_capture"
            else {"Synthetic input 1": True, "Synthetic input 2": False}
        )
        assert requests
        for request in requests:
            assert request.retired_start_proposal is expected[request.messages[-1].text]
        assert any(r.messages[-1].text == "Synthetic input 2" for r in requests)
        for value in committed:
            assert value.get("unacceptedStartProposalRetiredByThisInput", False) is expected[
                value["messages"][-1][1]
            ]
        assert len(committed) == len(requests)
        if pause_after_capture is True:
            assert frozen == [("Synthetic input 1", True), ("Synthetic input 2", False)]
        elif pause_after_capture is False:
            assert [r.retired_start_proposal for r in requests] == [True, False]
        assert surface.calls == []
    finally:
        release.set()
        old_release.set()
        new_release.set()
        await worker.close()
        await speech.close()
        await controller.close()


@pytest.mark.asyncio
async def test_older_queued_take_cannot_consume_newer_input_reference():
    router, proposals, owner, surface = setup()
    users = []
    for sequence in (1, 2):
        proposals.offer(HostTaskProposalRequest(f"Synthetic lookup {sequence}"))
        proposals.typed_input_started(participant="participant", generation=1)
        routed = await router.route("Synthetic progress question", final(owner, sequence))
        users.append(routed.user_turn_authority)
    assert router.take_retired_start_reference(users[0]) is False
    assert router.take_retired_start_reference(users[1]) is True
    assert router.take_retired_start_reference(users[1]) is False
    assert surface.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("invalidate", ["typed", "microphone", "bind", "close", "rebind_same"])
async def test_next_onset_or_binding_invalidates_unconsumed_reference(invalidate):
    router, proposals, owner, _ = setup()
    proposals.offer(HostTaskProposalRequest("Synthetic lookup"))
    proposals.typed_input_started(participant="participant", generation=1)
    routed = await router.route("Synthetic progress question", final(owner, 1))
    if invalidate == "typed":
        proposals.typed_input_started(participant="participant", generation=1)
    elif invalidate == "microphone":
        proposals.capture_started(participant="participant", generation=1, clean=True)
    elif invalidate == "bind":
        proposals.bind("other", 2)
    else:
        proposals.close_binding()
        if invalidate == "rebind_same":
            proposals.bind("participant", 1)
    assert router.take_retired_start_reference(routed.user_turn_authority) is False


@pytest.mark.asyncio
async def test_retired_cancel_question_is_not_a_start_proposal_reference():
    router, proposals, owner, surface = setup()
    proposals.offer_cancel(task_id="task_synthetic", objective="Synthetic lookup")
    proposals.typed_input_started(participant="participant", generation=1)
    routed = await router.route("Synthetic progress question", final(owner, 1))
    assert not proposals.has_pending
    assert router.take_retired_start_reference(routed.user_turn_authority) is False
    assert surface.calls == []


@pytest.mark.asyncio
async def test_legacy_unbound_retirement_cannot_create_an_authenticated_reference():
    router, proposals, owner, surface = setup()
    proposals.offer(HostTaskProposalRequest("Synthetic lookup"))
    proposals.typed_input_started(participant="participant", generation=1)
    assert await router.route("Synthetic progress question") is False
    unrelated = owner.decline_to_user(final(owner, 2))
    assert router.take_retired_start_reference(None) is False
    assert router.take_retired_start_reference(unrelated) is False
    assert surface.calls == []


@pytest.mark.parametrize("value", [None, 1, "true", (), []])
def test_retired_reference_is_strict_boolean_even_after_frozen_request_mutation(value):
    request = ConversationInferenceRequest(
        revision=1, messages=(ConversationMessage("user", "Synthetic input"),), active_tasks=(),
    )
    with pytest.raises(TypeError, match="retired_start_proposal"):
        ConversationInferenceRequest(
            revision=1, messages=request.messages, active_tasks=(), retired_start_proposal=value,
        )
    object.__setattr__(request, "retired_start_proposal", value)
    with pytest.raises(TypeError, match="retired_start_proposal"):
        ForegroundTurn(request)


@pytest.mark.asyncio
async def test_confirmation_and_explicit_command_do_not_propagate_retirement():
    router, proposals, owner, surface = setup()
    for sequence, text in ((1, "yes"), (2, "task: Synthetic explicit request")):
        proposals.offer(HostTaskProposalRequest("Synthetic pending proposal"))
        proposals.typed_input_started(participant="participant", generation=1)
        incoming = final(owner, sequence)
        routed = await router.route(text, incoming)
        assert routed.user_turn_authority is None
        assert router.take_retired_start_reference(None) is False
        assert len(surface.calls) == sequence
        assert router._retired_start_input is None


@pytest.mark.asyncio
async def test_reentrant_new_onset_during_retirement_cannot_rebind_old_fact():
    router, proposals, owner, _ = setup()
    proposals.offer(HostTaskProposalRequest("Synthetic lookup"))
    proposals.typed_input_started(participant="participant", generation=1)

    def observe(kind, data):
        if kind == "task_proposal" and data["status"] == "retired":
            proposals.typed_input_started(participant="participant", generation=1)

    proposals._observer = observe
    routed = await router.route("Synthetic progress question", final(owner, 1))
    assert router._retired_start_input is None
    assert router.take_retired_start_reference(routed.user_turn_authority) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_missing", [False, True])
async def test_rejected_foreign_input_cannot_leave_an_authenticated_reference(owner_missing):
    from hermes_realtime.evidence import ReservationError

    router, proposals, _, _ = setup()
    _, _, foreign, _ = setup()
    if owner_missing:
        router._lifecycle_owner = None
    proposals.offer(HostTaskProposalRequest("Synthetic lookup"))
    proposals.typed_input_started(participant="participant", generation=1)
    incoming = final(foreign, 1)
    with pytest.raises(RuntimeError if owner_missing else ReservationError):
        await router.route("Synthetic progress question", incoming)
    user = foreign.decline_to_user(incoming)
    assert router.take_retired_start_reference(user) is False


@pytest.mark.asyncio
async def test_rejected_command_clears_reference_without_dispatch():
    router, proposals, owner, surface = setup()
    proposals.offer(HostTaskProposalRequest("Synthetic lookup"))
    proposals.typed_input_started(participant="participant", generation=1)
    routed = await router.route("task:", final(owner, 1))
    assert routed.user_turn_authority is None
    assert router._retired_start_input is None
    assert surface.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("owner_generation", 2), ("binding_id", str(UUID(int=401, version=4))),
        ("binding_generation", 2), ("consent_epoch_id", str(UUID(int=402, version=4))),
        ("logical_session_id", str(UUID(int=403, version=4))),
        ("utterance_id", str(UUID(int=404, version=4))),
        ("input_incarnation", 2), ("typed_sequence", 2),
    ],
)
async def test_all_common_input_fields_bind_the_reference_and_mismatch_preserves_it(field, value):
    from dataclasses import fields

    from hermes_realtime.evidence.lifecycle import _mint_capability

    router, proposals, owner, _ = setup()
    proposals.offer(HostTaskProposalRequest("Synthetic lookup"))
    proposals.typed_input_started(participant="participant", generation=1)
    routed = await router.route("Synthetic progress question", final(owner, 1))
    authority = routed.user_turn_authority
    attributes = {f.name: getattr(authority, f.name) for f in fields(authority)}
    attributes[field] = value
    different = _mint_capability(type(authority), **attributes)
    assert router.take_retired_start_reference(different) is False
    assert router.take_retired_start_reference(authority) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [1, "true", None])
async def test_invalid_callback_reference_cannot_open_response_and_releases_reservation(value):
    from hermes_realtime.conversation.actions import ConversationUpdateExecutor
    from hermes_realtime.conversation.context import ConversationContextStore
    from hermes_realtime.conversation.foreground import ForegroundTurnCoordinator
    from hermes_realtime.conversation.streaming import StreamingSpeechLoop
    from hermes_realtime.conversation.tasks import ConversationTaskController
    from hermes_realtime.conversation.updates import ConversationUpdateDirector
    from hermes_realtime.speech import DeliveredSpeechLedger, Transcript
    from tests.conversation.test_actions import MentionPolicy, RecordingInference
    from tests.conversation.test_streaming import RecordingPlayback, SegmentSynthesizer
    from tests.conversation.test_updates import ControllerSession

    context = ConversationContextStore()
    inference = RecordingInference()
    speech = StreamingSpeechLoop(
        context=context, foreground=ForegroundTurnCoordinator(), inference=inference,
        synthesizer=SegmentSynthesizer(), playback=RecordingPlayback(),
        ledger=DeliveredSpeechLedger(),
    )
    controller = ConversationTaskController(
        context=context, session=ControllerSession(), session_id="session_historical",
        id_factory=lambda: "synthetic_reference",
    )
    director = ConversationUpdateDirector(
        context=context, completions=controller, policy=MentionPolicy(),
    )
    if value is not None:
        with pytest.raises(TypeError):
            ConversationUpdateExecutor(
                director=director, speech=speech, retired_start_reference=value,
            )
        assert speech._update_action_owner is None
    actions = ConversationUpdateExecutor(
        director=director, speech=speech, retired_start_reference=lambda _: value,
    )
    started = []
    original = speech._begin_update_operation

    def begin(self, *args, **kwargs):
        started.append(True)
        return original(*args, **kwargs)

    speech._begin_update_operation = MethodType(begin, speech)
    actions.start()
    try:
        with pytest.raises(TypeError):
            await actions.respond(
                "turn_invalid_reference", Transcript(text="Synthetic input", final=True),
            )
        assert started == []
        assert inference.requests == []
        assert actions._operation_scheduler.active_count == 0
    finally:
        await actions.close()
        await speech.close()
        await controller.close()
