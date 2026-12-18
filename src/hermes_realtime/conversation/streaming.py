"""Provider-neutral incremental inference-to-speech foreground loop."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable
from uuid import uuid4

from hermes_realtime._qualification import (
    _current_qualification_checkpoint_channel,
    _current_qualification_owner_context,
)
from hermes_realtime.evidence import (
    AppendDisposition,
    ConversationOperationReservation,
    EvidenceAdmissionControllerV1,
    EvidenceAdmissionViewV1,
    EvidenceTurnLease,
    ProactiveTurnAuthorityV1,
    TerminalReason,
    TurnKind,
)
from hermes_realtime.memory import BuiltinMemorySnapshot
from hermes_realtime.production_observation import (
    CloseResultV1,
    CloseStageV1,
    _ProductionObservationRecorderV1,
)
from hermes_realtime.speech import (
    AudioFrame,
    DeliveredSpeechLedger,
    DurationBoundedSynthesizer,
    SpeechChunk,
    SpeechPlayback,
    SpeechTurnCounts,
    StreamingSynthesizer,
    Transcript,
)

from .context import (
    AssistantSegmentKey,
    AssistantTextAdmission,
    ConversationContextSnapshot,
    ConversationContextStore,
)
from .foreground import (
    ForegroundPublication,
    ForegroundTurnCoordinator,
    ForegroundTurnLease,
)
from .natural_cancel import (
    CANCEL_NOT_ACCEPTED,
    CANCEL_TARGET_ENDED,
    MAX_CANCEL_CHOICES,
    CancelChoice,
    HostCancelRequest,
    NaturalCancellation,
    cancel_choice_label,
    distinguishable,
    unaccepted_cancel_speech,
)
from .task_proposals import (
    ConversationTaskProposals,
    HostTaskProposalRequest,
    TaskProposal,
    cancel_readback,
    unaccepted_start_speech,
)
from .task_status import HostSpeechRequest, TaskStatusSnapshot
from .tasks import TaskTerminalOutcome
from .updates import UpdateDecision, UpdateDecisionKind
from .work_tools import WorkCancelResult, _validate_identifier, _validate_task_id

_MAX_SEGMENT_CHARS_LIMIT = 65_536
_MAX_SEGMENTS_LIMIT = 4096
_MAX_PROMPT_UPDATES = 16
_MAX_IDLE_FLOOR_LISTENERS = 4
_MIN_INITIAL_SEGMENT_CHARS = 32
DEFAULT_MAX_RESPONSE_SEGMENTS = 256

_PublicValue = str | int | bool | None
_Observer = Callable[[str, dict[str, _PublicValue]], None]
_LOGGER = logging.getLogger(__name__)


def _validate_frozen_cancel(frozen: str | tuple[str, ...]) -> None:
    """A sole target, or two to four distinct exact task identities."""
    if type(frozen) is str:
        _validate_task_id(frozen)
        return
    if type(frozen) is not tuple or not 2 <= len(frozen) <= MAX_CANCEL_CHOICES:
        raise ValueError("a frozen cancel offer is one task or two to four tasks")
    for task_id in frozen:
        _validate_task_id(task_id)
    if len(set(frozen)) != len(frozen):
        raise ValueError("a frozen cancel offer names each task once")

MODEL_OUTPUT_REFUSAL_CATEGORIES = frozenset({
    "call_imitation",
    "unverified_claim",
    "unverified_lookup_claim",
    "unexpected_native_calls",
    "unadvertised",
    "duplicate_keys",
    "decision_json",
    "decision_schema",
    "reply_type",
    "reply_blank",
    "reply_length",
    "reply_unicode",
    "objective_type",
    "objective_blank",
    "objective_length",
    "objective_unicode",
})


class ModelOutputRefused(Exception):
    """A provider guard refused model output; the turn fails, the binding continues.

    ``category`` comes from a closed set, never model prose. Only this exact type
    is non-terminal: subclasses, exception groups and replacing cleanup failures
    keep their terminal semantics (#470).
    """

    def __init__(self, category: str) -> None:
        if type(category) is not str:
            raise TypeError("model output refusal category must be an exact built-in string")
        if category not in MODEL_OUTPUT_REFUSAL_CATEGORIES:
            raise ValueError("model output refusal category is not allowlisted")
        self.category = category
        super().__init__("model output refused: " + category)


def _is_cancellation_only(error: BaseException) -> bool:
    if isinstance(error, asyncio.CancelledError):
        return True
    if isinstance(error, BaseExceptionGroup):
        return all(_is_cancellation_only(child) for child in error.exceptions)
    return False


@dataclass(frozen=True, slots=True)
class _PrefetchedSpeech:
    publication: ForegroundPublication
    chunk: SpeechChunk
    segment_text_offset_utf16: int | None
    synthesis_attempt_id: str
    segment: AssistantSegmentKey
    heard_text: str | None


@dataclass(slots=True)
class _TerminalEvidenceState:
    counts: SpeechTurnCounts | None = None
    ledger_close_failed: bool = False
    generated_segment_count: int = 0
    committed_conversation_context_snapshot: bytes | None = None


def _committed_conversation_context_snapshot_bytes(
    *,
    revision: int,
    messages: tuple[tuple[str, str] | tuple[str, str, bool], ...],
    active_tasks: tuple[tuple[str, str], ...],
    terminal_task_count: int,
    updates: tuple[tuple[int, str, str, str], ...] = (),
    memory: BuiltinMemorySnapshot | None = None,
    host_speech_message_indices: tuple[int, ...] = (),
    recent_task_results: tuple[tuple[str, str, str, str], ...] = (),
    retired_start_proposal: bool = False,
) -> bytes:
    """Encode the internal snapshot supplied to an adapter for content-free observation.

    Provider rendering may omit fields; this is not the model-visible prompt.
    An interrupted assistant row carries a trailing ``True``; other rows are pairs.
    """

    payload: dict[str, object] = {
        "activeTasks": active_tasks,
        "messages": messages,
        "revision": revision,
        "terminalTaskCount": terminal_task_count,
        "updates": updates,
    }
    if recent_task_results:
        payload["recentTaskResults"] = recent_task_results
    if retired_start_proposal:
        payload["unacceptedStartProposalRetiredByThisInput"] = True
    if host_speech_message_indices:
        payload["hostSpeechMessageIndices"] = host_speech_message_indices
    if memory is not None:
        memory_bytes = json.dumps(
            {"memory": memory.memory, "user": memory.user, "truncated": memory.truncated},
            ensure_ascii=False, separators=(",", ":"), sort_keys=True,
        ).encode("utf-8")
        payload["memory"] = {
            "bytes": len(memory_bytes), "sha256": hashlib.sha256(memory_bytes).hexdigest(),
        }
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True,
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class _PrefetchedPublicationEnd:
    publication: ForegroundPublication


_PrefetchedItem = _PrefetchedSpeech | _PrefetchedPublicationEnd


@dataclass(frozen=True, slots=True)
class _ReplaySegment:
    text: str
    confirmed_chunk_count: int
    presentation_turn_id: str
    presentation_turn_generation: int
    presentation_segment_id: str
    source: str = "conversation"


@dataclass(frozen=True, slots=True)
class _ResumableSpeech:
    source_turn_id: str
    segments: tuple[_ReplaySegment, ...]
    replay_of_evidence_turn_id: str | None = None
    replay_generation: int | None = None
    source_binding_id: str | None = None
    source_binding_generation: int | None = None
    source_logical_session_id: str | None = None


@dataclass(frozen=True, slots=True)
class _ReplayIdentity:
    replay_of_evidence_turn_id: str
    replay_generation: int
    source_binding_id: str
    source_binding_generation: int
    source_logical_session_id: str


@dataclass(frozen=True, slots=True)
class _ForegroundInterruptionAuthority:
    owner: object
    revision: int
    consumer: asyncio.Task[None]


@dataclass(frozen=True, slots=True)
class _RevokedForegroundOwner:
    consumer: asyncio.Task[None]
    lease: ForegroundTurnLease
    turn_id: str
    generated: list[ForegroundPublication]
    delivered: set[int]
    delivered_chunks: dict[int, int]
    replay_presentations: dict[int, _ReplaySegment]
    revision: int
    preserve_resumable: bool
    replay_identity: _ReplayIdentity | None


@dataclass(frozen=True, slots=True)
class ConversationPromptUpdate:
    """One framed model input claimed for a genuine user turn."""

    sequence: int
    task_id: str
    status: str
    text: str

    def __post_init__(self) -> None:
        if type(self.sequence) is not int:
            raise TypeError("sequence must be an exact integer")
        if type(self.task_id) is not str:
            raise TypeError("task_id must be an exact built-in string")
        if type(self.status) is not str:
            raise TypeError("status must be an exact built-in string")
        if type(self.text) is not str:
            raise TypeError("text must be an exact built-in string")
        if self.status == "completed":
            completion = TaskTerminalOutcome(
                task_id=self.task_id,
                status=self.status,
                summary="validated",
            )
        else:
            completion = TaskTerminalOutcome(
                task_id=self.task_id,
                status=self.status,
                reason="validated",
            )
        decision = UpdateDecision(
            sequence=self.sequence,
            completion=completion,
            kind=UpdateDecisionKind.MENTION_NEXT.value,
            text=self.text,
        )
        object.__setattr__(self, "sequence", decision.sequence)
        object.__setattr__(self, "task_id", decision.task_id)
        object.__setattr__(self, "status", decision.status)
        assert decision.text is not None
        object.__setattr__(self, "text", decision.text)


@dataclass(frozen=True, slots=True)
class ConversationInferenceRequest(ConversationContextSnapshot):
    """Immutable context snapshot plus separately framed proactive updates.

    ``cancel_offered`` records that the host froze the one active task as this turn's
    natural cancel target; the target itself stays with the host. ``cancel_choices``
    instead offers each of several frozen running tasks, in order, as a label the model may
    nominate for the host to confirm with the user; task identities stay with the host.
    """

    updates: tuple[ConversationPromptUpdate, ...] = ()
    cancel_offered: bool = False
    cancel_choices: tuple[CancelChoice, ...] = ()
    retired_start_proposal: bool = False

    def __post_init__(self) -> None:
        ConversationContextSnapshot.__post_init__(self)
        if type(self.retired_start_proposal) is not bool:
            raise TypeError("retired_start_proposal must be an exact boolean")
        if type(self.cancel_offered) is not bool:
            raise TypeError("cancel_offered must be an exact boolean")
        if self.cancel_offered and len(self.active_tasks) != 1:
            raise ValueError("a natural cancel is offered only with exactly one active task")
        if type(self.cancel_choices) is not tuple or any(
            type(choice) is not CancelChoice for choice in self.cancel_choices
        ):
            raise TypeError("cancel choices must be an exact tuple of CancelChoice values")
        if self.cancel_choices:
            if self.cancel_offered:
                raise ValueError("a request offers the sole cancel or choices, never both")
            if not 2 <= len(self.cancel_choices) <= MAX_CANCEL_CHOICES:
                raise ValueError("cancel choices are offered only for two to four tasks")
            expected = tuple(
                CancelChoice(cancel_choice_label(index), task.objective)
                for index, task in enumerate(self.active_tasks, start=1)
            )
            if self.cancel_choices != expected:
                raise ValueError("cancel choices must label exactly the active tasks in order")
        if type(self.updates) is not tuple:
            raise TypeError("inference request updates must be an exact tuple")
        if len(self.updates) > _MAX_PROMPT_UPDATES:
            raise ValueError("inference request update capacity exceeded")
        updates = tuple(
            ConversationPromptUpdate(
                sequence=update.sequence,
                task_id=update.task_id,
                status=update.status,
                text=update.text,
            )
            for update in self.updates
            if type(update) is ConversationPromptUpdate
        )
        if len(updates) != len(self.updates):
            raise TypeError("inference request must contain exact ConversationPromptUpdate values")
        object.__setattr__(self, "updates", updates)

    @property
    def context(self) -> ConversationContextSnapshot:
        return ConversationContextSnapshot(
            revision=self.revision,
            messages=self.messages,
            active_tasks=self.active_tasks,
            terminal_task_count=self.terminal_task_count,
            memory=self.memory,
            recent_task_results=self.recent_task_results,
        )


@dataclass(frozen=True, slots=True)
class AcceptedStartInferenceRequest(ConversationContextSnapshot):
    """A dedicated tool-free response for an already accepted active task."""

    task_id: str = ""

    def __post_init__(self) -> None:
        ConversationContextSnapshot.__post_init__(self)
        _validate_task_id(self.task_id)
        if sum(
            task.task_id == self.task_id for task in self.active_tasks
        ) != 1:
            raise ValueError("accepted start must match one active task")


@dataclass(frozen=True, slots=True)
class AcceptedCancelInferenceRequest(ConversationContextSnapshot):
    """A dedicated tool-free response for an accepted, not yet finished, cancellation."""

    task_id: str = ""

    def __post_init__(self) -> None:
        ConversationContextSnapshot.__post_init__(self)
        _validate_task_id(self.task_id)
        if sum(
            task.task_id == self.task_id for task in self.active_tasks
        ) != 1:
            raise ValueError("accepted cancel must match one active task")


@runtime_checkable
class _AsyncClosable(Protocol):
    async def aclose(self) -> None: ...


class StreamingInference(Protocol):
    """Produce bounded foreground text segments from one immutable snapshot."""

    def stream(
        self,
        snapshot: ConversationContextSnapshot,
        *,
        turn_id: str,
    ) -> AsyncIterator[str | HostSpeechRequest | HostTaskProposalRequest | HostCancelRequest]: ...

    async def cancel(self, turn_id: str) -> None: ...


@dataclass(frozen=True, slots=True, eq=False)
class _UpdateSpeechAuthority:
    """Opaque capability held by the sole proactive update executor."""


@dataclass(frozen=True, slots=True, eq=False)
class _UpdateSpeechOperation:
    """Opaque delivery-proof scope for one proactive speech operation."""


@dataclass(slots=True)
class _IdleFloorRefusal:
    """The voice state observed when an idle attempt was refused by a floor hold."""

    held_by_voice: bool | None = None


class StreamingSpeechLoop:
    """Stream final user turns through inference, synthesis, and playback."""

    def __init__(
        self,
        *,
        context: ConversationContextStore,
        foreground: ForegroundTurnCoordinator,
        inference: StreamingInference,
        synthesizer: StreamingSynthesizer,
        playback: SpeechPlayback,
        ledger: DeliveredSpeechLedger,
        evidence_admission: EvidenceAdmissionControllerV1 | EvidenceAdmissionViewV1 | None = None,
        evidence_resolver: Callable[
            [],
            tuple[
                object | None,
                EvidenceAdmissionControllerV1 | EvidenceAdmissionViewV1 | None,
            ],
        ]
        | None = None,
        production_observation_recorder: _ProductionObservationRecorderV1 | None = None,
        observer: _Observer | None = None,
        task_status: Callable[[], TaskStatusSnapshot] | None = None,
        task_proposals: ConversationTaskProposals | None = None,
        task_cancellation: NaturalCancellation | None = None,
        max_segment_chars: int = 4096,
        max_segments: int = DEFAULT_MAX_RESPONSE_SEGMENTS,
        cleanup_timeout_seconds: float = 1.0,
        max_speech_chunk_duration_seconds: float | None = None,
    ) -> None:
        if observer is not None and not callable(observer):
            raise TypeError("observer must be callable")
        if task_cancellation is not None and not (
            callable(getattr(task_cancellation, "natural_cancel_target", None))
            and callable(getattr(task_cancellation, "cancel_work", None))
        ):
            raise TypeError("task_cancellation must provide natural_cancel_target and cancel_work")
        if (
            evidence_admission is not None
            and type(evidence_admission)
            not in (EvidenceAdmissionControllerV1, EvidenceAdmissionViewV1)
        ):
            raise TypeError("evidence_admission must be an exact admission surface or None")
        if evidence_resolver is not None and not callable(evidence_resolver):
            raise TypeError("evidence_resolver must be callable or None")
        if (
            production_observation_recorder is not None
            and type(production_observation_recorder) is not _ProductionObservationRecorderV1
        ):
            raise TypeError("production observation recorder must be exact or None")
        if type(max_segment_chars) is not int:
            raise TypeError("max_segment_chars must be an exact integer")
        if max_segment_chars <= 0:
            raise ValueError("max_segment_chars must be positive")
        if max_segment_chars > _MAX_SEGMENT_CHARS_LIMIT:
            raise ValueError("max_segment_chars exceeds supported maximum")
        if type(max_segments) is not int:
            raise TypeError("max_segments must be an exact integer")
        if max_segments <= 0:
            raise ValueError("max_segments must be positive")
        if max_segments > _MAX_SEGMENTS_LIMIT:
            raise ValueError("max_segments exceeds supported maximum")
        if type(cleanup_timeout_seconds) not in (int, float):
            raise TypeError("cleanup_timeout_seconds must be an exact number")
        if not math.isfinite(cleanup_timeout_seconds) or cleanup_timeout_seconds <= 0:
            raise ValueError("cleanup_timeout_seconds must be finite and positive")
        self._task_status = task_status
        self._task_proposals = task_proposals
        self._task_cancellation = task_cancellation
        self._context = context
        self._foreground = foreground
        self._inference = inference
        self._synthesizer = (
            synthesizer
            if max_speech_chunk_duration_seconds is None
            else DurationBoundedSynthesizer(
                synthesizer,
                max_duration_seconds=max_speech_chunk_duration_seconds,
            )
        )
        self._playback = playback
        self._ledger = ledger
        self._evidence_admission = evidence_admission
        self._evidence_resolver = evidence_resolver
        self._production_observation_recorder = production_observation_recorder
        # Raw qualification text may flow only through this internal owner
        # context capability.  Public construction has no trace injection.
        self._qualification_owner_context = _current_qualification_owner_context()
        self._qualification_checkpoint_channel = _current_qualification_checkpoint_channel()
        self._observer = observer
        self._max_segment_chars = max_segment_chars
        self._max_segments = max_segments
        self._cleanup_timeout_seconds = float(cleanup_timeout_seconds)
        self._lifecycle_lock = asyncio.Lock()
        self._closed = False
        self._active_turn_id: str | None = None
        self._active_lease: ForegroundTurnLease | None = None
        self._active_consumer: asyncio.Task[None] | None = None
        self._active_generated_segments: list[ForegroundPublication] | None = None
        self._active_delivered_sequences: set[int] | None = None
        self._active_delivered_chunk_counts: dict[int, int] | None = None
        self._active_replay_presentations: dict[int, _ReplaySegment] | None = None
        self._active_preserve_resumable_on_cancel: bool | None = None
        self._active_replay_identity: _ReplayIdentity | None = None
        self._active_evidence_lease: EvidenceTurnLease | None = None
        self._resumable_cleanup_count = 0
        self._authority_revision = 0
        self._priority_admissions = 0
        # Bindings whose user utterance is in progress: the idle floor is busy (#631).
        self._response_floor_holds: set[ConversationOperationReservation] = set()
        self._voice_activity_holds = 0
        # Monotonic: a refusal overlapping any onset was a refusal for the voice (#631).
        self._idle_floor_listeners: list[Callable[[], None]] = []
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self._cleanup_settlement_lock = asyncio.Lock()
        self._close_operation: asyncio.Task[None] | None = None
        self._resumable_speech: _ResumableSpeech | None = None
        self._resume_sequence = 0
        self._provider_cleanup_tasks: set[asyncio.Task[None]] = set()
        self._update_action_owner: object | None = None
        self._update_speech_authority: _UpdateSpeechAuthority | None = None
        self._update_operations: dict[
            int,
            tuple[_UpdateSpeechOperation, str, bool],
        ] = {}

    @property
    def active_turn_id(self) -> str | None:
        return self._active_turn_id

    def _capture_interruption_authority(
        self, turn_id: str,
    ) -> _ForegroundInterruptionAuthority | None:
        consumer = self._active_consumer
        if (
            self._closed or self._active_turn_id != turn_id
            or consumer is None or consumer.done()
        ):
            return None
        return _ForegroundInterruptionAuthority(self, self._authority_revision, consumer)

    def _interruption_settled_naturally(self, authority: object) -> bool:
        # Successful consumption includes producer, playback and ledger settlement.
        # Every stop, replacement and failure invalidates the captured revision.
        return (
            type(authority) is _ForegroundInterruptionAuthority
            and authority.owner is self
            and not self._closed
            and authority.revision == self._authority_revision
            and authority.consumer.done()
            and not authority.consumer.cancelled()
            and authority.consumer.exception() is None
        )

    def _resolve_evidence_admission(
        self,
    ) -> EvidenceAdmissionControllerV1 | EvidenceAdmissionViewV1 | None:
        resolver = self._evidence_resolver
        if resolver is None:
            return self._evidence_admission
        _lifecycle, admission = resolver()
        if admission is not None and type(admission) not in (
            EvidenceAdmissionControllerV1,
            EvidenceAdmissionViewV1,
        ):
            raise TypeError("evidence resolver returned a non-exact admission surface")
        return admission

    def _observe_committed_conversation_context_snapshot(
        self,
        committed_conversation_context_snapshot: bytes | None,
    ) -> None:
        recorder = self._production_observation_recorder
        if recorder is None or committed_conversation_context_snapshot is None:
            return
        recorder.record_context_committed()

    def _observe_terminal_settlement(
        self,
        evidence: EvidenceAdmissionControllerV1 | EvidenceAdmissionViewV1,
        lease: EvidenceTurnLease,
        settlement_disposition: AppendDisposition,
    ) -> bool:
        if settlement_disposition is not AppendDisposition.ADMITTED:
            return False
        recorder = self._production_observation_recorder
        if recorder is None:
            return False
        outcome = evidence.settled_terminal_outcome(lease)
        if outcome is None:
            return False
        recorder.record_terminal_settled(
            terminal_disposition=outcome.terminal_disposition,
            terminal_reason=outcome.terminal_reason,
            context_committed=outcome.context_committed,
        )
        return outcome.context_committed

    @staticmethod
    def _typed_input_metadata(typed_input: tuple[int, int] | None) -> dict[str, int]:
        if typed_input is None:
            return {}
        return {"inputSequence": typed_input[0], "bindingGeneration": typed_input[1]}

    def _notify_completion_advisory(
        self, *, turn_id: str, turn_generation: int,
        typed_input: tuple[int, int] | None = None,
    ) -> None:
        """Keep advisory projection failure outside authoritative settlement."""

        observer = self._observer
        if observer is None:
            return
        try:
            observer(
                "assistant_turn_completed",
                {"turnId": turn_id, "turnGeneration": turn_generation,
                 **self._typed_input_metadata(typed_input)},
            )
        except Exception:
            _LOGGER.warning("assistant completion observer failed", exc_info=True)

    def _eligible_replay_identity(self) -> _ReplayIdentity | None:
        resumable = self._resumable_speech
        if (
            resumable is None
            or resumable.replay_of_evidence_turn_id is None
            or resumable.replay_generation is None
            or resumable.source_binding_id is None
            or resumable.source_binding_generation is None
            or resumable.source_logical_session_id is None
        ):
            return None
        return _ReplayIdentity(
            replay_of_evidence_turn_id=resumable.replay_of_evidence_turn_id,
            replay_generation=resumable.replay_generation,
            source_binding_id=resumable.source_binding_id,
            source_binding_generation=resumable.source_binding_generation,
            source_logical_session_id=resumable.source_logical_session_id,
        )

    async def respond(self, turn_id: str, transcript: Transcript) -> None:
        """Run one final transcript until its incremental speech is delivered."""

        self._validate_transcript(transcript)
        # Final-input admission: freeze before the first suspension.
        cancel_target = self.freeze_natural_cancel_target()
        self._priority_admissions += 1
        try:
            await self._run_turn(
                turn_id,
                transcript=transcript,
                announcement=None,
                updates=(),
                update_operation=None,
                cancel_target=cancel_target,
            )
        finally:
            self._priority_admissions -= 1

    def freeze_natural_cancel_target(self) -> str | tuple[str, ...] | None:
        """Read the natural cancel offer at final-input admission; never later.

        The answer is the one sole target; or the exact set of several running tasks a
        confirmed cancel may nominate, offered only where a proposal owner can confirm it;
        or ``None``. The caller passes it, unchanged, to the turn it admits. The producer
        only checks it again; it never resolves a target of its own.
        """
        owner = self._task_cancellation
        if owner is None:
            return None
        target = owner.natural_cancel_target()
        if target is not None:
            _validate_task_id(target)
            return target
        candidates = getattr(owner, "natural_cancel_candidates", None)
        if not callable(candidates):
            return None
        frozen: object = candidates(MAX_CANCEL_CHOICES)
        if frozen is None:
            return None
        if type(frozen) is not tuple:
            raise TypeError("cancel candidates must be an exact tuple or None")
        candidate_ids = tuple(str(task_id) for task_id in frozen)
        if candidate_ids != frozen:
            raise TypeError("cancel candidates must be exact task identities")
        _validate_frozen_cancel(candidate_ids)
        return candidate_ids

    async def record_user_input(self, transcript: Transcript) -> None:
        """Record one final user input that starts no turn, such as an explicit command.

        Rows keep heard order: live speech is settled first, as typed input
        already settles it, so the user row can never displace an open
        assistant row.
        """

        self._validate_transcript(transcript)
        while True:
            async with self._lifecycle_lock:
                if self._closed:
                    raise RuntimeError("streaming speech loop is closed")
                if not self.foreground_active and not self._cleanup_tasks:
                    self._context.record_user_transcript(transcript)
                    return
                self._authority_revision += 1
                self._revoke_active_locked(terminal_reason=TerminalReason.STOP_SPEAKING)
            await self._settle_owned_cleanups()

    async def announce(
        self,
        turn_id: str,
        text: str,
        *,
        floor_refusal: _IdleFloorRefusal | None = None,
    ) -> bool:
        """Speak one fixed announcement when the floor is idle, as heard context.

        Returns False without speaking while any speech, an idle mention
        included, owns the floor: an announcement never replaces live speech.
        """

        return await self._run_turn(
            turn_id,
            transcript=None,
            announcement=text,
            updates=(),
            update_operation=None,
            idle_only=True,
            floor_refusal=floor_refusal,
            preserve_resumable_on_cancel=False,
            yield_to_live_speech=True,
        )

    async def resume_interrupted(
        self,
        evidence_lease: EvidenceTurnLease | None = None,
    ) -> bool:
        """Replay unconfirmed generated segments without another inference call."""

        if evidence_lease is not None and type(evidence_lease) is not EvidenceTurnLease:
            raise TypeError("evidence_lease must be exact or None")
        async with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("streaming speech loop is closed")
            resumable = self._resumable_speech
            if resumable is None:
                return False
            self._resume_sequence += 1
            turn_id = f"resume_{self._resume_sequence:016x}"
        self._priority_admissions += 1
        try:
            return await self._run_turn(
                turn_id,
                transcript=None,
                announcement=None,
                segments=resumable.segments,
                updates=(),
                update_operation=None,
                record_generation=False,
                preserve_resumable=True,
                expected_resumable=resumable,
                replay_identity=(
                    None
                    if resumable.replay_of_evidence_turn_id is None
                    or resumable.replay_generation is None
                    or resumable.source_binding_id is None
                    or resumable.source_binding_generation is None
                    or resumable.source_logical_session_id is None
                    else _ReplayIdentity(
                        replay_of_evidence_turn_id=resumable.replay_of_evidence_turn_id,
                        replay_generation=resumable.replay_generation + 1,
                        source_binding_id=resumable.source_binding_id,
                        source_binding_generation=resumable.source_binding_generation,
                        source_logical_session_id=resumable.source_logical_session_id,
                    )
                ),
                evidence_lease=evidence_lease,
            )
        finally:
            self._priority_admissions -= 1

    async def close_resume_window(self) -> None:
        """Drop interrupted speech once the interrupting input has resolved.

        Only an abandoned utterance resumes interrupted speech. Once the input yields a
        final, the window is closed; keeping the suffix would only hold idle speech back.
        """

        # A revocation that preserves its suffix captures it in cleanup; wait those out so
        # none can capture again after the window is closed.
        while True:
            async with self._lifecycle_lock:
                if not self._resumable_cleanup_count:
                    self._resumable_speech = None
                    return
            await self._settle_owned_cleanups()

    def _bind_update_executor(self, owner: object) -> _UpdateSpeechAuthority:
        if owner is None:
            raise TypeError("update action owner must not be None")
        if self._update_action_owner is None:
            authority = _UpdateSpeechAuthority()
            self._update_action_owner = owner
            self._update_speech_authority = authority
            return authority
        if self._update_action_owner is not owner:
            raise RuntimeError("streaming speech loop already has an update executor")
        assert self._update_speech_authority is not None
        return self._update_speech_authority

    async def _respond_with_updates(
        self,
        authority: _UpdateSpeechAuthority,
        operation: _UpdateSpeechOperation,
        turn_id: str,
        transcript: Transcript,
        updates: tuple[UpdateDecision, ...],
        evidence_lease: EvidenceTurnLease | None = None,
        *, typed_input: tuple[int, int] | None = None,
        cancel_target: str | tuple[str, ...] | None = None,
        retired_start_proposal: bool = False,
    ) -> None:
        self._require_update_authority(authority)
        self._require_update_operation(operation, turn_id)
        if evidence_lease is not None and type(evidence_lease) is not EvidenceTurnLease:
            raise TypeError("evidence_lease must be exact or None")
        self._validate_transcript(transcript)
        if cancel_target is not None:
            _validate_frozen_cancel(cancel_target)
        prompt_updates = self._prompt_updates(updates)
        self._priority_admissions += 1
        try:
            await self._run_turn(
                turn_id,
                transcript=transcript,
                announcement=None,
                updates=prompt_updates,
                update_operation=operation,
                evidence_lease=evidence_lease,
                typed_input=typed_input,
                cancel_target=cancel_target,
                retired_start_proposal=retired_start_proposal,
                replay_identity=(
                    None
                    if evidence_lease is None
                    else _ReplayIdentity(
                        replay_of_evidence_turn_id=evidence_lease.evidence_turn_id,
                        replay_generation=1,
                        source_binding_id=evidence_lease.binding_id,
                        source_binding_generation=evidence_lease.binding_generation,
                        source_logical_session_id=evidence_lease.logical_session_id,
                    )
                ),
            )
        finally:
            self._priority_admissions -= 1

    async def _announce_update(
        self,
        authority: _UpdateSpeechAuthority,
        operation: _UpdateSpeechOperation,
        turn_id: str,
        decision: UpdateDecision,
        evidence_lease: EvidenceTurnLease | None = None,
    ) -> bool:
        """Replace live speech with one interrupt announcement.

        Returns False without speaking when a newer turn was admitted but does not own
        the floor yet: an interrupt replaces speech, never a turn before it speaks (#630).
        """

        self._require_update_authority(authority)
        self._require_update_operation(operation, turn_id)
        if type(decision) is not UpdateDecision:
            raise TypeError("decision must be an exact UpdateDecision")
        if evidence_lease is not None and type(evidence_lease) is not EvidenceTurnLease:
            raise TypeError("evidence_lease must be exact or None")
        decision = UpdateDecision(
            sequence=decision.sequence,
            completion=decision.completion,
            kind=decision.kind,
            text=decision.text,
            speech_text=decision.speech_text,
        )
        if decision.kind != UpdateDecisionKind.INTERRUPT.value:
            raise ValueError("only interrupt decisions can start an announcement")
        assert decision.text is not None
        self._priority_admissions += 1
        try:
            return await self._run_turn(
                turn_id,
                transcript=None,
                announcement=decision.text,
                updates=(),
                update_operation=operation,
                evidence_lease=evidence_lease,
                yield_to_admitted_turn=True,
            )
        finally:
            self._priority_admissions -= 1

    async def _announce_idle_update(
        self,
        authority: _UpdateSpeechAuthority,
        operation: _UpdateSpeechOperation,
        turn_id: str,
        decision: UpdateDecision,
        evidence_lease: EvidenceTurnLease | None = None,
        *,
        floor_refusal: _IdleFloorRefusal | None = None,
    ) -> bool:
        self._require_update_authority(authority)
        self._require_update_operation(operation, turn_id)
        if type(decision) is not UpdateDecision:
            raise TypeError("decision must be an exact UpdateDecision")
        if evidence_lease is not None and type(evidence_lease) is not EvidenceTurnLease:
            raise TypeError("evidence_lease must be exact or None")
        decision = UpdateDecision(
            sequence=decision.sequence,
            completion=decision.completion,
            kind=decision.kind,
            text=decision.text,
            speech_text=decision.speech_text,
        )
        if decision.kind != UpdateDecisionKind.MENTION_NEXT.value:
            raise ValueError("only mention-next decisions can start an idle announcement")
        assert decision.text is not None
        return await self._run_turn(
            turn_id,
            transcript=None,
            announcement=(
                decision.text
                if decision.speech_text is None
                else decision.speech_text
            ),
            updates=(),
            update_operation=operation,
            idle_only=True,
            floor_refusal=floor_refusal,
            preserve_resumable_on_cancel=False,
            yield_to_live_speech=True,
            evidence_lease=evidence_lease,
        )

    @staticmethod
    def _validate_transcript(transcript: Transcript) -> None:
        if type(transcript) is not Transcript:
            raise TypeError("transcript must be an exact Transcript value")
        Transcript(text=transcript.text, final=transcript.final)
        if not transcript.final:
            raise ValueError("only final transcripts can start a response")

    def _require_update_authority(
        self,
        authority: _UpdateSpeechAuthority,
    ) -> None:
        if (
            type(authority) is not _UpdateSpeechAuthority
            or authority is not self._update_speech_authority
        ):
            raise RuntimeError("caller does not own proactive speech execution")

    def _begin_update_operation(
        self,
        authority: _UpdateSpeechAuthority,
        turn_id: str,
        evidence_authority: ProactiveTurnAuthorityV1 | None = None,
    ) -> _UpdateSpeechOperation:
        self._require_update_authority(authority)
        if (
            evidence_authority is not None
            and type(evidence_authority) is not ProactiveTurnAuthorityV1
        ):
            raise TypeError("evidence_authority must be exact or None")
        if type(turn_id) is not str:
            raise TypeError("turn_id must be an exact built-in string")
        if not turn_id.strip():
            raise ValueError("turn_id must not be blank")
        if len(self._update_operations) >= 64:
            raise RuntimeError("proactive speech operation capacity exhausted")
        operation = _UpdateSpeechOperation()
        self._update_operations[id(operation)] = (operation, turn_id, False)
        return operation

    def _require_update_operation(
        self,
        operation: _UpdateSpeechOperation,
        turn_id: str,
    ) -> tuple[_UpdateSpeechOperation, str, bool]:
        if type(operation) is not _UpdateSpeechOperation:
            raise TypeError("operation must be an exact update speech operation")
        registered = self._update_operations.get(id(operation))
        if registered is None or registered[0] is not operation:
            raise RuntimeError("update speech operation is not active")
        if registered[1] != turn_id:
            raise RuntimeError("update speech operation turn does not match")
        return registered

    def _mark_update_operation_delivered(
        self,
        operation: _UpdateSpeechOperation,
    ) -> None:
        if type(operation) is not _UpdateSpeechOperation:
            raise TypeError("operation must be an exact update speech operation")
        registered = self._update_operations.get(id(operation))
        if registered is None or registered[0] is not operation:
            raise RuntimeError("update speech operation is not active")
        self._update_operations[id(operation)] = (
            registered[0],
            registered[1],
            True,
        )

    def _finish_update_operation(
        self,
        authority: _UpdateSpeechAuthority,
        operation: _UpdateSpeechOperation,
    ) -> bool:
        self._require_update_authority(authority)
        if type(operation) is not _UpdateSpeechOperation:
            raise TypeError("operation must be an exact update speech operation")
        registered = self._update_operations.get(id(operation))
        if registered is None or registered[0] is not operation:
            raise RuntimeError("update speech operation is not active")
        del self._update_operations[id(operation)]
        return registered[2]

    async def _run_turn(
        self,
        turn_id: str,
        *,
        transcript: Transcript | None,
        announcement: str | None,
        updates: tuple[ConversationPromptUpdate, ...],
        update_operation: _UpdateSpeechOperation | None,
        segments: tuple[_ReplaySegment, ...] | None = None,
        record_generation: bool = True,
        preserve_resumable: bool = False,
        expected_resumable: _ResumableSpeech | None = None,
        idle_only: bool = False,
        floor_refusal: _IdleFloorRefusal | None = None,
        preserve_resumable_on_cancel: bool = True,
        replay_identity: _ReplayIdentity | None = None,
        evidence_lease: EvidenceTurnLease | None = None,
        yield_to_live_speech: bool = False,
        yield_to_admitted_turn: bool = False,
        typed_input: tuple[int, int] | None = None,
        cancel_target: str | tuple[str, ...] | None = None,
        retired_start_proposal: bool = False,
    ) -> bool:
        # The natural cancel offer frozen at final-input admission, if any.
        intake_cancel_target = cancel_target if transcript is not None else None
        if sum(value is not None for value in (transcript, announcement, segments)) != 1:
            raise ValueError("exactly one turn input must be present")

        producer_done = asyncio.Event()
        producer_result: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        # Set synchronously before a failing producer invalidates its publications, so
        # revocation never keeps a failed turn's unheard text as resumable speech,
        # however the producer's own cleanup is scheduled (#470).
        producer_failed = asyncio.Event()
        pending_admissions: list[AssistantTextAdmission] = []
        generated_segments: list[ForegroundPublication] = []
        proposal_readback: list[TaskProposal] = []
        proposal_confirmed_text: list[str] = []
        delivered_sequences: set[int] = set()
        delivered_chunk_counts: dict[int, int] = {}
        replay_skip_counts = (
            {
                sequence: segment.confirmed_chunk_count
                for sequence, segment in enumerate(segments, start=1)
            }
            if segments is not None
            else {}
        )
        replay_presentations = (
            {sequence: segment for sequence, segment in enumerate(segments, start=1)}
            if segments is not None
            else {}
        )
        terminal_evidence = _TerminalEvidenceState()

        async def producer(lease: ForegroundTurnLease) -> None:
            text_seen = False
            def admit_generated(publication: ForegroundPublication) -> None:
                if record_generation:
                    self._context.validate_assistant_generation(publication.text)
                    self._qualification_owner_context.record_generated_text(
                        publication.text.encode("utf-8")
                    )
                admission = self._resolve_evidence_admission()
                if admission is not None and evidence_lease is not None and record_generation:
                    with suppress(Exception):
                        disposition = admission.try_admit_generated(
                            evidence_lease, publication.text
                        )
                        if disposition is AppendDisposition.ADMITTED:
                            terminal_evidence.generated_segment_count += 1
                observer = self._observer
                if observer is not None and record_generation:
                    observer(
                        "assistant_text_generated",
                        {
                            "role": "assistant",
                            "text": publication.text,
                            "turnId": publication.turn_id,
                            "turnGeneration": publication.generation,
                            "segmentId": publication.segment_id,
                        },
                    )
                # Model context records only transport-confirmed heard text,
                # upserted per chunk by the consumer, never generated text.
                generated_segments.append(publication)

            try:
                cancel_target: str | None = None
                # Several frozen tasks: each offered label maps to exactly one of them.
                cancel_choices: dict[str, tuple[str, str]] = {}
                inference: AsyncIterator[
                    str | HostSpeechRequest | HostTaskProposalRequest | HostCancelRequest
                ]
                if segments is not None:
                    inference = self._segments_stream(segments)
                elif transcript is None:
                    assert announcement is not None
                    inference = self._announcement_stream(announcement)
                else:
                    self._context.record_user_transcript(transcript)
                    source_snapshot = self._context.snapshot()
                    # The target was frozen at final-input admission. Here it is only
                    # checked against this snapshot; the selection below cancels exactly
                    # it or nothing, and nothing is resolved again.
                    if type(intake_cancel_target) is tuple:
                        cancel_choices = self._natural_cancel_choices(
                            source_snapshot, intake_cancel_target,
                        )
                    elif type(intake_cancel_target) is str:
                        cancel_target = self._natural_cancel_target(
                            source_snapshot, intake_cancel_target,
                        )
                    snapshot = ConversationInferenceRequest(
                        revision=source_snapshot.revision,
                        messages=source_snapshot.messages,
                        active_tasks=source_snapshot.active_tasks,
                        terminal_task_count=source_snapshot.terminal_task_count,
                        memory=source_snapshot.memory,
                        recent_task_results=source_snapshot.recent_task_results,
                        updates=updates,
                        cancel_offered=cancel_target is not None,
                        cancel_choices=tuple(
                            CancelChoice(label, objective)
                            for label, (_task_id, objective) in cancel_choices.items()
                        ),
                        retired_start_proposal=retired_start_proposal,
                    )
                    committed_conversation_context_snapshot = (
                        _committed_conversation_context_snapshot_bytes(
                            revision=snapshot.revision,
                            memory=snapshot.memory,
                            host_speech_message_indices=snapshot.host_speech_message_indices,
                            messages=tuple(
                                (message.role, message.text, True)
                                if message.interrupted
                                else (message.role, message.text)
                                for message in snapshot.messages
                            ),
                            active_tasks=tuple(
                                (task.task_id, task.objective)
                                for task in snapshot.active_tasks
                            ),
                            terminal_task_count=snapshot.terminal_task_count,
                            recent_task_results=tuple(
                                (result.task_id, result.objective, result.status, result.text)
                                for result in snapshot.recent_task_results
                            ),
                            updates=tuple(
                                (update.sequence, update.task_id, update.status, update.text)
                                for update in snapshot.updates
                            ),
                            retired_start_proposal=snapshot.retired_start_proposal,
                        )
                    )
                    terminal_evidence.committed_conversation_context_snapshot = (
                        committed_conversation_context_snapshot
                    )
                    inference = self._inference.stream(snapshot, turn_id=turn_id)
                    self._qualification_owner_context.record_committed_conversation_context_snapshot(
                        committed_conversation_context_snapshot
                    )
                segment_count = 0
                host_item_seen = False
                automatic_proposal: HostTaskProposalRequest | None = None
                cancel_selected = False
                cancel_nominated: tuple[str, str] | None = None
                iteration_error: BaseException | None = None
                pending_initial_segment: str | None = None
                coalesce_initial_segment = transcript is not None and segments is None
                try:
                    async for segment in inference:
                        if host_item_seen:
                            self._refuse_host_speech("after_terminal")
                        source = "conversation"
                        if type(segment) is HostCancelRequest:
                            # Only the target, or one of the choices, frozen for this turn;
                            # never resolved now.
                            if segment.target is None:
                                if cancel_target is None:
                                    self._refuse_host_speech(
                                        "unadvertised_cancel", kind="cancel_work",
                                    )
                            elif segment.target not in cancel_choices:
                                self._refuse_host_speech("unoffered_choice", kind="cancel_work")
                            if not lease.is_current:
                                break
                            host_item_seen = True
                            if segment.target is None:
                                cancel_selected = True
                            else:
                                cancel_nominated = cancel_choices[segment.target]
                            coalesce_initial_segment = False
                            pending_initial_segment = None
                            continue
                        if type(segment) is HostTaskProposalRequest:
                            if transcript is None or self._task_proposals is None:
                                self._refuse_host_speech("unadvertised_proposal")
                            if not lease.is_current:
                                break
                            host_item_seen = True
                            source = "host_task_proposal"
                            assert self._task_proposals is not None
                            if self._task_proposals.automatic_start:
                                automatic_proposal = segment
                                coalesce_initial_segment = False
                                pending_initial_segment = None
                                continue
                            proposal = self._task_proposals.offer(segment)
                            proposal_readback.append(proposal)
                            segment = proposal.readback
                        elif type(segment) is HostSpeechRequest:
                            if transcript is None:
                                self._refuse_host_speech("unadvertised")
                            if not lease.is_current:
                                break
                            host_item_seen = True
                            source = "host_task_status"
                            read = self._task_status
                            status = (read() if read is not None
                                      else TaskStatusSnapshot(available=False))
                            if type(status) is not TaskStatusSnapshot:
                                self._refuse_host_speech("projection_type")
                            segment = replace(status).render()
                        segment_count += 1
                        if segments is not None:
                            source = segments[segment_count - 1].source
                        if segment_count > self._max_segments:
                            raise ValueError("inference segment count capacity exceeded")
                        if type(segment) is not str:
                            raise TypeError("inference segment must be an exact built-in string")
                        if len(segment) > self._max_segment_chars:
                            raise ValueError("inference segment character capacity exceeded")
                        if not segment.strip():
                            raise ValueError("inference segment must not be blank")
                        text_seen = True
                        if segment_count == 1 and transcript is not None:
                            observer = self._observer
                            if observer is not None:
                                observer(
                                    "first_foreground_token",
                                    {
                                        "turnId": turn_id,
                                        "turnGeneration": lease.generation,
                                    },
                                )
                        if coalesce_initial_segment:
                            coalesce_initial_segment = False
                            if (
                                source == "conversation"
                                and len(segment) < _MIN_INITIAL_SEGMENT_CHARS
                            ):
                                pending_initial_segment = segment
                                continue
                        if pending_initial_segment is not None:
                            combined = f"{pending_initial_segment} {segment}"
                            if (
                                source == "conversation"
                                and len(combined) <= self._max_segment_chars
                                and len(combined) <= self._context.max_item_chars
                            ):
                                if len(combined) < _MIN_INITIAL_SEGMENT_CHARS:
                                    pending_initial_segment = combined
                                    continue
                                segment = combined
                                pending_initial_segment = None
                            else:
                                if not await lease.publish(
                                    pending_initial_segment,
                                    on_admit=admit_generated,
                                    source="conversation",
                                ):
                                    break
                                pending_initial_segment = None
                        if not await lease.publish(
                            segment, on_admit=admit_generated, source=source,
                        ):
                            break
                    else:
                        if pending_initial_segment is not None:
                            await lease.publish(
                                pending_initial_segment,
                                on_admit=admit_generated,
                                source="conversation",
                            )
                except asyncio.CancelledError:
                    raise
                except BaseException as error:
                    producer_failed.set()
                    lease.invalidate_publications()
                    iteration_error = error
                close_error = await self._close_stream(inference)
                if iteration_error is not None or close_error is not None:
                    admission = self._resolve_evidence_admission()
                    if admission is not None and evidence_lease is not None:
                        with suppress(Exception):
                            admission.record_terminal_cause(
                                evidence_lease.terminal_cause,
                                TerminalReason.PROVIDER_FAILED,
                            )
                self._raise_iteration_or_close_error(
                    "inference iteration and close failed",
                    iteration_error,
                    close_error,
                    producer_after_text=text_seen,
                )
                async def speak_host_refusal(
                    refusal: str, *, source: str = "host_task_status",
                ) -> None:
                    # A fixed host sentence chosen by result category, never the
                    # result's reason, or a host readback; spoken only under this
                    # still-current lease.
                    nonlocal segment_count, text_seen
                    if not lease.is_current:
                        return
                    segment_count += 1
                    if (segment_count > self._max_segments
                            or len(refusal) > self._max_segment_chars):
                        raise ValueError("host refusal speech capacity exceeded")
                    text_seen = True
                    await lease.publish(refusal, on_admit=admit_generated, source=source)

                async def acknowledge(
                    acknowledged: AcceptedStartInferenceRequest | AcceptedCancelInferenceRequest,
                    *,
                    stop_when_inactive: bool,
                ) -> None:
                    # A tool-free continuation whose only new fact is the typed
                    # accepted result; it cannot start or cancel work.
                    nonlocal segment_count, text_seen
                    continuation = self._inference.stream(acknowledged, turn_id=turn_id)
                    continuation_error: BaseException | None = None
                    continuation_close_error: BaseException | None = None
                    try:
                        async for segment in continuation:
                            if stop_when_inactive and not any(
                                task.task_id == acknowledged.task_id
                                for task in self._context.snapshot().active_tasks
                            ):
                                break
                            if type(segment) is not str or not segment.strip():
                                raise TypeError("acknowledgment must be nonblank text")
                            text_seen = True
                            segment_count += 1
                            if (segment_count > self._max_segments
                                    or len(segment) > self._max_segment_chars):
                                raise ValueError("acknowledgment capacity exceeded")
                            if not await lease.publish(segment, on_admit=admit_generated):
                                break
                    except BaseException as error:
                        if not isinstance(error, asyncio.CancelledError):
                            producer_failed.set()
                            lease.invalidate_publications()
                        continuation_error = error
                    finally:
                        continuation_close_error = await self._close_stream(continuation)
                    self._raise_iteration_or_close_error(
                        "acknowledgment iteration and close failed",
                        continuation_error, continuation_close_error,
                        producer_after_text=text_seen,
                    )

                if automatic_proposal is not None and lease.is_current:
                    assert self._task_proposals is not None
                    # The acknowledgment below speaks under this lease's turn, so the
                    # browser can place the task card after it (#500).
                    accepted = await self._task_proposals.submit_for_ack(
                        automatic_proposal, anchor_turn_id=lease.turn_id,
                    )
                    refusal = unaccepted_start_speech(accepted)
                    if refusal is not None:
                        await speak_host_refusal(refusal)
                    elif (accepted is not None and accepted.accepted and accepted.state == "active"
                            and accepted.task_id is not None and lease.is_current):
                        current = self._context.snapshot()
                        accepted_tasks = tuple(
                            task for task in current.active_tasks
                            if task.task_id == accepted.task_id
                        )
                        if len(accepted_tasks) == 1:
                            await acknowledge(
                                AcceptedStartInferenceRequest(
                                    revision=current.revision, messages=current.messages,
                                    active_tasks=accepted_tasks,
                                    terminal_task_count=current.terminal_task_count,
                                    memory=current.memory, task_id=accepted.task_id,
                                    recent_task_results=current.recent_task_results,
                                ),
                                stop_when_inactive=True,
                            )
                if cancel_selected and lease.is_current:
                    owner = self._task_cancellation
                    assert owner is not None and cancel_target is not None
                    # The lease is re-read under the admission lock: a newer turn that
                    # supersedes this one while the cancel waits for admission cancels nothing.
                    cancelled = await owner.cancel_work(
                        task_id=cancel_target,
                        invocation_id=self._natural_cancel_invocation_id(),
                        still_current=lambda: lease.is_current,
                    )
                    if type(cancelled) is not WorkCancelResult:
                        raise TypeError("natural cancel returned the wrong result")
                    refusal = unaccepted_cancel_speech(cancelled)
                    if refusal is not None:
                        await speak_host_refusal(refusal)
                    elif cancelled.task_id == cancel_target and lease.is_current:
                        current = self._context.snapshot()
                        cancelling_tasks = tuple(
                            task for task in current.active_tasks
                            if task.task_id == cancel_target
                        )
                        # Once the task has ended, its terminal update speaks instead.
                        if len(cancelling_tasks) == 1:
                            await acknowledge(
                                AcceptedCancelInferenceRequest(
                                    revision=current.revision, messages=current.messages,
                                    active_tasks=cancelling_tasks,
                                    terminal_task_count=current.terminal_task_count,
                                    memory=current.memory, task_id=cancel_target,
                                    recent_task_results=current.recent_task_results,
                                ),
                                stop_when_inactive=False,
                            )
                if cancel_nominated is not None and lease.is_current:
                    # A nomination mutates nothing: the host asks about exactly the frozen
                    # task, and only a fresh affirmative of that heard question cancels it.
                    nominated_task_id, nominated_objective = cancel_nominated
                    owner = self._task_cancellation
                    proposals = self._task_proposals
                    assert owner is not None and proposals is not None
                    eligible = getattr(owner, "natural_cancel_eligible", None)
                    if not any(
                        task.task_id == nominated_task_id
                        for task in self._context.snapshot().active_tasks
                    ):
                        await speak_host_refusal(CANCEL_TARGET_ENDED)
                    elif (
                        not callable(eligible)
                        or eligible(nominated_task_id) is not True
                        or proposals.has_pending
                    ):
                        await speak_host_refusal(CANCEL_NOT_ACCEPTED)
                    else:
                        # A question that cannot be spoken in full is retired when the turn
                        # settles its readback as inexact, so none is left unheard.
                        proposal = proposals.offer_cancel(
                            task_id=nominated_task_id, objective=nominated_objective,
                        )
                        proposal_readback.append(proposal)
                        await speak_host_refusal(
                            proposal.readback, source="host_task_proposal",
                        )
            except asyncio.CancelledError:
                producer_result.cancel()
                raise
            except BaseException as error:
                if not producer_result.done():
                    producer_result.set_exception(error)
                raise
            else:
                if not producer_result.done():
                    producer_result.set_result(None)
            finally:
                producer_done.set()

        async with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("streaming speech loop is closed")
            if idle_only and self._refuse_idle_floor_hold(floor_refusal):
                return False
            if idle_only and (
                self._priority_admissions
                or self._resumable_speech is not None
                or self._resumable_cleanup_count
            ):
                return False
            if yield_to_live_speech and self.foreground_active:
                return False
            # The caller holds one priority admission. Another one with no live speech is a
            # turn admitted but not yet on the floor: replacing it would cut it off unheard.
            if (
                yield_to_admitted_turn
                and self._priority_admissions > 1
                and not self.foreground_active
            ):
                return False
            if expected_resumable is not None and (
                self._resumable_speech is not expected_resumable
                or self._active_consumer is not None
            ):
                return False
            self._authority_revision += 1
            revision = self._authority_revision
            if expected_resumable is None:
                self._revoke_active_locked(
                    preserve_resumable=preserve_resumable,
                    terminal_reason=TerminalReason.RESPONSE_REPLACED,
                )

        await self._settle_owned_cleanups()
        self._raise_if_provider_cleanup_pending()
        lease = await self._foreground.start(turn_id, producer)
        consumer: asyncio.Task[None] | None = None
        opening_rejected = False
        startup_error: BaseException | None = None
        async with self._lifecycle_lock:
            if self._closed or revision != self._authority_revision:
                revoked = self._foreground.revoke_if_current(lease)
                if revoked is not None:
                    task, owner_turn_id = revoked
                    self._track_cleanup(
                        asyncio.create_task(
                            self._foreground.settle_revoked(task, turn_id=owner_turn_id)
                        )
                    )
                raise asyncio.CancelledError
            # Revalidated after the startup awaits: an onset during them holds the idle
            # floor, and the announcement is refused before it speaks (#631).
            if idle_only and self._refuse_idle_floor_hold(floor_refusal):
                opening_rejected = True
            elif (
                evidence_lease is not None
                and getattr(evidence_lease, "turn_kind", None)
                in (TurnKind.PROACTIVE_UPDATE, TurnKind.REPLAY)
            ):
                evidence = self._resolve_evidence_admission()
                opening_rejected = (
                    evidence is None
                    or evidence.try_open_non_user_turn(evidence_lease)
                    is not AppendDisposition.ADMITTED
                )
            if opening_rejected:
                revoked = self._foreground.revoke_if_current(lease)
                if revoked is not None:
                    task, owner_turn_id = revoked
                    self._track_cleanup(
                        asyncio.create_task(
                            self._foreground.settle_revoked(task, turn_id=owner_turn_id)
                        )
                    )
            else:
                try:
                    self._ledger.begin_turn(turn_id)
                    consumer = asyncio.create_task(
                        self._consume_turn(
                            turn_id,
                            turn_generation=lease.generation,
                            producer_done=producer_done,
                            producer_result=producer_result,
                            pending_admissions=pending_admissions,
                            delivered_sequences=delivered_sequences,
                            delivered_chunk_counts=delivered_chunk_counts,
                            replay_skip_counts=replay_skip_counts,
                            replay_presentations=replay_presentations,
                            cancel_inference=transcript is not None,
                            update_operation=update_operation,
                            evidence_lease=evidence_lease,
                            terminal_evidence=terminal_evidence,
                            proposal_readback=proposal_readback,
                            proposal_confirmed_text=proposal_confirmed_text,
                            typed_input=typed_input,
                            generated_segments=generated_segments,
                        ),
                        name=f"foreground-speech:{turn_id}:{lease.generation}",
                    )
                except BaseException as error:
                    startup_error = error
                    with suppress(BaseException):
                        self._ledger.close_turn(turn_id)
                    evidence = self._resolve_evidence_admission()
                    if evidence is not None and evidence_lease is not None:
                        with suppress(Exception):
                            evidence.settle_spawn_failed(evidence_lease)
                    revoked = self._foreground.revoke_if_current(lease)
                    if revoked is not None:
                        task, owner_turn_id = revoked
                        self._track_cleanup(
                            asyncio.create_task(
                                self._foreground.settle_revoked(task, turn_id=owner_turn_id)
                            )
                        )
                else:
                    if expected_resumable is not None or not preserve_resumable:
                        self._resumable_speech = None
                    self._active_turn_id = turn_id
                    self._active_lease = lease
                    self._active_consumer = consumer
                    self._active_generated_segments = generated_segments
                    self._active_delivered_sequences = delivered_sequences
                    self._active_delivered_chunk_counts = delivered_chunk_counts
                    self._active_replay_presentations = replay_presentations
                    self._active_preserve_resumable_on_cancel = preserve_resumable_on_cancel
                    self._active_replay_identity = replay_identity
                    self._active_evidence_lease = evidence_lease

        if opening_rejected:
            await self._settle_owned_cleanups()
            return False
        if startup_error is not None:
            await self._settle_owned_cleanups()
            raise startup_error
        assert consumer is not None

        async def stop_consumer_on_producer_failure() -> None:
            try:
                await asyncio.shield(producer_result)
            except asyncio.CancelledError:
                return
            except BaseException:
                await self._foreground.cancel_if_current(lease)
                if not consumer.done():
                    consumer.cancel()

        failure_monitor = asyncio.create_task(
            stop_consumer_on_producer_failure(),
            name=f"foreground-speech-monitor:{turn_id}:{lease.generation}",
        )

        try:
            await consumer
            while lease.is_current:
                await asyncio.sleep(0)
        except asyncio.CancelledError as cancellation_error:
            caller = asyncio.current_task()
            caller_cancelled = caller is not None and caller.cancelling() > 0
            errors: list[BaseException] = []
            if caller_cancelled:
                evidence = self._resolve_evidence_admission()
                if evidence is not None and evidence_lease is not None:
                    with suppress(Exception):
                        evidence.record_terminal_cause(
                            evidence_lease.terminal_cause,
                            TerminalReason.CALLER_CANCELLED,
                        )
                self._qualification_owner_context.record_cancellation(
                    TerminalReason.CALLER_CANCELLED
                )
            async with self._lifecycle_lock:
                if self._active_consumer is consumer:
                    self._authority_revision += 1
                    self._revoke_active_locked(
                        preserve_resumable=preserve_resumable_on_cancel
                        and not producer_failed.is_set(),
                    )
            try:
                await self._settle_owned_cleanups()
            except BaseException as candidate:
                if not isinstance(candidate, asyncio.CancelledError):
                    errors.append(candidate)

            if not producer_result.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.wait(
                        {producer_result},
                        timeout=self._cleanup_timeout_seconds,
                    )
            if producer_result.done() and not producer_result.cancelled():
                producer_error = producer_result.exception()
                if producer_error is not None and not any(
                    self._exception_contains(candidate, producer_error) for candidate in errors
                ):
                    errors.append(producer_error)

            if not caller_cancelled:
                if len(errors) == 1:
                    raise errors[0] from None
                if errors:
                    raise BaseExceptionGroup("streaming response failed", errors) from None
                raise cancellation_error

            if errors:
                raise BaseExceptionGroup(
                    "caller cancellation and streaming response failure",
                    [cancellation_error, *errors],
                ) from None
            raise cancellation_error
        except BaseException as error:
            async with self._lifecycle_lock:
                if self._active_consumer is consumer:
                    self._authority_revision += 1
                    self._revoke_active_locked(
                        preserve_resumable=preserve_resumable_on_cancel
                        and not producer_failed.is_set(),
                    )
            try:
                await self._settle_owned_cleanups()
            except BaseException as cleanup_error:
                if cleanup_error is error:
                    raise
                raise BaseExceptionGroup(
                    "speech consumer and foreground cleanup failed",
                    [error, cleanup_error],
                ) from None
            raise
        finally:
            if not failure_monitor.done():
                failure_monitor.cancel()
            with suppress(BaseException):
                await failure_monitor
            async with self._lifecycle_lock:
                if self._active_consumer is consumer and consumer.done():
                    self._active_consumer = None
                    self._active_lease = None
                    self._active_turn_id = None
                    self._active_generated_segments = None
                    self._active_delivered_sequences = None
                    self._active_delivered_chunk_counts = None
                    self._active_replay_presentations = None
                    self._active_preserve_resumable_on_cancel = None
                    self._active_replay_identity = None
                    self._active_evidence_lease = None
        return True

    @property
    def user_voice_active(self) -> bool:
        """Whether any binding's user utterance is in progress (the idle floor is busy)."""

        return self._voice_activity_holds > 0

    def _set_user_voice_activity(self, active: bool) -> None:
        if type(active) is not bool:
            raise TypeError("active must be an exact bool")
        if active:
            self._voice_activity_holds += 1
            return
        if self._voice_activity_holds == 0:
            raise RuntimeError("voice activity ended without a matching start")
        self._voice_activity_holds -= 1
        self._notify_idle_floor_free()

    @property
    def idle_floor_held(self) -> bool:
        """Whether voice or a reserved response holds priority over idle speech."""
        return self.user_voice_active or bool(self._response_floor_holds)

    def _refuse_idle_floor_hold(self, refusal: _IdleFloorRefusal | None) -> bool:
        held = self.idle_floor_held
        if held and refusal is not None:
            refusal.held_by_voice = self.user_voice_active
        return held

    def _hold_response_floor(self, reservation: ConversationOperationReservation) -> None:
        self._response_floor_holds.add(reservation)

    def _release_response_floor(self, reservation: ConversationOperationReservation) -> None:
        self._response_floor_holds.remove(reservation)
        self._notify_idle_floor_free()

    def _notify_idle_floor_free(self) -> None:
        if not self._closed and not self.idle_floor_held:
            for listener in tuple(self._idle_floor_listeners):
                listener()

    def on_idle_floor_free(self, listener: Callable[[], None]) -> None:
        """Call a listener when the last voice or response reservation hold ends."""

        if not callable(listener):
            raise TypeError("idle floor listener must be callable")
        if len(self._idle_floor_listeners) >= _MAX_IDLE_FLOOR_LISTENERS:
            try:
                raise RuntimeError("idle floor listener capacity exhausted")
            finally:
                print("[idle-floor-listener-refusal] " + json.dumps(
                    {"category": "capacity", "listeners": len(self._idle_floor_listeners)},
                    separators=(",", ":")), flush=True)
        self._idle_floor_listeners.append(listener)

    @property
    def foreground_active(self) -> bool:
        """Whether one foreground response or proactive speech turn is active."""

        return self._active_consumer is not None and not self._active_consumer.done()

    async def cancel_if_active(self, turn_id: str) -> bool:
        """Cancel only when ``turn_id`` still owns foreground speech authority."""

        if type(turn_id) is not str:
            raise TypeError("turn_id must be an exact built-in string")
        if not turn_id:
            raise ValueError("turn_id must not be empty")
        async with self._lifecycle_lock:
            if self._active_turn_id != turn_id or not self.foreground_active:
                return False
            # Only a barge-in lets the interrupted word finish; every other
            # revocation is a hard stop.
            self._playback.finish_word_on_cancel(turn_id)
            self._authority_revision += 1
            self._revoke_active_locked(terminal_reason=TerminalReason.BARGE_IN)
        await self._settle_owned_cleanups()
        return True

    async def cancel(self) -> None:
        """Invalidate and settle the complete active foreground speech turn."""

        async with self._lifecycle_lock:
            self._authority_revision += 1
            self._revoke_active_locked(terminal_reason=TerminalReason.STOP_SPEAKING)
        await self._settle_owned_cleanups()

    async def cancel_for_host_shutdown(self) -> None:
        """Settle active foreground as host-owned shutdown before final close."""

        async with self._lifecycle_lock:
            self._authority_revision += 1
            self._revoke_active_locked(
                preserve_resumable=False,
                terminal_reason=TerminalReason.HOST_SHUTDOWN,
            )
        await self._settle_owned_cleanups()

    async def cancel_for_binding_close(self) -> None:
        """Settle active foreground as an authoritative binding closure."""

        async with self._lifecycle_lock:
            self._authority_revision += 1
            self._revoke_active_locked(
                preserve_resumable=False,
                terminal_reason=TerminalReason.BINDING_CLOSED,
            )
        await self._settle_owned_cleanups()

    async def cancel_for_retention_expiry(self) -> None:
        """Settle active foreground as retention-owned cancellation."""

        async with self._lifecycle_lock:
            self._authority_revision += 1
            self._revoke_active_locked(
                preserve_resumable=False,
                terminal_reason=TerminalReason.RETENTION_EXPIRED,
            )
        await self._settle_owned_cleanups()

    async def close(self) -> None:
        """Permanently stop transcript admission and settle active speech."""

        operation = self._close_operation
        if operation is None or self._close_failed(operation):
            operation = asyncio.create_task(
                self._close_owned(),
                name="streaming-speech-loop-close",
            )
            self._close_operation = operation
        await asyncio.shield(operation)

    @staticmethod
    def _close_failed(operation: asyncio.Task[None]) -> bool:
        if not operation.done():
            return False
        if operation.cancelled():
            return True
        return operation.exception() is not None

    async def _close_owned(self) -> None:
        recorder = self._production_observation_recorder
        async with self._lifecycle_lock:
            self._closed = True
            self._response_floor_holds.clear()
            self._authority_revision += 1
            self._revoke_active_locked(
                preserve_resumable=False,
                terminal_reason=TerminalReason.HOST_SHUTDOWN,
            )
        errors: list[BaseException] = []
        try:
            await self._settle_owned_cleanups()
        except BaseException as error:
            errors.append(error)
        try:
            await self._foreground.close()
        except BaseException as error:
            errors.append(error)
            foreground_result = CloseResultV1.FAILED
        else:
            foreground_result = CloseResultV1.SUCCEEDED
        if recorder is not None:
            recorder.record_close_stage(
                stage=CloseStageV1.FOREGROUND_CLOSE,
                result=foreground_result,
            )
        try:
            self._raise_if_provider_cleanup_pending()
        except BaseException as error:
            errors.append(error)
        if len(errors) == 1:
            if recorder is not None:
                recorder.record_close_stage(
                    stage=CloseStageV1.SPEECH_LOOP,
                    result=CloseResultV1.FAILED,
                )
            raise errors[0]
        if errors:
            if recorder is not None:
                recorder.record_close_stage(
                    stage=CloseStageV1.SPEECH_LOOP,
                    result=CloseResultV1.FAILED,
                )
            raise BaseExceptionGroup("streaming speech loop close failed", errors)
        if recorder is not None:
            recorder.record_close_stage(
                stage=CloseStageV1.SPEECH_LOOP,
                result=CloseResultV1.SUCCEEDED,
            )

    async def _consume_turn(
        self,
        turn_id: str,
        *,
        turn_generation: int,
        producer_done: asyncio.Event,
        producer_result: asyncio.Future[None],
        pending_admissions: list[AssistantTextAdmission],
        delivered_sequences: set[int],
        delivered_chunk_counts: dict[int, int],
        replay_skip_counts: dict[int, int],
        replay_presentations: dict[int, _ReplaySegment],
        cancel_inference: bool,
        update_operation: _UpdateSpeechOperation | None,
        evidence_lease: EvidenceTurnLease | None,
        terminal_evidence: _TerminalEvidenceState,
        proposal_readback: list[TaskProposal],
        proposal_confirmed_text: list[str],
        typed_input: tuple[int, int] | None = None,
        generated_segments: list[ForegroundPublication],
    ) -> None:
        first_playable_observed = False
        replay_lifecycle = replay_presentations.get(1)
        lifecycle_turn_id = (
            replay_lifecycle.presentation_turn_id if replay_lifecycle is not None else turn_id
        )
        lifecycle_generation = (
            replay_lifecycle.presentation_turn_generation
            if replay_lifecycle is not None
            else turn_generation
        )
        prefetched: asyncio.Queue[_PrefetchedItem] = asyncio.Queue(maxsize=1)
        prefetch_slots = asyncio.Semaphore(1)
        partially_delivered_sequences: set[int] = set()
        last_delivered_chunk_ids: dict[int, str] = {}
        # This turn's most recent heard context row, if it recorded any.
        last_heard_segment: AssistantSegmentKey | None = None
        prefetch_task = asyncio.create_task(
            self._prefetch_speech(
                producer_done=producer_done,
                output=prefetched,
                slots=prefetch_slots,
                replay_skip_counts=replay_skip_counts,
                evidence_lease=evidence_lease,
            )
        )
        try:
            while True:
                item = await self._next_prefetched_speech(prefetched, prefetch_task)
                if item is None:
                    break
                publication = item.publication
                replay_presentation = replay_presentations.get(publication.sequence)
                presentation_turn_id = (
                    replay_presentation.presentation_turn_id
                    if replay_presentation is not None
                    else turn_id
                )
                presentation_generation = (
                    replay_presentation.presentation_turn_generation
                    if replay_presentation is not None
                    else turn_generation
                )
                presentation_segment_id = (
                    replay_presentation.presentation_segment_id
                    if replay_presentation is not None
                    else publication.segment_id
                )
                if type(item) is _PrefetchedPublicationEnd:
                    if publication.sequence in partially_delivered_sequences:
                        delivered_sequences.add(publication.sequence)
                        observer = self._observer
                        if observer is not None:
                            observer(
                                "transcript_final",
                                {
                                    "role": "assistant",
                                    "text": publication.text,
                                    "turnId": presentation_turn_id,
                                    "turnGeneration": presentation_generation,
                                    "chunkId": last_delivered_chunk_ids[publication.sequence],
                                    "segmentId": presentation_segment_id,
                                },
                            )
                        if update_operation is not None:
                            self._mark_update_operation_delivered(update_operation)
                    continue
                if not isinstance(item, _PrefetchedSpeech):
                    raise TypeError("prefetch queue contained an unknown item")
                prefetch_slots.release()
                chunk = item.chunk
                if not publication.is_valid:
                    raise asyncio.CancelledError
                admission = self._context.prepare_assistant_text(
                    chunk.text,
                    segment=item.segment,
                    heard_text=item.heard_text,
                )
                try:
                    self._ledger.queue(chunk, admission=admission)
                except BaseException:
                    self._context.discard_assistant_text(admission)
                    raise
                pending_admissions.append(admission)
                receipt = self._ledger.mark_started(chunk.turn_id, chunk.chunk_id)
                transport_attempt_id = str(uuid4())
                if not first_playable_observed:
                    observer = self._observer
                    if observer is not None:
                        observer(
                            "first_playable_audio",
                            {
                                "turnId": presentation_turn_id,
                                "turnGeneration": presentation_generation,
                            },
                        )
                    first_playable_observed = True
                observer = self._observer
                if observer is not None:
                    observer(
                        "transcript_partial",
                        {
                            "role": "assistant",
                            "text": chunk.text,
                            "turnId": presentation_turn_id,
                            "turnGeneration": presentation_generation,
                            "chunkId": chunk.chunk_id,
                            "segmentId": presentation_segment_id,
                            "segmentTextOffsetUtf16": item.segment_text_offset_utf16,
                        },
                    )
                try:
                    proposals = self._task_proposals
                    if proposals is not None:
                        proposals.speech_started(
                            proposal_readback[0]
                            if publication.source == "host_task_proposal" and proposal_readback
                            else None,
                        )
                    await self._playback.play(
                        chunk,
                        is_valid=self._validity_probe(publication),
                    )
                except Exception:
                    evidence = self._resolve_evidence_admission()
                    if evidence is not None and evidence_lease is not None:
                        with suppress(Exception):
                            evidence.record_terminal_cause(
                                evidence_lease.terminal_cause,
                                TerminalReason.TRANSPORT_FAILED,
                            )
                    raise
                if not publication.is_valid:
                    raise asyncio.CancelledError
                confirmation = self._ledger.mark_delivered_confirmed(receipt)
                confirmed_text = self._ledger.confirmed_text(confirmation, admission)
                if publication.source == "host_task_proposal":
                    proposal_confirmed_text.append(confirmed_text)
                self._qualification_owner_context.record_transport_confirmed_chunk(
                    confirmed_text.encode("utf-8")
                )
                evidence = self._resolve_evidence_admission()
                if evidence is not None and evidence_lease is not None:
                    with suppress(Exception):
                        evidence.try_admit_transport_confirmed_full(
                            evidence_lease,
                            segment_ordinal=(
                                publication.sequence if replay_presentation is None else None
                            ),
                            synthesis_attempt_id=item.synthesis_attempt_id,
                            transport_attempt_id=transport_attempt_id,
                            text=(confirmed_text if replay_presentation is None else None),
                        )
                self._context.record_assistant_delivery(
                    admission=admission,
                    ledger=self._ledger,
                    confirmation=confirmation,
                    source=publication.source,
                )
                if item.heard_text is not None:
                    last_heard_segment = item.segment
                partially_delivered_sequences.add(publication.sequence)
                delivered_chunk_counts[publication.sequence] = (
                    delivered_chunk_counts.get(publication.sequence, 0) + 1
                )
                last_delivered_chunk_ids[publication.sequence] = chunk.chunk_id
                pending_admissions.remove(admission)
                if publication.source == "host_task_status":
                    print("[host-speech] " + json.dumps(
                        {"category": "delivered", "source": "host_task_status", "chunks": 1},
                        separators=(",", ":")), flush=True)
            await asyncio.shield(prefetch_task)
            await asyncio.shield(producer_result)
            turn_counts = self._ledger.snapshot_turn_counts(turn_id)
            if proposal_readback and self._task_proposals is not None:
                self._task_proposals.complete_readback(
                    proposal_readback[0], "".join(proposal_confirmed_text),
                    queued_chunks=turn_counts.queued_chunk_count,
                    confirmed_chunks=turn_counts.transport_confirmed_full_count,
                )
            terminal_evidence.counts = turn_counts
            try:
                self._ledger.close_turn(turn_id)
            except BaseException:
                terminal_evidence.ledger_close_failed = True
                evidence = self._resolve_evidence_admission()
                if evidence is not None and evidence_lease is not None:
                    with suppress(Exception):
                        evidence.record_terminal_cause(
                            evidence_lease.terminal_cause,
                            TerminalReason.LEDGER_CLOSE_FAILED,
                        )
                raise
            if last_heard_segment is not None:
                # The turn completed: its last heard row is whole, never interrupted.
                self._context.close_assistant_segment(last_heard_segment)
                last_heard_segment = None
            evidence = self._resolve_evidence_admission()
            authoritative_response_settled = False
            if evidence is not None and evidence_lease is not None:
                with suppress(Exception):
                    settlement_disposition = evidence.settle_completed(
                        evidence_lease,
                        queued_chunk_count=turn_counts.queued_chunk_count,
                        started_chunk_count=turn_counts.started_chunk_count,
                        transport_confirmed_full_count=(turn_counts.transport_confirmed_full_count),
                        assistant_delivery_context_recorded=(
                            turn_counts.assistant_delivery_context_recorded
                        ),
                    )
                    if self._observe_terminal_settlement(
                        evidence,
                        evidence_lease,
                        settlement_disposition,
                    ):
                        authoritative_response_settled = True
                        self._observe_committed_conversation_context_snapshot(
                            terminal_evidence.committed_conversation_context_snapshot
                        )
            if (
                authoritative_response_settled
                and self._qualification_checkpoint_channel is not None
            ):
                await self._qualification_checkpoint_channel.emit(
                    "host_response_completed_before_shutdown"
                )
            self._notify_completion_advisory(
                turn_id=lifecycle_turn_id,
                turn_generation=lifecycle_generation,
                typed_input=typed_input,
            )
        except BaseException as error:
            after_publication = bool(generated_segments)
            try:
                if proposal_readback and self._task_proposals is not None:
                    self._task_proposals.speech_started()
                    self._task_proposals.complete_readback(
                        proposal_readback[0], "", queued_chunks=0, confirmed_chunks=0,
                    )
                interruption_marker_error: BaseException | None = None
                if last_heard_segment is not None:
                    # The turn did not complete normally after some speech was heard:
                    # mark this turn's last heard row once.
                    try:
                        self._context.mark_assistant_segment_interrupted(last_heard_segment)
                    except BaseException as candidate:
                        interruption_marker_error = candidate
                interruption_projection_error: BaseException | None = None
                observer = self._observer
                if observer is not None:
                    try:
                        observer(
                            "assistant_turn_interrupted",
                            {
                                "turnId": lifecycle_turn_id,
                                "turnGeneration": lifecycle_generation,
                                **self._typed_input_metadata(typed_input),
                            },
                        )
                    except BaseException as candidate:
                        interruption_projection_error = candidate
                if not prefetch_task.done():
                    prefetch_task.cancel()
                cleanup_errors = await self._cleanup_failed_turn(
                    turn_id,
                    pending_admissions=pending_admissions,
                    cancel_inference=cancel_inference,
                    evidence_lease=evidence_lease,
                    terminal_evidence=terminal_evidence,
                )
                cleanup_errors.extend(
                    await self._settle_prefetch_task(
                        prefetch_task,
                        primary_error=error,
                    )
                )
                if interruption_marker_error is not None:
                    cleanup_errors.append(interruption_marker_error)
                if interruption_projection_error is not None:
                    cleanup_errors.append(interruption_projection_error)
                evidence = self._resolve_evidence_admission()
                counts = terminal_evidence.counts
                if evidence is not None and evidence_lease is not None and counts is not None:
                    with suppress(Exception):
                        settlement_disposition = evidence.settle_terminal(
                            evidence_lease,
                            queued_chunk_count=counts.queued_chunk_count,
                            started_chunk_count=counts.started_chunk_count,
                            assistant_delivery_context_recorded=(
                                counts.assistant_delivery_context_recorded
                            ),
                        )
                        if self._observe_terminal_settlement(
                            evidence,
                            evidence_lease,
                            settlement_disposition,
                        ):
                            self._observe_committed_conversation_context_snapshot(
                                terminal_evidence.committed_conversation_context_snapshot
                            )
                failures = [error, *cleanup_errors]
                if all(_is_cancellation_only(failure) for failure in failures):
                    raise asyncio.CancelledError from None
                if cleanup_errors:
                    raise BaseExceptionGroup(
                        "streaming response and cleanup failed",
                        failures,
                    ) from None
                raise
            finally:
                self._report_consumer_failure(
                    error, after_publication=after_publication, producer_result=producer_result,
                )

    async def _prefetch_speech(
        self,
        *,
        producer_done: asyncio.Event,
        output: asyncio.Queue[_PrefetchedItem],
        slots: asyncio.Semaphore,
        replay_skip_counts: dict[int, int],
        evidence_lease: EvidenceTurnLease | None,
    ) -> None:
        # Heard context for this turn is one row: the exact heard slice of each
        # publication, joined by one space. A row that would outgrow max_item_chars
        # ends at the previous chunk and a new row starts at this one; pushing the new
        # row closes the old. A replay is its own turn, starting after the chunks the
        # original turn already confirmed.
        segment = AssistantSegmentKey()
        row_text = ""
        row_source = "conversation"
        max_row_chars = self._context.max_item_chars
        while True:
            publication = await self._next_publication_or_done(producer_done)
            if publication is None:
                return
            if not publication.is_valid:
                raise asyncio.CancelledError
            if publication.source != row_source:
                segment = AssistantSegmentKey()
                row_text = ""
                row_source = publication.source
            synthesis_attempt_id = str(uuid4())
            try:
                synthesis = self._synthesizer.synthesize(
                    publication.text,
                    publication.turn_id,
                )
            except BaseException:
                admission = self._resolve_evidence_admission()
                if admission is not None and evidence_lease is not None:
                    with suppress(Exception):
                        admission.record_terminal_cause(
                            evidence_lease.terminal_cause,
                            TerminalReason.PROVIDER_FAILED,
                        )
                raise
            iteration_error: BaseException | None = None
            text_cursor = 0
            row_prefix = row_text
            heard_start = 0
            try:
                while True:
                    await slots.acquire()
                    slot_owned = True
                    try:
                        try:
                            chunk = await anext(synthesis)
                        except StopAsyncIteration:
                            break
                        if type(chunk) is not SpeechChunk:
                            raise TypeError("synthesizer must yield exact SpeechChunk values")
                        chunk = self._snapshot_speech_chunk(chunk)
                        if chunk.turn_id != publication.turn_id:
                            raise ValueError("speech chunk turn_id does not match publication")
                        if not publication.is_valid:
                            raise asyncio.CancelledError
                        text_offset = publication.text.find(chunk.text, text_cursor)
                        segment_text_offset_utf16 = None
                        if text_offset >= 0:
                            segment_text_offset_utf16 = sum(
                                2 if ord(character) > 0xFFFF else 1
                                for character in publication.text[:text_offset]
                            )
                            text_cursor = text_offset + len(chunk.text)
                        confirmed_prefix = replay_skip_counts.get(publication.sequence, 0)
                        if confirmed_prefix > 0:
                            replay_skip_counts[publication.sequence] = confirmed_prefix - 1
                            heard_start = text_cursor
                            continue
                        heard = publication.text[heard_start:text_cursor]
                        # Only a located chunk extends the row, so only one can outgrow it.
                        candidate = (
                            row_prefix
                            if not heard
                            else heard
                            if not row_prefix
                            else f"{row_prefix} {heard}"
                        )
                        if len(candidate) > max_row_chars:
                            segment = AssistantSegmentKey()
                            row_prefix = ""
                            heard_start = text_offset
                            candidate = publication.text[heard_start:text_cursor]
                        row_text = candidate
                        await output.put(
                            _PrefetchedSpeech(
                                publication=publication,
                                chunk=chunk,
                                segment_text_offset_utf16=segment_text_offset_utf16,
                                synthesis_attempt_id=synthesis_attempt_id,
                                segment=segment,
                                heard_text=row_text or None,
                            )
                        )
                        slot_owned = False
                    finally:
                        if slot_owned:
                            slots.release()
            except BaseException as error:
                iteration_error = error
            close_error = await self._close_stream(synthesis)
            if iteration_error is None and not publication.is_valid:
                iteration_error = asyncio.CancelledError()
            if (
                iteration_error is not None and not _is_cancellation_only(iteration_error)
            ) or close_error is not None:
                admission = self._resolve_evidence_admission()
                if admission is not None and evidence_lease is not None:
                    with suppress(Exception):
                        admission.record_terminal_cause(
                            evidence_lease.terminal_cause,
                            TerminalReason.PROVIDER_FAILED,
                        )
            self._raise_iteration_or_close_error(
                "synthesis iteration and close failed",
                iteration_error,
                close_error,
            )
            if not publication.is_valid:
                raise asyncio.CancelledError
            await output.put(_PrefetchedPublicationEnd(publication=publication))

    @staticmethod
    async def _next_prefetched_speech(
        output: asyncio.Queue[_PrefetchedItem],
        producer: asyncio.Task[None],
    ) -> _PrefetchedItem | None:
        if not output.empty():
            return output.get_nowait()
        if producer.done():
            producer.result()
            return None
        item_task = asyncio.create_task(output.get())
        try:
            done, _ = await asyncio.wait(
                (item_task, producer),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if item_task in done:
                return item_task.result()
            producer.result()
            return None
        finally:
            if not item_task.done():
                item_task.cancel()
            await asyncio.gather(item_task, return_exceptions=True)

    async def _settle_prefetch_task(
        self,
        task: asyncio.Task[None],
        *,
        primary_error: BaseException,
    ) -> list[BaseException]:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
        try:
            task.result()
        except asyncio.CancelledError:
            return []
        except BaseException as error:
            if error is primary_error:
                return []
            return [error]
        return []

    async def _next_publication_or_done(
        self,
        producer_done: asyncio.Event,
    ) -> ForegroundPublication | None:
        if producer_done.is_set() and self._foreground.pending_publication_count == 0:
            return None
        publication_task = asyncio.create_task(self._foreground.next_publication())
        done_task = asyncio.create_task(producer_done.wait())
        try:
            done, _ = await asyncio.wait(
                (publication_task, done_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if publication_task in done:
                return publication_task.result()
            if self._foreground.pending_publication_count:
                return await publication_task
            return None
        finally:
            for task in (publication_task, done_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(
                publication_task,
                done_task,
                return_exceptions=True,
            )

    def _revoke_active_locked(
        self,
        *,
        preserve_resumable: bool | None = None,
        terminal_reason: TerminalReason | None = None,
    ) -> None:
        """Synchronously revoke publication and state authority, then own cleanup."""

        consumer = self._active_consumer
        lease = self._active_lease
        if consumer is None or lease is None:
            return
        assert self._active_turn_id is not None
        assert self._active_generated_segments is not None
        assert self._active_delivered_sequences is not None
        assert self._active_delivered_chunk_counts is not None
        assert self._active_replay_presentations is not None
        policy = self._active_preserve_resumable_on_cancel
        if policy is None:
            raise RuntimeError("active speech is missing its resumability policy")
        if preserve_resumable is None:
            preserve_resumable = policy
        evidence_lease = self._active_evidence_lease
        evidence = self._resolve_evidence_admission()
        if terminal_reason is not None and evidence is not None and evidence_lease is not None:
            with suppress(Exception):
                evidence.record_terminal_cause(
                    evidence_lease.terminal_cause,
                    terminal_reason,
                )
        if terminal_reason is not None:
            self._qualification_owner_context.record_cancellation(terminal_reason)
        owner = _RevokedForegroundOwner(
            consumer=consumer,
            lease=lease,
            turn_id=self._active_turn_id,
            generated=self._active_generated_segments,
            delivered=self._active_delivered_sequences,
            delivered_chunks=self._active_delivered_chunk_counts,
            replay_presentations=self._active_replay_presentations,
            revision=self._authority_revision,
            preserve_resumable=preserve_resumable,
            replay_identity=self._active_replay_identity,
        )
        self._active_consumer = None
        self._active_lease = None
        self._active_turn_id = None
        self._active_generated_segments = None
        self._active_delivered_sequences = None
        self._active_delivered_chunk_counts = None
        self._active_replay_presentations = None
        self._active_preserve_resumable_on_cancel = None
        self._active_replay_identity = None
        self._active_evidence_lease = None
        revoked = self._foreground.revoke_if_current(lease)
        if not consumer.done():
            consumer.cancel()
        if preserve_resumable:
            self._resumable_cleanup_count += 1
        self._track_cleanup(asyncio.create_task(self._settle_revoked_owner(owner, revoked)))

    def _track_cleanup(self, cleanup: asyncio.Task[None]) -> None:
        self._cleanup_tasks.add(cleanup)
        cleanup.add_done_callback(self._cleanup_tasks.discard)

    async def _settle_owned_cleanups(self) -> None:
        async with self._cleanup_settlement_lock:
            caller_cancellation: asyncio.CancelledError | None = None
            errors: list[BaseException] = []
            attempted = False
            while self._cleanup_tasks:
                attempted = True
                cleanups = tuple(self._cleanup_tasks)
                try:
                    results = await asyncio.shield(
                        asyncio.gather(*cleanups, return_exceptions=True)
                    )
                except asyncio.CancelledError as error:
                    caller_cancellation = error
                    continue
                errors.extend(result for result in results if isinstance(result, BaseException))
            if caller_cancellation is not None:
                if attempted:
                    self._qualification_owner_context.record_foreground_cleanup(
                        succeeded=not errors
                    )
                if errors:
                    raise BaseExceptionGroup(
                        "caller cancellation and foreground cleanup failure",
                        [caller_cancellation, *errors],
                    ) from None
                raise caller_cancellation
            if attempted:
                self._qualification_owner_context.record_foreground_cleanup(succeeded=not errors)
            if len(errors) == 1:
                raise errors[0]
            if errors:
                raise BaseExceptionGroup("foreground cleanup failed", errors)

    async def _settle_revoked_owner(
        self,
        owner: _RevokedForegroundOwner,
        revoked: tuple[asyncio.Task[None], str] | None,
    ) -> None:
        errors: list[BaseException] = []
        if revoked is not None:
            task, turn_id = revoked
            try:
                await self._foreground.settle_revoked(task, turn_id=turn_id)
            except BaseException as error:
                errors.append(error)
        try:
            await self._settle_consumer(owner.consumer)
        except BaseException as error:
            errors.append(error)
        finally:
            if not owner.consumer.done():
                self._provider_cleanup_tasks.add(owner.consumer)
                owner.consumer.add_done_callback(self._provider_cleanup_done)
                try:
                    print(
                        "[speech-consumer-cleanup] "
                        + json.dumps(
                            {"version": 1, "category": "retained", "pending": 1},
                            separators=(",", ":"),
                        ),
                        flush=True,
                    )
                except BaseException as error:
                    errors.append(error)
        async with self._lifecycle_lock:
            if owner.preserve_resumable:
                if self._resumable_cleanup_count <= 0:
                    raise RuntimeError("resumable cleanup barrier underflow")
                try:
                    if self._authority_revision == owner.revision:
                        self._capture_resumable_owner(owner)
                finally:
                    self._resumable_cleanup_count -= 1
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup("foreground and speech-consumer cleanup failed", errors)

    def _capture_resumable_owner(self, owner: _RevokedForegroundOwner) -> None:
        if self._closed:
            self._resumable_speech = None
            return
        suffix: list[_ReplaySegment] = []
        for publication in owner.generated:
            if publication.sequence in owner.delivered:
                continue
            source = owner.replay_presentations.get(publication.sequence)
            confirmed_chunk_count = owner.delivered_chunks.get(publication.sequence, 0)
            if source is not None:
                confirmed_chunk_count += source.confirmed_chunk_count
            suffix.append(
                _ReplaySegment(
                    text=publication.text,
                    source=publication.source,
                    confirmed_chunk_count=confirmed_chunk_count,
                    presentation_turn_id=(
                        publication.turn_id if source is None else source.presentation_turn_id
                    ),
                    presentation_turn_generation=(
                        publication.generation
                        if source is None
                        else source.presentation_turn_generation
                    ),
                    presentation_segment_id=(
                        publication.segment_id if source is None else source.presentation_segment_id
                    ),
                )
            )
        self._resumable_speech = (
            _ResumableSpeech(
                source_turn_id=owner.turn_id,
                segments=tuple(suffix),
                replay_of_evidence_turn_id=(
                    None
                    if owner.replay_identity is None
                    else owner.replay_identity.replay_of_evidence_turn_id
                ),
                replay_generation=(
                    None
                    if owner.replay_identity is None
                    else owner.replay_identity.replay_generation
                ),
                source_binding_id=(
                    None
                    if owner.replay_identity is None
                    else owner.replay_identity.source_binding_id
                ),
                source_binding_generation=(
                    None
                    if owner.replay_identity is None
                    else owner.replay_identity.source_binding_generation
                ),
                source_logical_session_id=(
                    None
                    if owner.replay_identity is None
                    else owner.replay_identity.source_logical_session_id
                ),
            )
            if suffix
            else None
        )

    async def _settle_consumer(
        self,
        consumer: asyncio.Task[None],
        *,
        ignored_cancellation_count: int = 0,
    ) -> None:
        caller_cancellation: asyncio.CancelledError | None = None
        deadline = asyncio.get_running_loop().time() + self._cleanup_timeout_seconds
        while not consumer.done():
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                timeout = TimeoutError("speech consumer cleanup exceeded finite timeout")
                if caller_cancellation is not None:
                    raise BaseExceptionGroup(
                        "caller cancellation and speech consumer cleanup timeout",
                        [caller_cancellation, timeout],
                    ) from None
                raise timeout
            try:
                done, _ = await asyncio.wait({consumer}, timeout=remaining)
                if not done:
                    continue
            except asyncio.CancelledError as error:
                caller = asyncio.current_task()
                if caller is not None and caller.cancelling() > ignored_cancellation_count:
                    caller_cancellation = error
                    continue
                if consumer.done():
                    break
            except BaseException:
                break
        if consumer.done() and not consumer.cancelled():
            consumer.result()
        if caller_cancellation is not None:
            raise caller_cancellation
        caller = asyncio.current_task()
        if caller is not None and caller.cancelling() > ignored_cancellation_count:
            raise asyncio.CancelledError

    async def _cleanup_failed_turn(
        self,
        turn_id: str,
        *,
        pending_admissions: list[AssistantTextAdmission],
        cancel_inference: bool,
        evidence_lease: EvidenceTurnLease | None,
        terminal_evidence: _TerminalEvidenceState,
    ) -> list[BaseException]:
        errors: list[BaseException] = []
        evidence = self._resolve_evidence_admission()
        if evidence is not None and evidence_lease is not None:
            with suppress(Exception):
                terminal_evidence.counts = self._ledger.snapshot_turn_counts(turn_id)
        # Release model-visible admissions and retained PCM before invoking
        # provider-controlled cleanup, which may resist cancellation.
        try:
            self._ledger.cancel_pending(turn_id)
        except BaseException as error:
            errors.append(error)
        for admission in tuple(pending_admissions):
            try:
                self._context.discard_assistant_text(admission)
            except BaseException as error:
                errors.append(error)
        try:
            self._ledger.close_turn(turn_id)
        except BaseException as error:
            terminal_evidence.ledger_close_failed = True
            if evidence is not None and evidence_lease is not None:
                with suppress(Exception):
                    evidence.record_terminal_cause(
                        evidence_lease.terminal_cause,
                        TerminalReason.LEDGER_CLOSE_FAILED,
                    )
            errors.append(error)

        operations = [
            ("playback", self._playback.cancel),
            ("synthesis", self._synthesizer.cancel),
        ]
        if cancel_inference:
            operations.insert(0, ("inference", self._inference.cancel))
        cleanup_tasks = {
            asyncio.create_task(operation(turn_id)): name for name, operation in operations
        }
        self._provider_cleanup_tasks.update(cleanup_tasks)
        done, pending = await asyncio.wait(
            cleanup_tasks,
            timeout=self._cleanup_timeout_seconds,
        )
        for cleanup in done:
            self._provider_cleanup_tasks.discard(cleanup)
            try:
                cleanup.result()
            except BaseException as error:
                errors.append(error)
        for cleanup in pending:
            cleanup.cancel()
            cleanup.add_done_callback(self._provider_cleanup_done)
            errors.append(
                TimeoutError(
                    f"{cleanup_tasks[cleanup]} provider cancellation exceeded finite timeout"
                )
            )
        # Iterators are closed by the producer/consumer task that owns their
        # active ``anext()`` operation. Closing them concurrently from cleanup
        # can itself fail or race provider code.
        return errors

    async def _close_stream(self, stream: object) -> BaseException | None:
        if not isinstance(stream, _AsyncClosable):
            return None
        cleanup = asyncio.create_task(stream.aclose())
        self._provider_cleanup_tasks.add(cleanup)
        try:
            done, _ = await asyncio.wait(
                {cleanup},
                timeout=self._cleanup_timeout_seconds,
            )
            if not done:
                cleanup.cancel()
                cleanup.add_done_callback(self._provider_cleanup_done)
                return TimeoutError("provider iterator cleanup exceeded finite timeout")
            self._provider_cleanup_tasks.discard(cleanup)
            cleanup.result()
        except BaseException as error:
            self._provider_cleanup_tasks.discard(cleanup)
            return error
        return None

    @staticmethod
    def _refuse_host_speech(category: str, *, kind: str = "task_status") -> None:
        try:
            raise ValueError("host speech refused: " + category)
        finally:
            print("[host-speech] " + json.dumps({"category": category, "kind": kind},
                  separators=(",", ":")), flush=True)

    def _natural_cancel_target(
        self, snapshot: ConversationContextSnapshot, frozen: str | None,
    ) -> str | None:
        """Offer the target frozen at admission only if it is still this snapshot's one task.

        Never resolves a target: an owner that now names a different task, or none, means
        no route for this turn.
        """
        owner = self._task_cancellation
        if owner is None or frozen is None:
            return None
        _validate_task_id(frozen)
        if owner.natural_cancel_target() != frozen:
            return None
        if tuple(task.task_id for task in snapshot.active_tasks) != (frozen,):
            return None
        target = frozen
        # An answer to a heard proposal readback ("no, cancel that") is about the
        # proposal, not the running task.
        messages = snapshot.messages
        if len(messages) >= 2 and messages[-2].source == "host_task_proposal":
            return None
        return target

    def _natural_cancel_choices(
        self, snapshot: ConversationContextSnapshot, frozen: tuple[str, ...],
    ) -> dict[str, tuple[str, str]]:
        """Offer the set frozen at admission only if it is still exactly this snapshot's tasks.

        Each label maps to one frozen task and its stored objective. A changed set offers
        nothing, never the sole route. So does a set whose objectives cannot be told apart in
        speech, or whose readback would not fit: the task cards remain. A reply to a readback
        may nominate, because a nomination is only a question.
        """
        owner = self._task_cancellation
        proposals = self._task_proposals
        if owner is None or proposals is None:
            return {}
        _validate_frozen_cancel(frozen)
        candidates = getattr(owner, "natural_cancel_candidates", None)
        # The owner reads the same context, so equality also fixes the snapshot's tasks
        # and order; the request's own invariant rechecks the labels against them.
        if not callable(candidates) or candidates(MAX_CANCEL_CHOICES) != frozen:
            return self._withdraw_cancel_choices("set_changed", len(frozen))
        # Told apart by the question the user will hear, not the stored text: objectives
        # that differ only in trailing punctuation read back identically.
        readbacks = tuple(cancel_readback(task.objective) for task in snapshot.active_tasks)
        if not distinguishable(readbacks):
            return self._withdraw_cancel_choices("indistinguishable", len(frozen))
        limit = min(self._max_segment_chars, self._context.max_item_chars)
        if any(len(readback) > limit for readback in readbacks):
            return self._withdraw_cancel_choices("readback_capacity", len(frozen))
        return {
            cancel_choice_label(index): (task.task_id, task.objective)
            for index, task in enumerate(snapshot.active_tasks, start=1)
        }

    @staticmethod
    def _withdraw_cancel_choices(category: str, tasks: int) -> dict[str, tuple[str, str]]:
        """Offer no choices, with one bounded evidence line: a category and a task count,
        never an objective or a task identity."""
        try:
            return {}
        finally:
            print("[cancel-choice-refusal] " + json.dumps(
                {"category": category, "tasks": tasks}, separators=(",", ":")), flush=True)

    @staticmethod
    def _natural_cancel_invocation_id() -> str:
        invocation_id = "natural_cancel_" + uuid4().hex
        _validate_identifier(invocation_id, "invocation_id")
        return invocation_id

    @staticmethod
    async def _segments_stream(
        segments: tuple[_ReplaySegment, ...],
    ) -> AsyncIterator[str]:
        for segment in segments:
            await asyncio.sleep(0)
            yield segment.text

    @staticmethod
    async def _announcement_stream(text: str) -> AsyncIterator[str]:
        yield text

    @staticmethod
    def _prompt_updates(
        decisions: tuple[UpdateDecision, ...],
    ) -> tuple[ConversationPromptUpdate, ...]:
        if type(decisions) is not tuple:
            raise TypeError("updates must be an exact tuple")
        if len(decisions) > _MAX_PROMPT_UPDATES:
            raise ValueError("update capacity exceeded")
        updates: list[ConversationPromptUpdate] = []
        previous_sequence = 0
        for candidate in decisions:
            if type(candidate) is not UpdateDecision:
                raise TypeError("updates must contain exact UpdateDecision values")
            decision = UpdateDecision(
                sequence=candidate.sequence,
                completion=candidate.completion,
                kind=candidate.kind,
                text=candidate.text,
                speech_text=candidate.speech_text,
            )
            if decision.kind != UpdateDecisionKind.MENTION_NEXT.value:
                raise ValueError("only mention_next decisions may enter inference")
            if decision.sequence <= previous_sequence:
                raise ValueError("update sequence must be strictly increasing")
            assert decision.text is not None
            updates.append(
                ConversationPromptUpdate(
                    sequence=decision.sequence,
                    task_id=decision.task_id,
                    status=decision.status,
                    text=decision.text,
                )
            )
            previous_sequence = decision.sequence
        return tuple(updates)

    def _raise_if_provider_cleanup_pending(self) -> None:
        for cleanup in tuple(self._provider_cleanup_tasks):
            if cleanup.done():
                self._provider_cleanup_done(cleanup)
        if self._provider_cleanup_tasks:
            refusal = RuntimeError("provider cleanup is still pending")
            try:
                raise refusal
            finally:
                try:
                    print(
                        "[speech-cleanup-refusal] "
                        + json.dumps(
                            {"version": 1, "category": "pending", "pending": 1},
                            separators=(",", ":"),
                        ),
                        flush=True,
                    )
                except BaseException as marker_error:
                    raise refusal from marker_error

    def _provider_cleanup_done(self, cleanup: asyncio.Task[None]) -> None:
        self._provider_cleanup_tasks.discard(cleanup)
        with suppress(BaseException):
            cleanup.result()

    @staticmethod
    def _exception_contains(container: BaseException, target: BaseException) -> bool:
        if container is target:
            return True
        if isinstance(container, BaseExceptionGroup):
            return any(
                StreamingSpeechLoop._exception_contains(candidate, target)
                for candidate in container.exceptions
            )
        return False

    @staticmethod
    def _validity_probe(
        publication: ForegroundPublication,
    ) -> Callable[[], bool]:
        def is_valid() -> bool:
            return publication.is_valid

        return is_valid

    @staticmethod
    def _raise_iteration_or_close_error(
        message: str,
        iteration_error: BaseException | None,
        close_error: BaseException | None,
        *, producer_after_text: bool | None = None,
    ) -> None:
        try:
            if iteration_error is not None and close_error is not None:
                raise BaseExceptionGroup(message, [iteration_error, close_error]) from None
            if iteration_error is not None:
                raise iteration_error
            if close_error is not None:
                raise close_error
        finally:
            if producer_after_text is not None:
                StreamingSpeechLoop._report_producer_failure(
                    iteration_error, close_error, after_text=producer_after_text,
                )

    @staticmethod
    def _report_producer_failure(
        iteration: BaseException | None, close: BaseException | None, *, after_text: bool,
    ) -> None:
        errors = [error for error in (iteration, close) if error is not None]
        if not errors or all(_is_cancellation_only(error) for error in errors):
            return
        kind = "group" if len(errors) > 1 else StreamingSpeechLoop._failure_kind(errors[0])
        with suppress(Exception):
            print("[foreground-failure] " + json.dumps({
                "version": 1, "stage": "producer", "failure_kind": kind,
                "text_phase": "after_text" if after_text else "before_text",
            }, separators=(",", ":")), flush=True)

    @staticmethod
    def _report_consumer_failure(
        error: BaseException,
        *,
        after_publication: bool,
        producer_result: asyncio.Future[None],
    ) -> None:
        # This is the consumer's original exception, before cleanup can replace or group it.
        # Publication evidence is local to this turn; it does not establish model token arrival.
        # Called from a finally, so nothing here may replace the original exception.
        with suppress(Exception):
            # Cancellation-only paths are not failures. The producer's own exception, which
            # the consumer re-raises by awaiting producer_result, was reported by the producer.
            if _is_cancellation_only(error) or (
                producer_result.done()
                and not producer_result.cancelled()
                and producer_result.exception() is error
            ):
                return
            print("[foreground-failure] " + json.dumps({
                "version": 1, "stage": "consumer",
                "failure_kind": StreamingSpeechLoop._failure_kind(error),
                "text_phase": "after_publication" if after_publication else "before_publication",
            }, separators=(",", ":")), flush=True)

    @staticmethod
    def _failure_kind(error: BaseException) -> str:
        # Callers report only non-cancellation failures, so "cancelled" is not a category.
        if isinstance(error, BaseExceptionGroup):
            return "group"
        if type(error) is ModelOutputRefused:
            return "refused"
        return next((label for cls, label in (
            (ValueError, "value"), (TypeError, "type"), (RuntimeError, "runtime"),
            (TimeoutError, "timeout"),
        ) if isinstance(error, cls)), "other")

    @staticmethod
    def _snapshot_speech_chunk(chunk: SpeechChunk) -> SpeechChunk:
        """Revalidate and detach an exact chunk before invoking any field methods."""

        if type(chunk.turn_id) is not str:
            raise TypeError("speech chunk turn_id must be an exact built-in string")
        if type(chunk.chunk_id) is not str:
            raise TypeError("speech chunk chunk_id must be an exact built-in string")
        if type(chunk.text) is not str:
            raise TypeError("speech chunk text must be an exact built-in string")
        audio = chunk.audio
        if type(audio) is not AudioFrame:
            raise TypeError("speech chunk audio must be an exact AudioFrame")
        if type(audio.pcm) is not bytes:
            raise TypeError("speech chunk PCM must be exact bytes")
        if type(audio.sample_rate_hz) is not int:
            raise TypeError("speech chunk sample_rate_hz must be an exact integer")
        if type(audio.channels) is not int:
            raise TypeError("speech chunk channels must be an exact integer")
        return SpeechChunk(
            turn_id=chunk.turn_id,
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            audio=AudioFrame(
                pcm=audio.pcm,
                sample_rate_hz=audio.sample_rate_hz,
                channels=audio.channels,
            ),
            word_timings=chunk.word_timings,
            timing_source=chunk.timing_source,
        )
