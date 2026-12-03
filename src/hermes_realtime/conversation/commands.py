"""Deterministic explicit transcript commands for bounded task control."""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Awaitable, Callable
from typing import Protocol, overload

from hermes_realtime.evidence import (
    CommandAdmissionAuthorityV1,
    CommandDisposition,
    CommandRoutingOutcome,
    CommandRoutingResultV1,
    FinalInputAuthorityV1,
    UserTurnAuthorityV1,
)
from hermes_realtime.evidence.lifecycle import EvidenceConversationAuthorityV1
from hermes_realtime.protocol.identifiers import PRIVATE_RUN_TOKEN as _PRIVATE_AUTHORITY
from hermes_realtime.protocol.identifiers import TASK_ID as _TASK_ID

from .context import ActiveTaskIdentityError, PrivateRunDisclosureError
from .task_proposals import ConversationTaskProposals
from .tasks import TaskCancelOutcome, TaskDispatchOutcome
from .work_tools import WORK_CONTROL_UNAVAILABLE_NOTICE, WorkCommandAdmission

_COMMAND_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,110}\Z")
_MAX_OBJECTIVE_CHARS = 1024
_START_PREFIX = "task:"
_CANCEL_PREFIX = "cancel task:"
_PublicValue = str | int | bool | None
_Observer = Callable[[str, dict[str, _PublicValue]], None]
_CommandAcceptedHook = Callable[[CommandAdmissionAuthorityV1], CommandDisposition]


def _final_input_key(
    authority: FinalInputAuthorityV1 | UserTurnAuthorityV1,
) -> tuple[object, ...]:
    """Private correlation only; no bearer or proposal object is retained."""

    return (
        authority.protocol_version, authority.owner_generation, authority.binding_id,
        authority.binding_generation, authority.consent_epoch_id, authority.logical_session_id,
        authority.utterance_id, authority.source, authority.input_incarnation,
        authority.media_incarnation, authority.typed_sequence,
    )


class _TaskController(Protocol):
    async def dispatch(self, *, objective: str, utterance_id: str) -> TaskDispatchOutcome: ...

    async def request_cancel(
        self,
        task_id: str,
        *,
        reason: str | None = None,
    ) -> TaskCancelOutcome: ...


class _WorkControlSurface(Protocol):
    @property
    def max_objective_chars(self) -> int: ...

    async def submit_start_command(
        self,
        *,
        objective: str,
        invocation_id: str,
    ) -> WorkCommandAdmission: ...

    async def submit_cancel_command(
        self,
        *,
        task_id: str,
        invocation_id: str,
        reason: str = "user requested task cancellation",
    ) -> WorkCommandAdmission: ...


class ConversationTaskCommandRouter:
    """Consume only explicit task commands before foreground inference.

    Commands are typed bytes; speech is always a turn. ``route`` admits a typed
    final to the command grammar. ``route_spoken`` admits a microphone final and
    never reaches that grammar: only a pending proposal confirmation can consume
    it. A command starts no turn, so ``record_user_input`` records its exact text as
    the user row before the command acts; every other final input becomes a
    user row through the turn it starts. ``validate_user_input`` is the store's
    pure check: only its refusal makes a command invalid. A recording failure
    propagates exactly as it would for an ordinary turn. Surface commands await
    bounded admission only; accepted routing consumes input authority but does
    not claim a task acknowledgment. The owned surface settles and projects it.
    """

    def __init__(
        self,
        *,
        observer: _Observer,
        reserve_observer_capacity: Callable[[], None],
        controller: _TaskController | None = None,
        utterance_id_factory: Callable[[], str] | None = None,
        surface: _WorkControlSurface | None = None,
        lifecycle_owner: EvidenceConversationAuthorityV1 | None = None,
        on_command_accepted: _CommandAcceptedHook | None = None,
        validate_user_input: Callable[[str], None] | None = None,
        record_user_input: Callable[[str], Awaitable[None]] | None = None,
        task_proposals: ConversationTaskProposals | None = None,
    ) -> None:
        if validate_user_input is not None and not callable(validate_user_input):
            raise TypeError("validate_user_input must be callable or None")
        if record_user_input is not None and not callable(record_user_input):
            raise TypeError("record_user_input must be callable or None")
        if (validate_user_input is None) is not (record_user_input is None):
            raise ValueError("user input validation and recording are configured together")
        if surface is None and not callable(getattr(controller, "dispatch", None)):
            raise TypeError("controller must provide dispatch()")
        if surface is None and not callable(getattr(controller, "request_cancel", None)):
            raise TypeError("controller must provide request_cancel()")
        if surface is not None:
            if not callable(getattr(surface, "submit_start_command", None)):
                raise TypeError("surface must provide submit_start_command()")
            if not callable(getattr(surface, "submit_cancel_command", None)):
                raise TypeError("surface must provide submit_cancel_command()")
        if not callable(observer):
            raise TypeError("observer must be callable")
        if not callable(reserve_observer_capacity):
            raise TypeError("reserve_observer_capacity must be callable")
        if utterance_id_factory is not None and not callable(utterance_id_factory):
            raise TypeError("utterance_id_factory must be callable or None")
        if (
            lifecycle_owner is not None
            and type(lifecycle_owner) is not EvidenceConversationAuthorityV1
        ):
            raise TypeError("lifecycle_owner must be an exact conversation authority or None")
        if on_command_accepted is not None and not callable(on_command_accepted):
            raise TypeError("on_command_accepted must be callable or None")
        self._controller = controller
        self._observer = observer
        self._reserve = reserve_observer_capacity
        self._utterance_id_factory = utterance_id_factory or (lambda: secrets.token_hex(12))
        self._surface = surface
        self._lifecycle_owner = lifecycle_owner
        self._on_command_accepted = on_command_accepted
        self._validate_user_input = validate_user_input
        self._record_user_input = record_user_input
        self._task_proposals = task_proposals
        self._retired_start_input: tuple[tuple[object, ...], tuple[int, int]] | None = None

    def take_retired_start_reference(self, authority: UserTurnAuthorityV1 | None) -> bool:
        """Take one historical fact for its exact admitted input, never approval authority."""

        note = self._retired_start_input
        if note is None:
            return False
        key, epoch = note
        proposals = self._task_proposals
        if proposals is None or epoch != proposals.input_reference_epoch:
            self._retired_start_input = None
            return False
        if type(authority) is not UserTurnAuthorityV1 or key != _final_input_key(authority):
            # An older queued response must not consume a newer input's reference.
            return False
        self._retired_start_input = None
        return True

    async def _recorded(self, text: str) -> bool:
        """Record one command's user row; False only when the text is refused as invalid."""

        validate, record = self._validate_user_input, self._record_user_input
        if validate is None or record is None:
            return True
        try:
            validate(text)
        except (ValueError, PrivateRunDisclosureError):
            return False
        await record(text)
        return True

    @overload
    async def route(self, text: str) -> bool: ...

    @overload
    async def route(self, text: str, authority: None) -> bool: ...

    @overload
    async def route(
        self,
        text: str,
        authority: FinalInputAuthorityV1,
    ) -> CommandRoutingResultV1: ...

    async def route(
        self,
        text: str,
        authority: FinalInputAuthorityV1 | None = None,
    ) -> bool | CommandRoutingResultV1:
        """Route one typed final: a proposal confirmation, else the command grammar."""

        confirmed = await self._route_confirmation(text, authority)
        if confirmed is not None:
            return confirmed
        stripped = text.strip()
        folded = stripped.casefold()
        start_command = folded.startswith(_START_PREFIX)
        cancel_command = folded.startswith(_CANCEL_PREFIX)
        if (start_command or cancel_command) and not await self._recorded(text):
            self._publish_invalid()
            return self._closed_nonaccepted_result(authority, CommandRoutingOutcome.INVALID)
        if start_command:
            objective = stripped[len(_START_PREFIX) :].strip()
            if not self._valid_objective(objective):
                self._publish_invalid()
                return self._closed_nonaccepted_result(
                    authority,
                    CommandRoutingOutcome.INVALID,
                )
            token = self._utterance_id_factory()
            if type(token) is not str or _COMMAND_TOKEN.fullmatch(token) is None:
                raise RuntimeError("command utterance identifier factory returned an invalid value")
            if self._surface is not None:
                admission = await self._surface.submit_start_command(
                    objective=objective,
                    invocation_id=f"command_{token}",
                )
                return self._surface_admission_result(admission, authority)
            self._reserve()
            controller = self._controller
            if controller is None:
                raise RuntimeError("task command router has no controller")
            dispatch_outcome = await controller.dispatch(
                objective=objective,
                utterance_id=f"utterance_{token}",
            )
            if type(dispatch_outcome) is not TaskDispatchOutcome:
                raise TypeError("task controller returned the wrong dispatch outcome")
            if dispatch_outcome.accepted:
                accepted_result = self._accepted_result(authority)
                try:
                    self._observer(
                        "task_state",
                        {"status": "active", "taskId": dispatch_outcome.task_id},
                    )
                except BaseException as projection_error:
                    try:
                        rollback = await controller.request_cancel(
                            dispatch_outcome.task_id,
                            reason="task state projection failed",
                        )
                        if not rollback.accepted:
                            raise RuntimeError("task projection rollback was rejected")
                    except BaseException as rollback_error:
                        raise BaseExceptionGroup(
                            "task state projection and rollback failed",
                            [projection_error, rollback_error],
                        ) from None
                    raise
            else:
                self._observer(
                    "task_state",
                    {
                        "reason": dispatch_outcome.reason or "Hermes rejected task dispatch",
                        "status": "rejected",
                        "taskId": dispatch_outcome.task_id,
                    },
                )
            if dispatch_outcome.accepted and accepted_result is not None:
                return accepted_result
            if not dispatch_outcome.accepted:
                return self._closed_nonaccepted_result(
                    authority,
                    CommandRoutingOutcome.REJECTED,
                )
            return True
        if cancel_command:
            task_id = stripped[len(_CANCEL_PREFIX) :].strip()
            if _TASK_ID.fullmatch(task_id) is None or _PRIVATE_AUTHORITY.search(task_id):
                self._publish_invalid()
                return self._closed_nonaccepted_result(
                    authority,
                    CommandRoutingOutcome.INVALID,
                )
            if self._surface is not None:
                token = self._utterance_id_factory()
                if type(token) is not str or _COMMAND_TOKEN.fullmatch(token) is None:
                    raise RuntimeError(
                        "command invocation identifier factory returned an invalid value"
                    )
                admission = await self._surface.submit_cancel_command(
                    task_id=task_id,
                    invocation_id=f"command_{token}",
                    reason="user requested task cancellation",
                )
                return self._surface_admission_result(admission, authority)
            self._reserve()
            controller = self._controller
            if controller is None:
                raise RuntimeError("task command router has no controller")
            try:
                cancel_outcome = await controller.request_cancel(
                    task_id,
                    reason="user requested task cancellation",
                )
            except ActiveTaskIdentityError:
                self._observer(
                    "task_state",
                    {"reason": "task is not active", "status": "rejected", "taskId": task_id},
                )
                return self._closed_nonaccepted_result(
                    authority,
                    CommandRoutingOutcome.REJECTED,
                )
            if type(cancel_outcome) is not TaskCancelOutcome:
                raise TypeError("task controller returned the wrong cancel outcome")
            if cancel_outcome.accepted:
                self._observer(
                    "task_state",
                    {"status": "cancelling", "taskId": cancel_outcome.task_id},
                )
                accepted_result = self._accepted_result(authority)
                return True if accepted_result is None else accepted_result
            self._observer(
                "task_state",
                {
                    "reason": cancel_outcome.reason or "Hermes rejected task cancellation",
                    "status": "rejected",
                    "taskId": cancel_outcome.task_id,
                },
            )
            return self._closed_nonaccepted_result(
                authority,
                CommandRoutingOutcome.REJECTED,
            )
        return self._not_command_result(authority)

    @overload
    async def route_spoken(self, text: str) -> bool: ...

    @overload
    async def route_spoken(self, text: str, authority: None) -> bool: ...

    @overload
    async def route_spoken(
        self,
        text: str,
        authority: FinalInputAuthorityV1,
    ) -> CommandRoutingResultV1: ...

    async def route_spoken(
        self,
        text: str,
        authority: FinalInputAuthorityV1 | None = None,
    ) -> bool | CommandRoutingResultV1:
        """Route one microphone final: a proposal confirmation, else an ordinary turn."""

        confirmed = await self._route_confirmation(text, authority)
        return self._not_command_result(authority) if confirmed is None else confirmed

    def intervening_spoken_input(self) -> None:
        """A microphone final consumed without a turn retires a pending proposal (#576).

        It is the non-confirmation outcome of ``_route_confirmation`` without its text:
        the consumed input is never evaluated as a confirmation.
        """

        self._retired_start_input = None
        proposals = self._task_proposals
        if proposals is not None and proposals.has_pending:
            proposals.intervening_input()

    async def _route_confirmation(
        self,
        text: str,
        authority: FinalInputAuthorityV1 | None,
    ) -> bool | CommandRoutingResultV1 | None:
        """Consume a pending proposal confirmation; None when the input is not one."""

        if type(text) is not str:
            raise TypeError("command text must be an exact built-in string")
        self._retired_start_input = None
        proposals = self._task_proposals
        if proposals is None or not proposals.has_pending:
            return None
        confirmation = proposals.confirmation_target(text)
        if confirmation is None:
            retired_start = proposals.has_pending_start
            epoch = proposals.input_reference_epoch
            proposals.intervening_input()
            if (
                retired_start and type(authority) is FinalInputAuthorityV1
                and epoch == proposals.input_reference_epoch
            ):
                self._retired_start_input = (
                    _final_input_key(authority), epoch,
                )
            return None
        if not await self._recorded(text):
            return self._closed_nonaccepted_result(authority, CommandRoutingOutcome.INVALID)
        admission = await proposals.consume_input(text, expected_proposal=confirmation)
        return self._surface_admission_result(admission, authority)

    def _not_command_result(
        self,
        authority: FinalInputAuthorityV1 | None,
    ) -> bool | CommandRoutingResultV1:
        if authority is None:
            return False
        owner = self._lifecycle_owner
        if owner is None:
            self._retired_start_input = None
            raise RuntimeError("command router has no evidence lifecycle owner")
        try:
            user_authority = owner.decline_to_user(authority)
        except BaseException:
            self._retired_start_input = None
            raise
        return CommandRoutingResultV1(
            outcome=CommandRoutingOutcome.NOT_COMMAND,
            command_disposition=None,
            user_turn_authority=user_authority,
        )

    def _surface_admission_result(
        self,
        admission: WorkCommandAdmission,
        authority: FinalInputAuthorityV1 | None,
    ) -> bool | CommandRoutingResultV1:
        if type(admission) is not WorkCommandAdmission:
            raise TypeError("work surface returned the wrong command admission")
        if admission is WorkCommandAdmission.UNAVAILABLE:
            self._publish_invalid(
                reason=WORK_CONTROL_UNAVAILABLE_NOTICE,
                category="work-control-unavailable",
            )
        if admission is not WorkCommandAdmission.ADMITTED:
            return self._closed_nonaccepted_result(authority, CommandRoutingOutcome.REJECTED)
        accepted_result = self._accepted_result(authority)
        return True if accepted_result is None else accepted_result

    def _accepted_result(
        self,
        authority: FinalInputAuthorityV1 | None,
    ) -> CommandRoutingResultV1 | None:
        self._retired_start_input = None
        if authority is None:
            return None
        owner = self._lifecycle_owner
        hook = self._on_command_accepted
        if owner is None or hook is None:
            raise RuntimeError("accepted command evidence is not configured")
        disposition = hook(owner.accept_command(authority))
        if type(disposition) is not CommandDisposition:
            raise TypeError("command evidence hook returned the wrong disposition")
        return CommandRoutingResultV1(
            outcome=CommandRoutingOutcome.ACCEPTED,
            command_disposition=disposition,
            user_turn_authority=None,
        )

    def _closed_nonaccepted_result(
        self,
        authority: FinalInputAuthorityV1 | None,
        outcome: CommandRoutingOutcome,
    ) -> bool | CommandRoutingResultV1:
        self._retired_start_input = None
        if authority is None:
            return True
        owner = self._lifecycle_owner
        if owner is None:
            raise RuntimeError("command router has no evidence lifecycle owner")
        owner.retire_final_input(authority)
        return CommandRoutingResultV1(
            outcome=outcome,
            command_disposition=None,
            user_turn_authority=None,
        )

    def _valid_objective(self, objective: str) -> bool:
        maximum = (
            self._surface.max_objective_chars if self._surface is not None else _MAX_OBJECTIVE_CHARS
        )
        return bool(
            objective and len(objective) <= maximum and _PRIVATE_AUTHORITY.search(objective) is None
        )

    def _publish_invalid(
        self,
        *,
        reason: str = "invalid explicit task command",
        category: str = "invalid-command",
    ) -> None:
        try:
            self._reserve()
            self._observer(
                "task_state",
                {"reason": reason, "status": "rejected", "taskId": None},
            )
        finally:
            print(
                "[task-command-refusal] "
                + json.dumps({"kind": "explicit-command", "category": category})
            )


__all__ = ["ConversationTaskCommandRouter"]
