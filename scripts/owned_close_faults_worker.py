"""Exercise retained close owners after real paired typed and PCM conversations."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import Any

from hermes_realtime.production_observation import (
    CloseResultV1,
    CloseStageObservationV1,
    RolloverCloseObservationV1,
)
from scripts.equivalence_process import (
    _LAUNCHER_COMPONENTS,
    _RETRY_INTERVALS,
    _ROLLOVER_FRAMES,
    _ROLLOVER_MAX_AHEAD,
    _ROLLOVER_RESULTS,
    _bind_owned_close_diagnostic,
    _owned_close_diagnostic,
    _require,
    _valid_rollover_state,
)
from scripts.equivalence_worker import _observation
from scripts.owned_close_faults import ARMS_V1


def _close_record_count(composition: Any, running: Any) -> int | None:
    """Count the append-only records the deliberate fault explains; unknown is never zero."""
    try:
        return len(composition.production_observations(running).records())
    except Exception:
        return None


def _first_close_boundary(composition: Any, running: Any, *, after: int | None = 0) -> str:
    """Snapshot the first unsuccessful close stage recorded after ``after`` expected records."""
    if after is None:
        return "unavailable"
    try:
        observations = composition.production_observations(running)
        records = observations.records()
        if observations.status().trace_complete is not True:
            return "trace_incomplete"
        for record in records[after:]:
            if type(record) is RolloverCloseObservationV1 and not record.settled_by_deadline:
                return "rollover_settlement.timed_out"
            if (
                type(record) is CloseStageObservationV1
                and record.result is not CloseResultV1.SUCCEEDED
            ):
                return f"{record.stage.value}.{record.result.value}"
    except BaseException:
        return "unavailable"
    return "none_observed"


def _remaining_launcher_components(running: Any) -> str:
    """Snapshot the qualification launcher's runtime, verifier and provider close flags."""
    try:
        launcher = running._host
        providers = launcher._provider_closed
        # The full-host qualification always includes its four ordinary providers.
        # Capture adds an evidence runtime at the end.
        if type(providers) is not list or len(providers) not in (4, 5):
            return "unavailable"
        runtime_closed = launcher._runtime_closed
        verifier_connected = launcher._verifier_connected
        if any(type(flag) is not bool for flag in (runtime_closed, verifier_connected, *providers)):
            return "unavailable"
        closed = (runtime_closed, not verifier_connected, *providers)
        return ",".join(
            part for part, settled in zip(_LAUNCHER_COMPONENTS[:len(closed)], closed, strict=True)
            if not settled
        ) or "none"
    except BaseException:
        return "unavailable"


def _rollover_state(running: Any) -> str:
    """Snapshot the evidence runtime's active rollover as fixed tokens only (#634).

    Reads existing state without locks or hooks, so it can neither block on a
    stalled writer nor change what close does.  Any surprise is ``unavailable``.
    """
    try:
        providers = running._host._providers
        if type(providers) not in (list, tuple) or not providers:
            return "unavailable"
        return _runtime_rollover_state(providers[-1])
    except BaseException:
        return "unavailable"


def _retry_snapshot(running: Any, first_at: float | None) -> str:
    """Bound the interval between snapshots, including cleanup, not SQL latency."""
    state = _rollover_state(running)
    if state == "unavailable":
        return state
    bucket = "na"
    if first_at is not None:
        with suppress(BaseException):
            elapsed = monotonic() - first_at
            bucket = next((tag for limit, tag in _RETRY_INTERVALS if elapsed < limit), "ge30s")
    return f"{state},elapsed={bucket}"


def _thread_frame(owner: Any, owner_type: type[Any]) -> str:
    """The owner thread's innermost function as a fixed token; never a path or value.

    Only an exact ``owner_type`` with a live thread is read; anything else is ``na``
    and an unlisted function is ``other``.  Raises propagate to the caller's
    ``unavailable`` fallback.
    """
    if type(owner) is not owner_type:
        return "na"
    ident = owner._thread.ident
    frame = None if ident is None else sys._current_frames().get(ident)
    if frame is None:
        return "na"
    name = frame.f_code.co_name
    token = "lambda" if name == "<lambda>" else name
    return token if token in _ROLLOVER_FRAMES else "other"


def _runtime_rollover_state(runtime: Any) -> str:
    """The same fixed-token snapshot, taken from an evidence runtime directly."""
    try:
        from hermes_realtime.evidence.admission import ReservationError
        from hermes_realtime.evidence.runtime import (
            EvidenceWriterRuntimeOwnerV1,
            HostEvidenceRuntimeV1,
        )
        from hermes_realtime.evidence.sqlite_spool import SQLiteEvidenceWriterDaemonV1

        if type(runtime) is not HostEvidenceRuntimeV1:
            return "unavailable"
        active = runtime._active_rollover
        writer = runtime._writer
        transport = getattr(runtime, "_transport", None)
        if writer is None:
            writer_state, failure = "absent", None
        else:
            writer_state = "alive" if writer.is_running else "dead"
            failure = writer.failure
        deaths: dict[type[BaseException], str] = {
            ReservationError: "ReservationError", RuntimeError: "RuntimeError",
            AssertionError: "AssertionError", ValueError: "ValueError", TypeError: "TypeError",
            KeyError: "KeyError", OSError: "OSError", TimeoutError: "TimeoutError",
        }
        death = "none" if failure is None else deaths.get(type(failure), "other")
        if active is None:
            queued = fired = result = ahead = "na"
            kind = "cleared"
        else:
            preparation = active[0]
            item, ticket = preparation.item, preparation.ticket
            queued = "0" if item is None else "1"
            fired = "1" if ticket.event.is_set() else "0"
            disposition = ticket.result
            result = "none" if disposition is None else (
                disposition.value if disposition.value in _ROLLOVER_RESULTS else "other"
            )
            ahead = "na"
            queue = runtime._queue
            if item is not None and queue is not None:
                ordered = tuple(queue._ordered)
                position = next(
                    (index for index, queued_item in enumerate(ordered) if queued_item is item),
                    None,
                )
                ahead = "out" if position is None else str(min(position, _ROLLOVER_MAX_AHEAD))
            if fired == "1":
                kind = "late_signal"
            elif item is None:
                kind = "not_queued"
            elif writer_state == "alive":
                kind = "writer_in_item" if ahead == "out" else "writer_behind"
            elif failure is None:
                kind = "writer_stopped"
            else:
                kind = "completion_raised" if ahead == "out" else "writer_died"
        value = (
            f"class={kind},queued={queued},fired={fired},result={result},"
            f"active={'0' if active is None else '1'},writer={writer_state},"
            f"ahead={ahead},death={death},"
            f"writer_frame={_thread_frame(writer, EvidenceWriterRuntimeOwnerV1)},"
            f"spool_frame={_thread_frame(transport, SQLiteEvidenceWriterDaemonV1)}"
        )
        return value if _valid_rollover_state(value) else "unavailable"
    except BaseException:
        return "unavailable"


class _CloseFault:
    """Fault only the deterministic provider callback, preserving its real caller."""

    def __init__(
        self, arm: str, failure_observer: Callable[[str, BaseException], None] | None = None,
    ) -> None:
        self.retry = arm.startswith("retry")
        self.cancelled = arm.startswith("cancelled")
        self.events: list[str] = []
        self.entered, self.release = asyncio.Event(), asyncio.Event()
        self.calls = 0
        self.failure_observer = failure_observer
        self.close_boundary: str | None = None
        self.launcher_remaining: str | None = None
        self.rollover_first: str | None = None
        self.rollover_retry: str | None = None
        self.expected_records: int | None = 0

    def _failed(self, phase: str, error: BaseException) -> None:
        if self.failure_observer is not None:
            with suppress(BaseException):
                self.failure_observer(phase, error)

    async def close(self) -> None:
        self.calls += 1
        self.events.append("provider_entered")
        self.entered.set()
        if self.retry and self.calls == 1:
            self.events.append("provider_failed")
            raise RuntimeError("qualification provider close fault")
        if self.cancelled:
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.events.append("provider_cancelled")
                raise
        self.events.append("provider_returned")

    async def drive(self, composition: Any, running: Any) -> None:
        tasks: list[asyncio.Task[None]] = []
        first_at: float | None = None
        phase = "close_first"
        try:
            if self.retry:
                try:
                    await composition.close_host(running)
                except RuntimeError as error:
                    _require(
                        str(error) == "qualification provider close fault", "wrong close fault"
                    )
                    self.events.append("caller_failed")
                    self.expected_records = _close_record_count(composition, running)
                else:
                    raise ValueError("provider close fault was not observed")
                previous = running._host._close_operation
                phase = "close_retry"
                await composition.retry_owned_close(running)
                _require(
                    running._host._close_operation is not previous, "failed owner was not retried"
                )
                self.events.append("retry_returned")
            elif self.cancelled:
                phase = "close_wait_provider"
                first = asyncio.create_task(composition.close_host(running))
                tasks.append(first)
                entered = asyncio.create_task(self.entered.wait())
                try:
                    await asyncio.wait((first, entered), return_when=asyncio.FIRST_COMPLETED)
                    if first.done():
                        await first
                        raise ValueError("close returned before the held provider callback")
                finally:
                    entered.cancel()
                    await asyncio.gather(entered, return_exceptions=True)
                owner = running._host._close_operation
                phase = "close_join_owner"
                join = asyncio.create_task(composition.retry_owned_close(running))
                tasks.append(join)
                await asyncio.sleep(0)
                _require(
                    owner is running._host._close_operation
                    and not owner.done() and not join.done(),
                    "second caller did not join the pending owner",
                )
                first.cancel()
                phase = "close_cancel_caller"
                try:
                    await first
                except asyncio.CancelledError:
                    self.events.append("caller_cancelled")
                else:
                    raise ValueError("first close caller was not cancelled")
                _require(not owner.done() and not join.done(), "caller cancellation stopped close")
                self.events.append("provider_released")
                phase = "close_release_provider"
                self.release.set()
                await join
                _require(owner is running._host._close_operation, "join replaced the owned close")
                self.events.append("join_returned")
            else:
                await composition.close_host(running)
                self.events.append("caller_returned")
            host = running._host
            phase = "close_validate"
            _require(
                host._closed and host._runtime_closed and all(host._provider_closed)
                and host._close_operation.done() and not host._close_operation.cancelled()
                and host._close_operation.exception() is None
                and all(task.done() for task in tasks)
                and self.calls == (2 if self.retry else 1),
                "owned close retained unfinished stages or callers",
            )
        except BaseException as error:
            # Snapshot before the cleanup retry below can append to the trace.
            self.close_boundary = _first_close_boundary(
                composition, running, after=self.expected_records,
            )
            if self.close_boundary == "launcher.failed":
                self.launcher_remaining = _remaining_launcher_components(running)
            if self.close_boundary == "rollover_settlement.timed_out":
                with suppress(BaseException):
                    first_at = monotonic()
                self.rollover_first = _rollover_state(running)
            self._failed(phase, error)
            raise
        finally:
            self.release.set()
            # Even a failed observation must release its fault gate and join cleanup.
            try:
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                if not running._host._closed:
                    try:
                        await composition.retry_owned_close(running)
                    finally:
                        # After the retry returns or raises: a real close-stage
                        # interval past the first snapshot, so progress shows (#634).
                        if self.close_boundary == "rollover_settlement.timed_out":
                            self.rollover_retry = _retry_snapshot(running, first_at)
            except BaseException as error:
                self._failed("close_cleanup", error)
                raise


async def _run_arm(name: str, workspace: Path, livekit_url: str, key: bytes) -> dict[str, Any]:
    from tests.integration.test_qualification_full_host_ingress import (
        _run_non_mutation_arm,
        _Synthesizer,
    )

    first_failure: dict[str, str] | None = None
    first_observed: tuple[str, BaseException, str | None] | None = None

    def observe_failure(phase: str, error: BaseException) -> None:
        nonlocal first_failure, first_observed
        if first_failure is None:
            first_observed = (phase, error, fault.close_boundary)
            first_failure = _owned_close_diagnostic(
                name, phase, error, close_boundary=fault.close_boundary,
                launcher_remaining=fault.launcher_remaining,
                rollover_first=fault.rollover_first,
            )

    def with_rollover_retry() -> dict[str, str] | None:
        # The retry snapshot is taken after the first failure was observed; add it
        # only to that same first failure, and never let this replace the result.
        try:
            if first_observed is None or fault.rollover_retry is None:
                return first_failure
            phase, error, boundary = first_observed
            return _owned_close_diagnostic(
                name, phase, error, close_boundary=boundary,
                launcher_remaining=fault.launcher_remaining,
                rollover_first=fault.rollover_first, rollover_retry=fault.rollover_retry,
            )
        except BaseException:
            return first_failure

    fault = _CloseFault(name, observe_failure)
    observed: list[dict[str, Any]] = []

    def synthesizer_factory() -> Any:
        synthesizer = _Synthesizer()
        synthesizer.close = fault.close
        return synthesizer

    def observe(
        raw: tuple[object, ...],
        metadata: tuple[object, ...],
        complete: bool,
        consent_path: str,
    ) -> None:
        observed.append(
            _observation(name, raw, metadata, key, complete, consent_path=consent_path)
        )

    try:
        await _run_non_mutation_arm(
            tmp_path=workspace,
            capture=name.endswith("consented"), consent=name.endswith("consented"),
            writer_fault=False, livekit_url=livekit_url,
            typed_stimulus="deliberately different typed stimulus"
            if name == "perturbed" else "paired typed stimulus",
            synthesizer_factory=synthesizer_factory, close_driver=fault.drive, observe=observe,
            failure_observer=observe_failure,
        )
    except BaseException as error:
        with suppress(BaseException):
            _bind_owned_close_diagnostic(error, with_rollover_retry())
        raise
    _require(len(observed) == 1, "close observation is disconnected or duplicated")
    observed[0]["owner_events"] = fault.events
    return observed[0]


async def observe_owned_close_faults(workspace: Path, livekit_url: str) -> dict[str, Any]:
    key = os.urandom(32)
    cases = [await _run_arm(name, workspace, livekit_url, key) for name in ARMS_V1]
    return {"arm": "owned_close_faults", "cases": cases}
