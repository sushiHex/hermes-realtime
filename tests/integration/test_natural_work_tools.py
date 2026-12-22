from __future__ import annotations

import asyncio
import json
import re
import socket
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from itertools import count
from types import MethodType
from typing import Any, cast

import pytest
from aiohttp import web

from hermes_realtime.conversation import (
    ConversationContextStore,
    ConversationTaskController,
    ConversationUpdateExecutor,
    ConversationWorkControlSurface,
    ForegroundTurnCoordinator,
    StreamingSpeechLoop,
    WorkStartResult,
)
from hermes_realtime.conversation.natural_cancel import HostCancelRequest
from hermes_realtime.conversation.task_proposals import (
    ConversationTaskProposals,
    HostTaskProposalRequest,
    TaskProposal,
)
from hermes_realtime.conversation.task_status import TaskStatusSnapshot
from hermes_realtime.conversation.work_tools import WorkCommandAdmission
from hermes_realtime.conversation.worker import ConversationSessionWorker
from hermes_realtime.integration import HermesApiConfig, HermesApiTaskSession
from hermes_realtime.providers.codex_app_server import CodexAppServerStreamingInference
from hermes_realtime.speech import AudioFrame, DeliveredSpeechLedger, Transcript, VoiceActivity
from tests.conversation.test_confirmed_multi_cancel import Nominations, _say
from tests.conversation.test_streaming import RecordingPlayback, SegmentSynthesizer
from tests.support.automatic_gc import no_automatic_gc

_API_RUN_ID = "run_0123456789abcdef"
_SECOND_API_RUN_ID = "run_123456789abcdef0"
_PROTOCOL_RUN_ID = "deleg_cross_layer_private"
_BEARER = "cross-layer-test-bearer-value-32-characters"
_PRIVATE_DELEGATION_NAMESPACE = re.compile(r"deleg_[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_PRIVATE_RUN_NAMESPACE = re.compile(
    r"(?<![A-Za-z0-9_-])run_[A-Za-z0-9][A-Za-z0-9_-]{15,127}"
    r"(?![A-Za-z0-9_-])"
)


def _available_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _capabilities() -> dict[str, object]:
    return {
        "object": "hermes.api_server.capabilities",
        "platform": "hermes-agent",
        "model": "test-model",
        "auth": {"type": "bearer", "required": True},
        "runtime": {
            "mode": "server_agent",
            "tool_execution": "server",
            "split_runtime": False,
        },
        "features": {
            "run_submission": True,
            "run_status": True,
            "run_events_sse": True,
            "run_stop": True,
            "run_approval_response": True,
            "approval_events": True,
        },
        "endpoints": {
            "runs": {"method": "POST", "path": "/v1/runs"},
            "run_status": {"method": "GET", "path": "/v1/runs/{run_id}"},
            "run_events": {
                "method": "GET",
                "path": "/v1/runs/{run_id}/events",
            },
            "run_approval": {
                "method": "POST",
                "path": "/v1/runs/{run_id}/approval",
            },
            "run_stop": {
                "method": "POST",
                "path": "/v1/runs/{run_id}/stop",
            },
        },
    }


@dataclass(slots=True)
class StubRun:
    status: str = "running"
    terminal_ready: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass(slots=True)
class HermesApiStub:
    mode: str = "accepted"
    create_gate: asyncio.Event = field(default_factory=asyncio.Event)
    create_entered: asyncio.Event = field(default_factory=asyncio.Event)
    events_connected: asyncio.Event = field(default_factory=asyncio.Event)
    # Allocate both gates before create_gate can block, so cleanup can release late starts.
    runs: dict[str, StubRun] = field(
        default_factory=lambda: {_API_RUN_ID: StubRun(), _SECOND_API_RUN_ID: StubRun()}
    )
    posts: list[dict[str, object]] = field(default_factory=list)
    stop_calls: int = 0
    stopped_run_ids: list[str] = field(default_factory=list)
    terminal_text: str = "Cross-layer work completed."

    def __post_init__(self) -> None:
        if self.mode not in {
            "accepted",
            "disconnect",
            "rejected",
            "timeout",
        }:
            raise ValueError("unsupported Hermes API stub mode")
        if self.mode != "timeout":
            self.create_gate.set()

    async def capabilities(self, request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == f"Bearer {_BEARER}"
        return web.json_response(_capabilities())

    async def create_run(self, request: web.Request) -> web.StreamResponse:
        assert request.headers["Authorization"] == f"Bearer {_BEARER}"
        body = await request.json()
        assert type(body) is dict
        self.posts.append(cast(dict[str, object], body))
        assert len(self.posts) <= len(self.runs)
        run_id = _API_RUN_ID if len(self.posts) == 1 else _SECOND_API_RUN_ID
        self.create_entered.set()
        await self.create_gate.wait()
        if self.mode == "disconnect":
            transport = request.transport
            assert transport is not None
            transport.close()
            await asyncio.sleep(0)
            return web.Response(status=202)
        if self.mode == "rejected":
            return web.json_response(
                {
                    "error": {
                        "internal": {
                            "run": _API_RUN_ID,
                            "delegation": _PROTOCOL_RUN_ID,
                        }
                    }
                },
                status=503,
            )
        return web.json_response(
            {"run_id": run_id, "status": "started"},
            status=202,
        )

    async def events(self, request: web.Request) -> web.StreamResponse:
        run_id = request.match_info["run_id"]
        assert run_id in {_API_RUN_ID, _SECOND_API_RUN_ID}
        response = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream"},
        )
        await response.prepare(request)
        self.events_connected.set()
        run = self.runs[run_id]
        await run.terminal_ready.wait()
        payload: dict[str, object] = {
            "event": f"run.{run.status}",
            "run_id": run_id,
        }
        if run.status == "completed":
            payload["output"] = (
                f"<voice>{self.terminal_text}</voice><detail>{self.terminal_text}</detail>"
            )
        elif run.status == "failed":
            payload["error"] = self.terminal_text
        await response.write(f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode())
        await response.write_eof()
        return response

    async def stop(self, request: web.Request) -> web.Response:
        run_id = request.match_info["run_id"]
        assert run_id in {_API_RUN_ID, _SECOND_API_RUN_ID}
        self.stop_calls += 1
        self.stopped_run_ids.append(run_id)
        self.runs[run_id].status = "stopping"
        return web.json_response({"run_id": run_id, "status": "stopping"})

    async def run_status(self, request: web.Request) -> web.Response:
        run_id = request.match_info["run_id"]
        assert run_id in {_API_RUN_ID, _SECOND_API_RUN_ID}
        payload: dict[str, object] = {
            "run_id": run_id,
            "status": self.runs[run_id].status,
        }
        if self.runs[run_id].status == "completed":
            payload["output"] = (
                f"<voice>{self.terminal_text}</voice><detail>{self.terminal_text}</detail>"
            )
        return web.json_response(payload)

    def complete(self, *, run_id: str = _API_RUN_ID, status: str = "completed") -> None:
        if status not in {"completed", "cancelled", "failed"}:
            raise ValueError("unsupported terminal status")
        run = self.runs[run_id]
        run.status = status
        run.terminal_ready.set()


class ToolCallingCodexTransport:
    def __init__(
        self,
        *,
        tool: str,
        arguments: dict[str, object],
        thread_id: str,
        turn_id: str,
        call_id: str,
        duplicate_request: bool = False,
        second_model_call: bool = False,
        hold_for_interrupt: bool = False,
        evidence_identity: tuple[str, str, str] | None = None,
        allow_unadvertised_tool: bool = False,
    ) -> None:
        self.tool = tool
        self.arguments = arguments
        self.thread_id = thread_id
        self.turn_id = turn_id
        self.call_id = call_id
        self.duplicate_request = duplicate_request
        self.second_model_call = second_model_call
        self.hold_for_interrupt = hold_for_interrupt
        self.allow_unadvertised_tool = allow_unadvertised_tool
        (
            self.evidence_thread_id,
            self.evidence_turn_id,
            self.evidence_call_id,
        ) = evidence_identity or (thread_id, turn_id, call_id)
        self.second_call_id = f"{self.evidence_call_id}_second"
        self.sent: list[dict[str, object]] = []
        self.incoming: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        self.tool_responses: list[dict[str, object]] = []
        self.advertised_tools: set[str] = set()
        self.turn_started = asyncio.Event()
        self.tool_requested = asyncio.Event()
        self.tool_responded = asyncio.Event()
        self.closed = False

    async def send(self, message: Mapping[str, object]) -> None:
        copied = dict(message)
        self.sent.append(copied)
        method = copied.get("method")
        request_id = copied.get("id")
        if method == "initialize":
            await self.incoming.put({"id": request_id, "result": {}})
            return
        if method == "model/list":
            await self.incoming.put(
                {
                    "id": request_id,
                    "result": {
                        "data": [
                            {
                                "defaultReasoningEffort": "low",
                                "description": "test model",
                                "displayName": "GPT-5.6 Terra",
                                "hidden": False,
                                "id": "gpt-5.6-terra",
                                "isDefault": True,
                                "model": "gpt-5.6-terra",
                                "supportedReasoningEfforts": [
                                    {
                                        "description": "Quick",
                                        "reasoningEffort": "low",
                                    }
                                ],
                            }
                        ],
                        "nextCursor": None,
                    },
                }
            )
            return
        if method == "thread/start":
            params = cast(dict[str, object], copied["params"])
            dynamic_tools = cast(list[dict[str, object]], params["dynamicTools"])
            assert len(dynamic_tools) == 1
            namespace = dynamic_tools[0]
            assert set(namespace) == {"type", "name", "description", "tools"}
            assert (namespace["type"], namespace["name"], namespace["description"]) == (
                "namespace", "hermes", "Host",
            )
            functions = cast(list[dict[str, object]], namespace["tools"])
            assert 1 <= len(functions) <= 16
            assert all(
                type(function) is dict and function.get("type") == "function"
                and type(function.get("name")) is str
                and 1 <= len(cast(str, function["name"])) <= 64
                for function in functions
            )
            self.advertised_tools = {cast(str, item["name"]) for item in functions}
            await self.incoming.put(
                {
                    "id": request_id,
                    "result": {
                        "thread": {"id": self.thread_id},
                        "model": "gpt-5.6-terra",
                        "modelProvider": "openai",
                    },
                }
            )
            return
        if method == "turn/start":
            await self._start_tool_call(request_id)
            return
        if method == "turn/interrupt":
            await self.incoming.put({"id": request_id, "result": {}})
            await self._complete_turn("interrupted")
            return
        if request_id in {91, 92, 93} and "result" in copied:
            self.tool_responses.append(copied)
            if self.duplicate_request and len(self.tool_responses) == 1:
                await self._request_tool(92, call_id=self.evidence_call_id)
                return
            first_response_count = 2 if self.duplicate_request else 1
            if self.second_model_call and len(self.tool_responses) == first_response_count:
                await self._complete_tool(
                    copied,
                    call_id=self.evidence_call_id,
                )
                await self._start_model_call(self.second_call_id)
                await self._request_tool(93, call_id=self.second_call_id)
                return
            self.tool_responded.set()
            completed_call_id = self.second_call_id if request_id == 93 else self.evidence_call_id
            await self._complete_tool(copied, call_id=completed_call_id)
            if not self.hold_for_interrupt:
                await self._complete_with_assistant(self.tool_responses[0])

    async def _start_tool_call(self, request_id: object) -> None:
        if not self.allow_unadvertised_tool and self.tool not in self.advertised_tools:
            raise AssertionError(f"fake Codex attempted unadvertised dynamic tool {self.tool!r}")
        await self.incoming.put(
            {
                "id": request_id,
                "result": {
                    "turn": {
                        "id": self.turn_id,
                        "items": [],
                        "status": "inProgress",
                    }
                },
            }
        )
        self.turn_started.set()
        await self._start_model_call(self.evidence_call_id)
        await self._request_tool(91, call_id=self.evidence_call_id)

    async def _start_model_call(self, call_id: str) -> None:
        item = {
            "id": call_id,
            "type": "dynamicToolCall",
            "tool": self.tool,
            "namespace": "hermes",
            "arguments": self.arguments,
            "status": "inProgress",
        }
        await self.incoming.put(
            {
                "method": "item/started",
                "params": {
                    "threadId": self.evidence_thread_id,
                    "turnId": self.evidence_turn_id,
                    "item": item,
                    "startedAtMs": 1,
                },
            }
        )

    async def _request_tool(self, request_id: int, *, call_id: str) -> None:
        await self.incoming.put(
            {
                "id": request_id,
                "method": "item/tool/call",
                "params": {
                    "threadId": self.evidence_thread_id,
                    "turnId": self.evidence_turn_id,
                    "callId": call_id,
                    "namespace": "hermes",
                    "tool": self.tool,
                    "arguments": self.arguments,
                },
            }
        )
        self.tool_requested.set()

    async def _complete_tool(
        self,
        response: dict[str, object],
        *,
        call_id: str,
    ) -> None:
        result = cast(dict[str, object], response["result"])
        await self.incoming.put(
            {
                "method": "item/completed",
                "params": {
                    "threadId": self.evidence_thread_id,
                    "turnId": self.evidence_turn_id,
                    "completedAtMs": 2,
                    "item": {
                        "id": call_id,
                        "type": "dynamicToolCall",
                        "tool": self.tool,
                        "namespace": "hermes",
                        "arguments": self.arguments,
                        "status": ("completed" if result["success"] is True else "failed"),
                        "contentItems": result["contentItems"],
                        "success": result["success"],
                    },
                },
            }
        )

    async def _complete_with_assistant(
        self,
        response: dict[str, object],
    ) -> None:
        payload = _tool_payload(response)
        if payload == {"proposed": True, "host_applies_start_policy": True}:
            delta = "Please confirm the proposed task."
        elif payload["state"] == "cancelling":
            delta = "I requested cancellation."
        elif payload["accepted"] is True:
            delta = "I started it."
        else:
            delta = "I couldn't start that work."
        await self.incoming.put(
            {
                "method": "item/agentMessage/delta",
                "params": {
                    "threadId": self.thread_id,
                    "turnId": self.turn_id,
                    "itemId": f"assistant_{self.call_id}",
                    "delta": delta,
                },
            }
        )
        await self._complete_turn("completed")

    async def _complete_turn(self, status: str) -> None:
        await self.incoming.put(
            {
                "method": "turn/completed",
                "params": {
                    "threadId": self.thread_id,
                    "turn": {
                        "id": self.turn_id,
                        "items": [],
                        "status": status,
                    },
                },
            }
        )

    async def receive(self) -> Mapping[str, object]:
        return await self.incoming.get()

    async def close(self) -> None:
        self.closed = True


class _TypedInputVad:
    def process(self, frame: AudioFrame) -> VoiceActivity:
        del frame
        return VoiceActivity.SILENCE


class _TypedInputTranscriber:
    async def push(self, frame: AudioFrame) -> tuple[Transcript, ...]:
        del frame
        return ()

    async def finish_utterance(self) -> Transcript | None:
        return None

    async def cancel(self) -> None:
        return None


@dataclass(slots=True)
class NaturalWorkRuntime:
    stub: HermesApiStub
    runner: web.AppRunner
    context: ConversationContextStore
    controller: ConversationTaskController
    surface: ConversationWorkControlSurface
    proposals: ConversationTaskProposals
    browser_events: list[tuple[str, dict[str, str | int | bool | None]]]
    cancel_attempts: list[tuple[str, str | None]]
    runtime_name: str
    work_tool_timeout_seconds: float = 0.75
    inferences: list[CodexAppServerStreamingInference] = field(default_factory=list)
    _transport_counter: Any = field(default_factory=lambda: count(1))
    offered: list[TaskProposal] = field(default_factory=list)
    proposal_offered: asyncio.Event = field(default_factory=asyncio.Event)

    async def collect(self, stream: AsyncIterator[Any]) -> list[Any]:
        segments = []
        async for segment in stream:
            if type(segment) is HostTaskProposalRequest:
                self.offered.append(self.proposals.offer(segment))
                self.proposal_offered.set()
            segments.append(segment)
        return segments

    async def confirm(self, proposal: TaskProposal | None = None) -> WorkCommandAdmission:
        target = self.offered[-1] if proposal is None else proposal
        return await self.proposals.decide(
            participant="browser_user", generation=1, proposal_id=target.proposal_id,
            objective=target.objective, decision="confirm",
        )

    async def settle(self, proposal: TaskProposal | None = None) -> WorkStartResult:
        target = self.offered[-1] if proposal is None else proposal
        # Observe the real operation created by host admission; never submit another start.
        binding = self.surface._bindings["confirmed_" + target.proposal_id]
        return await asyncio.wait_for(asyncio.shield(binding.operation), timeout=1)


    def new_inference(
        self,
        *,
        tool: str = "start_work",
        arguments: dict[str, object] | None = None,
        duplicate_request: bool = False,
        second_model_call: bool = False,
        hold_for_interrupt: bool = False,
        evidence_identity: tuple[str, str, str] | None = None,
        allow_unadvertised_tool: bool = False,
    ) -> tuple[CodexAppServerStreamingInference, ToolCallingCodexTransport]:
        index = next(self._transport_counter)
        transport = ToolCallingCodexTransport(
            tool=tool,
            arguments=(
                {"objective": "Inspect the release evidence"} if arguments is None else arguments
            ),
            thread_id=f"thread_{self.runtime_name}_{index}",
            turn_id=f"turn_{self.runtime_name}_{index}",
            call_id=f"call_{self.runtime_name}_{index}",
            duplicate_request=duplicate_request,
            second_model_call=second_model_call,
            hold_for_interrupt=hold_for_interrupt,
            evidence_identity=evidence_identity,
            allow_unadvertised_tool=allow_unadvertised_tool,
        )
        inference = CodexAppServerStreamingInference(
            model="gpt-5.6-terra",
            effort="low",
            transport_factory=lambda: transport,
            request_timeout_seconds=1,
            work_tool_timeout_seconds=self.work_tool_timeout_seconds,
        )
        inference.bind_work_tools(self.proposals)
        self.inferences.append(inference)
        return inference, transport

    async def invoke(
        self,
        text: str,
        *,
        tool: str = "start_work",
        arguments: dict[str, object] | None = None,
        duplicate_request: bool = False,
        second_model_call: bool = False,
        evidence_identity: tuple[str, str, str] | None = None,
        allow_unadvertised_tool: bool = False,
    ) -> tuple[list[Any], ToolCallingCodexTransport]:
        self.context.record_user_transcript(Transcript(text=text, final=True))
        inference, transport = self.new_inference(
            tool=tool,
            arguments=arguments,
            duplicate_request=duplicate_request,
            second_model_call=second_model_call,
            evidence_identity=evidence_identity,
            allow_unadvertised_tool=allow_unadvertised_tool,
        )
        segments = await self.collect(inference.stream(
            self.context.snapshot(), turn_id=f"foreground_{len(self.inferences)}",
        ))
        _assert_model_visible_values_are_private_token_free(
            segments,
            transport.sent,
            transport.tool_responses,
            self.context.snapshot(),
            self.browser_events,
        )
        return segments, transport

    async def invoke_typed(
        self,
        text: str,
    ) -> tuple[list[Any], ToolCallingCodexTransport]:
        inference, transport = self.new_inference()
        segments: list[Any] = []
        executor = object.__new__(ConversationUpdateExecutor)
        response_reservation = object()

        def start(actions: ConversationUpdateExecutor) -> None:
            del actions

        async def respond(
            actions: ConversationUpdateExecutor,
            turn_id: str,
            transcript: Transcript,
            authority: object | None = None,
            *,
            reservation: object,
            typed_input: object | None = None,
        ) -> None:
            del actions
            assert authority is None
            assert reservation is response_reservation
            self.context.record_user_transcript(transcript)
            segments.extend(await self.collect(inference.stream(
                self.context.snapshot(), turn_id=turn_id,
            )))

        async def cancel_foreground(
            actions: ConversationUpdateExecutor,
            **_kwargs: object,
        ) -> None:
            del actions
            await inference.cancel("session_1_turn_1")

        async def close(actions: ConversationUpdateExecutor) -> None:
            del actions

        def reserve_response(actions: ConversationUpdateExecutor) -> object:
            del actions
            return response_reservation

        def release_response(
            actions: ConversationUpdateExecutor,
            reservation: object,
        ) -> None:
            del actions
            assert reservation is response_reservation

        executor.start = MethodType(start, executor)  # type: ignore[method-assign]
        executor.reserve_response = MethodType(  # type: ignore[method-assign]
            reserve_response,
            executor,
        )
        executor.release_response = MethodType(  # type: ignore[method-assign]
            release_response,
            executor,
        )
        executor.respond = MethodType(respond, executor)  # type: ignore[method-assign]
        executor.cancel_foreground = MethodType(  # type: ignore[method-assign]
            cancel_foreground,
            executor,
        )
        executor._cancel_foreground_for_cleanup = MethodType(  # type: ignore[method-assign]
            cancel_foreground,
            executor,
        )
        executor.close = MethodType(close, executor)  # type: ignore[method-assign]
        worker = ConversationSessionWorker(
            participant_identity="browser_user",
            session_generation=1,
            vad=_TypedInputVad(),
            stt=_TypedInputTranscriber(),
            actions=executor,
        )
        worker.start()
        try:
            await worker.submit_final_transcript(
                participant_identity="browser_user",
                session_generation=1,
                typed_sequence=1,
                text=text,
            )
            await worker.wait_for_responses()
        finally:
            await worker.close()
        _assert_model_visible_values_are_private_token_free(
            segments,
            transport.sent,
            transport.tool_responses,
            self.context.snapshot(),
            self.browser_events,
        )
        return segments, transport

    async def close(self) -> None:
        self.proposals.close_binding()
        # Release owned stub requests even if an assertion failed before acknowledgment.
        self.stub.create_gate.set()
        for run_id, run in self.stub.runs.items():
            if not run.terminal_ready.is_set():
                self.stub.complete(run_id=run_id, status="cancelled")
        failures: list[BaseException] = []
        if self.context.snapshot().active_tasks:
            while self.context.snapshot().active_tasks:
                try:
                    await asyncio.wait_for(
                        self.controller.next_completion(),
                        timeout=1,
                    )
                except BaseException as error:
                    failures.append(error)
                    break
        for inference in reversed(self.inferences):
            try:
                await inference.close()
            except BaseException as error:
                failures.append(error)
        for close in (
            self.surface.close,
            self.controller.close,
            self.runner.cleanup,
        ):
            try:
                await close()
            except BaseException as error:
                failures.append(error)
        if failures:
            raise BaseExceptionGroup("natural work runtime cleanup failed", failures)


async def _runtime(
    *,
    mode: str = "accepted",
    request_timeout_seconds: float = 1,
    runtime_name: str = "cross",
    start_projection_gate: Any = None,
    work_tool_timeout_seconds: float = 0.75,
) -> NaturalWorkRuntime:
    port = _available_port()
    stub = HermesApiStub(mode=mode)
    app = web.Application()
    app.router.add_get("/v1/capabilities", stub.capabilities)
    app.router.add_post("/v1/runs", stub.create_run)
    app.router.add_get("/v1/runs/{run_id}/events", stub.events)
    app.router.add_get("/v1/runs/{run_id}", stub.run_status)
    app.router.add_post("/v1/runs/{run_id}/stop", stub.stop)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()

    context = ConversationContextStore(max_item_chars=1024)
    private_identifiers = count(1)
    session = HermesApiTaskSession(
        config=HermesApiConfig(
            base_url=f"http://127.0.0.1:{port}",
            bearer=_BEARER,
            request_timeout_seconds=request_timeout_seconds,
            settlement_timeout_seconds=0.2,
            settlement_poll_seconds=0.01,
        ),
        session_id="session_cross_layer",
        private_id_factory=lambda: (
            "cross_layer_private"
            if (identifier := next(private_identifiers)) == 1
            else f"cross_layer_private_{identifier}"
        ),
    )
    try:
        await session.start()
    except BaseException:
        try:
            await session.close()
        finally:
            await runner.cleanup()
        raise
    identifiers = count(1)
    controller = ConversationTaskController(
        context=context,
        session=session,
        session_id="session_cross_layer",
        id_factory=lambda: f"cross{next(identifiers)}",
    )
    cancel_attempts: list[tuple[str, str | None]] = []

    class RecordingController:
        def task_status(self) -> TaskStatusSnapshot:
            return controller.task_status()

        async def has_terminal(self, task_id: str) -> bool:
            return await controller.has_terminal(task_id)

        async def dispatch(self, *, objective: str, utterance_id: str) -> Any:
            return await controller.dispatch(
                objective=objective,
                utterance_id=utterance_id,
            )

        async def request_cancel(
            self,
            task_id: str,
            *,
            reason: str | None = None,
        ) -> Any:
            cancel_attempts.append((task_id, reason))
            return await controller.request_cancel(task_id, reason=reason)

    browser_events: list[tuple[str, dict[str, str | int | bool | None]]] = []
    surface = ConversationWorkControlSurface(
        controller=RecordingController(),
        context=context,
        observer=lambda kind, data: browser_events.append((kind, dict(data))),
        reserve_observer_capacity=lambda: None,
        utterance_id_factory=lambda: "cross_layer_utterance",
        start_projection_gate=start_projection_gate,
    )
    proposals = ConversationTaskProposals(
        surface=surface, observer=lambda kind, data: browser_events.append((kind, dict(data))),
    )
    proposals.bind("browser_user", 1)
    return NaturalWorkRuntime(
        stub=stub,
        runner=runner,
        context=context,
        controller=controller,
        surface=surface,
        proposals=proposals,
        browser_events=browser_events,
        cancel_attempts=cancel_attempts,
        runtime_name=runtime_name,
        work_tool_timeout_seconds=work_tool_timeout_seconds,
    )


def _tool_payload(response: Mapping[str, object]) -> dict[str, object]:
    result = cast(dict[str, object], response["result"])
    items = cast(list[dict[str, object]], result["contentItems"])
    return cast(dict[str, object], json.loads(cast(str, items[0]["text"])))


def _assert_model_visible_values_are_private_token_free(*values: object) -> None:
    pending = list(values)
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            assert _PRIVATE_RUN_NAMESPACE.search(value) is None
            assert _PRIVATE_DELEGATION_NAMESPACE.search(value) is None
            continue
        if isinstance(value, Mapping):
            pending.extend(value.keys())
            pending.extend(value.values())
            continue
        if isinstance(value, (list, tuple)):
            pending.extend(value)
            continue
        if hasattr(value, "__dataclass_fields__"):
            pending.extend(getattr(value, name) for name in value.__dataclass_fields__)


_PROPOSAL_RECEIPT = {"proposed": True, "host_applies_start_policy": True}
_UNCERTAIN_REASON = (
    "Task command acknowledgment is uncertain. Check task status before trying again."
)


def _assert_proposal_only(parts: list[Any], transport: ToolCallingCodexTransport) -> None:
    assert len(parts) == 1
    assert type(parts[0]) is HostTaskProposalRequest
    assert _tool_payload(transport.tool_responses[0]) == _PROPOSAL_RECEIPT


@pytest.mark.asyncio
async def test_typed_natural_start_crosses_codex_and_202_authority_once() -> None:
    runtime = await _runtime()
    try:
        parts, transport = await runtime.invoke_typed(
            "Please inspect the release evidence and report back.",
        )
        _assert_proposal_only(parts, transport)
        assert parts[0].objective == "Inspect the release evidence"
        assert runtime.stub.posts == []
        assert runtime.context.snapshot().active_tasks == ()
        assert [data["status"] for kind, data in runtime.browser_events] == ["pending"]

        assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
        result = await runtime.settle()
        assert result.accepted and result.state == "active" and result.task_id == "task_cross1"
        assert len(runtime.stub.posts) == 1
        dispatch_body = runtime.stub.posts[0]
        assert dispatch_body["input"] == parts[0].objective
        instructions = dispatch_body["instructions"]
        assert isinstance(instructions, str)
        assert "one parallel batch" in instructions
        assert "at most 1800 characters" in instructions
        assert [task.task_id for task in runtime.context.snapshot().active_tasks] == ["task_cross1"]
        assert [kind for kind, _ in runtime.browser_events] == [
            "task_proposal", "task_proposal", "task_state",
        ]
        assert [data["status"] for _, data in runtime.browser_events] == [
            "pending", "confirmed", "active",
        ]
        assert [data for kind, data in runtime.browser_events if kind == "task_state"] == [
            {"status": "active", "taskId": "task_cross1"},
        ]
        _assert_model_visible_values_are_private_token_free(
            parts, transport.sent, transport.tool_responses,
            runtime.context.snapshot(), runtime.browser_events,
        )
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("decline", [False, True])
async def test_unconfirmed_or_declined_proposal_never_submits_a_hermes_run(decline: bool) -> None:
    runtime = await _runtime()
    try:
        parts, transport = await runtime.invoke("Inspect the release evidence.")
        _assert_proposal_only(parts, transport)
        proposal = runtime.offered[-1]
        if decline:
            assert await runtime.proposals.decide(
                participant="browser_user", generation=1, proposal_id=proposal.proposal_id,
                objective=proposal.objective, decision="decline",
            ) is WorkCommandAdmission.REFUSED
        # Join all actual work operations, so a wrongly queued start cannot hide behind scheduling.
        await runtime.surface.close()
        assert runtime.stub.posts == []
        assert runtime.context.snapshot().active_tasks == ()
        assert all(kind != "task_state" for kind, _ in runtime.browser_events)
        assert all("started" not in part.lower() for part in parts if type(part) is str)
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_hermes_rejection_cannot_produce_active_state_or_started_claim() -> None:
    runtime = await _runtime(mode="rejected")
    try:
        parts, transport = await runtime.invoke("Please inspect the release.")
        _assert_proposal_only(parts, transport)
        assert runtime.stub.posts == []
        assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
        result = await runtime.settle()
        assert result.accepted is False and result.state == "rejected"
        assert result.task_id == "task_cross1" and result.reason == "Hermes API rejected dispatch"
        assert len(runtime.stub.posts) == 1
        assert runtime.context.snapshot().active_tasks == ()
        assert [data for kind, data in runtime.browser_events if kind == "task_state"] == [
            {"status": "rejected", "taskId": "task_cross1",
             "reason": "Hermes API rejected dispatch"},
        ]
        assert all(type(part) is HostTaskProposalRequest for part in parts)
        _assert_model_visible_values_are_private_token_free(
            parts, transport.sent, runtime.browser_events, runtime.context.snapshot(),
        )
    finally:
        await runtime.close()


def test_private_namespace_scanner_does_not_reserve_ordinary_run_words() -> None:
    _assert_model_visible_values_are_private_token_free(
        "Please run_report and summarize the brunch_run_notes.",
    )


@pytest.mark.asyncio
async def test_model_forged_delegation_objective_is_rejected_before_dispatch() -> None:
    runtime = await _runtime()
    inference, transport = runtime.new_inference(
        arguments={"objective": "Inspect deleg_forged_model_authority"},
    )
    runtime.context.record_user_transcript(
        Transcript(text="Inspect the release evidence.", final=True),
    )
    try:
        with pytest.raises(RuntimeError, match="Codex app-server reader failed"):
            await _collect(inference.stream(runtime.context.snapshot(), turn_id="forged_private"))
        assert runtime.stub.posts == []
        assert runtime.cancel_attempts == []
        assert runtime.context.snapshot().active_tasks == ()
        assert runtime.offered == []
        assert len(transport.tool_responses) == 1
        assert _tool_payload(transport.tool_responses[0]) == {
            "accepted": False, "state": "rejected", "reason": "work request rejected",
        }
        _assert_model_visible_values_are_private_token_free(
            transport.sent, transport.tool_responses, runtime.browser_events,
            runtime.context.snapshot(),
        )
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["timeout", "disconnect"])
async def test_uncertain_http_failure_blocks_later_work_admission(mode: str) -> None:
    # Every request shares the 50 ms budget, including the capabilities request that must
    # succeed, so a full-suite collection while one is in flight would expire it.
    with no_automatic_gc():
        runtime = await _runtime(mode=mode, request_timeout_seconds=0.05)
        try:
            first, first_transport = await runtime.invoke("Please inspect the release.")
            _assert_proposal_only(first, first_transport)
            assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
            with pytest.raises(RuntimeError, match="Hermes API request failed"):
                await runtime.settle()
            second, second_transport = await runtime.invoke("Try another background inspection.")
            _assert_proposal_only(second, second_transport)
            assert await runtime.confirm() is WorkCommandAdmission.UNAVAILABLE
            assert [data for kind, data in runtime.browser_events if kind == "task_state"] == [
                {"status": "uncertain", "taskId": None, "reason": _UNCERTAIN_REASON},
            ]
            assert runtime.surface.health == "uncertain"
            assert len(runtime.stub.posts) == 1
            assert runtime.context.snapshot().active_tasks == ()
        finally:
            runtime.stub.create_gate.set()
            await runtime.close()


@pytest.mark.asyncio
async def test_direct_cancel_stops_exact_run_once_and_waits_for_terminal() -> None:
    runtime = await _runtime()
    try:
        await runtime.invoke("Please inspect the release evidence.")
        assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
        await runtime.settle()
        await asyncio.wait_for(runtime.stub.events_connected.wait(), timeout=1)
        result = await runtime.surface.cancel_work(
            task_id="task_cross1", invocation_id="direct_cancel",
        )
        assert result.accepted and result.state == "cancelling" and result.task_id == "task_cross1"
        assert runtime.stub.stop_calls == 1
        assert len(runtime.context.snapshot().active_tasks) == 1
        runtime.stub.complete(status="cancelled")
        terminal = await asyncio.wait_for(runtime.controller.next_completion(), timeout=1)
        assert terminal.task_id == "task_cross1" and terminal.status == "interrupted"
        assert runtime.context.snapshot().active_tasks == ()
        assert runtime.stub.stop_calls == 1
        parts, transport = await runtime.invoke(
            "What changed in the current release?",
            arguments={"objective": "Research current release changes."},
        )
        _assert_proposal_only(parts, transport)
        assert len(runtime.stub.posts) == 1
        assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
        accepted = await runtime.settle()
        assert accepted.accepted and accepted.task_id != terminal.task_id
        assert len(runtime.stub.posts) == 2 and runtime.stub.stop_calls == 1
        assert [task.task_id for task in runtime.context.snapshot().active_tasks] == [
            accepted.task_id,
        ]
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_duplicate_model_call_and_jsonrpc_replay_issue_one_hermes_post() -> None:
    runtime = await _runtime()
    try:
        parts, transport = await runtime.invoke(
            "Inspect the release evidence.", duplicate_request=True, second_model_call=True,
        )
        _assert_proposal_only(parts, transport)
        assert len(runtime.offered) == 1 and runtime.stub.posts == []
        assert [response["id"] for response in transport.tool_responses] == [91, 92, 93]
        assert transport.tool_responses[0]["result"] == transport.tool_responses[1]["result"]
        assert _tool_payload(transport.tool_responses[2]) == {
            "accepted": False, "state": "rejected",
            "reason": "one knowledge search or work start is allowed per turn",
        }
        proposal = runtime.offered[-1]
        assert await runtime.confirm(proposal) is WorkCommandAdmission.ADMITTED
        assert await runtime.confirm(proposal) is WorkCommandAdmission.REFUSED
        assert (await runtime.settle(proposal)).accepted
        assert len(runtime.stub.posts) == 1
        assert len(runtime.context.snapshot().active_tasks) == 1
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("choice", [1, 2])
async def test_spoken_decline_then_confirm_stops_only_the_named_run(choice: int) -> None:
    runtime = await _runtime()
    proposals = ConversationTaskProposals(
        surface=runtime.surface, observer=lambda *_: None, speech_projection=lambda text: text,
    )
    proposals.bind("participant", 1)
    synth = SegmentSynthesizer()
    nomination = HostCancelRequest(target=f"choice_{choice}")
    inference = Nominations(nomination, "Okay.", nomination, "The earlier run found three records.")
    speech = StreamingSpeechLoop(
        context=runtime.context, foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=synth, playback=RecordingPlayback(), ledger=DeliveredSpeechLedger(),
        task_cancellation=runtime.surface, task_proposals=proposals,
    )
    try:
        names = ("alpha", "beta")
        runs = (_API_RUN_ID, _SECOND_API_RUN_ID)
        tasks = []
        for name in names:
            task = await runtime.surface.start_work(objective=f"Inspect {name}", invocation_id=name)
            assert task.accepted
            tasks.append(task.task_id)
        target, other = choice - 1, 2 - choice
        request = f"Stop {names[target]}."
        for turn, answer in (("first", "no"), ("second", "yes")):
            await _say(speech, proposals, request, f"ask_{turn}")
            assert synth.texts[-1] == f"Stop background task. Inspect {names[target]}?"
            assert proposals.has_pending
            assert runtime.stub.stopped_run_ids == []
            await _say(speech, proposals, answer, f"answer_{turn}")
            assert not proposals.has_pending
            if answer == "no":
                assert runtime.surface.task_status() == TaskStatusSnapshot(active=2)
                assert runtime.stub.stopped_run_ids == []

        async with asyncio.timeout(10):
            while not any(
                kind == "task_state"
                and data.get("taskId") == tasks[target]
                and data.get("status") == "cancelling"
                for kind, data in runtime.browser_events
            ):
                await asyncio.sleep(0.01)
            assert not runtime.stub.runs[runs[target]].terminal_ready.is_set()
            assert runtime.stub.stopped_run_ids == [runs[target]]
            assert runtime.surface.task_status() == TaskStatusSnapshot(active=1, cancelling=1)
            runtime.stub.complete(run_id=runs[target], status="cancelled")
            stopped = await runtime.controller.next_completion()
            assert (stopped.task_id, stopped.status) == (tasks[target], "interrupted")
            assert runtime.surface.natural_cancel_target() == tasks[other]
            assert runtime.stub.runs[runs[other]].status == "running"
            assert not runtime.stub.runs[runs[other]].terminal_ready.is_set()
            finding = f"The {names[other]} run found three records."
            runtime.stub.terminal_text = finding
            runtime.stub.complete(run_id=runs[other], status="completed")
            finished = await runtime.controller.next_completion()
            assert (finished.task_id, finished.status) == (tasks[other], "completed")

            recall = f"What did {names[other]} find?"
            await _say(speech, proposals, recall, "recall")
            request = inference.calls[-1]
            assert request.messages[-1].text == recall
            assert [
                (result.task_id, result.objective, result.status, result.text)
                for result in request.recent_task_results
                if result.status == "completed"
            ] == [(tasks[other], f"Inspect {names[other]}", "completed", finding)]
            assert not proposals.has_pending
            assert len(runtime.stub.posts) == 2
            assert runtime.stub.stopped_run_ids == [runs[target]]
    finally:
        proposals.close_binding()
        await speech.close()
        await runtime.close()


@pytest.mark.asyncio
async def test_spoken_confirmation_after_target_completion_does_not_cancel_survivor() -> None:
    runtime = await _runtime()
    proposals = ConversationTaskProposals(
        surface=runtime.surface, observer=lambda *_: None, speech_projection=lambda text: text,
    )
    proposals.bind("participant", 1)
    synth = SegmentSynthesizer()
    inference = Nominations(HostCancelRequest(target="choice_1"), "Alpha already finished.")
    speech = StreamingSpeechLoop(
        context=runtime.context, foreground=ForegroundTurnCoordinator(),
        inference=inference,
        synthesizer=synth, playback=RecordingPlayback(), ledger=DeliveredSpeechLedger(),
        task_cancellation=runtime.surface, task_proposals=proposals,
    )
    try:
        target = await runtime.surface.start_work(objective="Inspect alpha", invocation_id="alpha")
        survivor = await runtime.surface.start_work(objective="Inspect beta", invocation_id="beta")
        assert target.accepted and survivor.accepted
        await _say(speech, proposals, "Stop alpha.", "ask")
        assert synth.texts == ["Stop background task. Inspect alpha?"]
        assert proposals.has_pending

        runtime.stub.complete(run_id=_API_RUN_ID, status="completed")
        finished = await asyncio.wait_for(runtime.controller.next_completion(), timeout=10)
        assert (finished.task_id, finished.status) == (target.task_id, "completed")

        await _say(speech, proposals, "yes", "answer")
        assert not proposals.has_pending
        assert synth.texts == ["Stop background task. Inspect alpha?", "Alpha already finished."]
        assert runtime.surface.natural_cancel_target() == survivor.task_id
        assert runtime.surface.task_status() == TaskStatusSnapshot(active=1)
        assert runtime.stub.runs[_SECOND_API_RUN_ID].status == "running"
        assert runtime.cancel_attempts == []
        assert runtime.stub.stopped_run_ids == []
        assert len(runtime.stub.posts) == 2
    finally:
        proposals.close_binding()
        await speech.close()
        await runtime.close()


@pytest.mark.asyncio
async def test_exact_cancel_of_second_task_preserves_first_task_authority() -> None:
    runtime = await _runtime()
    try:
        await runtime.invoke("Inspect the release evidence.")
        assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
        first = await runtime.settle()
        await runtime.invoke(
            "Audit the dependency licenses too.",
            arguments={"objective": "Audit dependency licenses."},
        )
        assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
        second = await runtime.settle()
        result = await runtime.surface.cancel_work(
            task_id=second.task_id, invocation_id="direct_exact_cancel",
        )
        assert result.accepted and result.state == "cancelling" and result.task_id == second.task_id
        assert runtime.stub.stopped_run_ids == [_SECOND_API_RUN_ID]
        assert {task.task_id for task in runtime.context.snapshot().active_tasks} == {
            first.task_id, second.task_id,
        }
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_second_distinct_natural_start_is_accepted_while_one_task_is_active() -> None:
    runtime = await _runtime()
    try:
        await runtime.invoke("Inspect the release evidence.")
        assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
        first = await runtime.settle()
        parts, transport = await runtime.invoke(
            "Audit the dependency licenses too.",
            arguments={"objective": "Audit dependency licenses."},
        )
        _assert_proposal_only(parts, transport)
        assert len(runtime.stub.posts) == 1
        assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
        second = await runtime.settle()
        assert second.accepted and second.task_id != first.task_id
        assert len(runtime.stub.posts) == 2
        assert {task.task_id for task in runtime.context.snapshot().active_tasks} == {
            first.task_id, second.task_id,
        }
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_confirmed_dispatch_completion_has_one_terminal_and_no_stale_task() -> None:
    runtime = await _runtime()
    try:
        parts, transport = await runtime.invoke("Inspect the release evidence.")
        _assert_proposal_only(parts, transport)
        assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
        started = await runtime.settle()
        assert started.accepted
        runtime.stub.complete(status="completed")
        terminal = await asyncio.wait_for(runtime.controller.next_completion(), timeout=1)
        assert terminal.task_id == started.task_id and terminal.status == "completed"
        assert runtime.context.snapshot().active_tasks == ()
        _assert_model_visible_values_are_private_token_free(
            parts, transport.sent, transport.tool_responses, terminal,
            runtime.context.snapshot(), runtime.browser_events,
        )
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(runtime.controller.next_completion(), timeout=0.02)
    finally:
        await runtime.close()


class _DispatchReturnGate:
    """Hold the actual acknowledged controller result before host command settlement."""

    def __init__(self, controller: ConversationTaskController) -> None:
        self._dispatch = controller.dispatch
        self.acknowledged = asyncio.Event()
        self.release = asyncio.Event()

    async def dispatch(self, *, objective: str, utterance_id: str) -> Any:
        result = await self._dispatch(objective=objective, utterance_id=utterance_id)
        self.acknowledged.set()
        await self.release.wait()
        return result


@pytest.mark.asyncio
async def test_terminal_arrives_while_confirmed_dispatch_operation_is_unsettled() -> None:
    runtime = await _runtime()
    gate = _DispatchReturnGate(runtime.controller)
    runtime.controller.dispatch = gate.dispatch  # type: ignore[method-assign]
    try:
        parts, transport = await runtime.invoke("Inspect the release evidence.")
        _assert_proposal_only(parts, transport)
        assert runtime.stub.posts == []
        assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
        await asyncio.wait_for(gate.acknowledged.wait(), timeout=1)
        await asyncio.wait_for(runtime.stub.events_connected.wait(), timeout=1)
        proposal = runtime.offered[-1]
        operation = runtime.surface._bindings["confirmed_" + proposal.proposal_id].operation
        # A real 202 has arrived, but the admitted host operation cannot settle yet.
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(operation), timeout=0.02)
        assert [task.task_id for task in runtime.context.snapshot().active_tasks] == ["task_cross1"]
        assert all(kind != "task_state" for kind, _ in runtime.browser_events)
        runtime.stub.complete(status="completed")
        terminal = await asyncio.wait_for(runtime.controller.next_completion(), timeout=1)
        assert terminal.task_id == "task_cross1" and terminal.status == "completed"
        assert not operation.done()
        assert runtime.context.snapshot().active_tasks == ()
        gate.release.set()
        await runtime.settle(proposal)
        assert operation.done()
        assert [data for kind, data in runtime.browser_events if kind == "task_state"] == []
        assert runtime.context.snapshot().active_tasks == ()
        assert len(runtime.stub.posts) == 1 and runtime.stub.stop_calls == 0
        _assert_model_visible_values_are_private_token_free(
            parts, transport.sent, transport.tool_responses, terminal,
            runtime.context.snapshot(), runtime.browser_events,
        )
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(runtime.controller.next_completion(), timeout=0.02)
    finally:
        gate.release.set()
        await runtime.close()


class _StartProjectionGate:
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, result: WorkStartResult) -> None:
        if result.accepted and result.state == "active":
            self.entered.set()
            await self.release.wait()


@pytest.mark.asyncio
async def test_completion_before_projection_rolls_back_without_stale_active_state() -> None:
    gate = _StartProjectionGate()
    runtime = await _runtime(start_projection_gate=gate)
    try:
        parts, transport = await runtime.invoke("Inspect the release evidence.")
        _assert_proposal_only(parts, transport)
        assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
        await asyncio.wait_for(gate.entered.wait(), timeout=1)
        await asyncio.wait_for(runtime.stub.events_connected.wait(), timeout=1)
        runtime.stub.complete(status="completed")
        terminal = await asyncio.wait_for(runtime.controller.next_completion(), timeout=1)
        assert terminal.task_id == "task_cross1" and terminal.status == "completed"
        assert runtime.context.snapshot().active_tasks == ()
        gate.release.set()
        await runtime.settle()
        assert runtime.cancel_attempts == []
        assert runtime.stub.stop_calls == 0
        assert [data for kind, data in runtime.browser_events if kind == "task_state"] == []
        assert runtime.context.snapshot().active_tasks == ()
        assert runtime.surface.health == "open"
        _assert_model_visible_values_are_private_token_free(
            parts, transport.sent, transport.tool_responses, terminal,
            runtime.context.snapshot(), runtime.browser_events,
        )
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(runtime.controller.next_completion(), timeout=0.02)
    finally:
        gate.release.set()
        await runtime.close()


class _StartGate:
    def __init__(self, controller: ConversationTaskController) -> None:
        self._dispatch = controller.dispatch
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def dispatch(self, *, objective: str, utterance_id: str) -> Any:
        self.started.set()
        await self.release.wait()
        return await self._dispatch(objective=objective, utterance_id=utterance_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["before_dispatch", "during_ack", "after_ack"])
async def test_foreground_barge_in_never_stops_background_run(phase: str) -> None:
    runtime = await _runtime()
    runtime.stub.create_gate.clear()
    gate = _StartGate(runtime.controller)
    runtime.controller.dispatch = gate.dispatch  # type: ignore[method-assign]
    inference, transport = runtime.new_inference(hold_for_interrupt=True)
    runtime.context.record_user_transcript(
        Transcript(text="Inspect the release evidence.", final=True),
    )
    stream_task = asyncio.create_task(runtime.collect(inference.stream(
        runtime.context.snapshot(), turn_id=f"barge_{phase}",
    )))
    try:
        await asyncio.wait_for(runtime.proposal_offered.wait(), timeout=1)
        assert runtime.stub.posts == []
        assert await runtime.confirm() is WorkCommandAdmission.ADMITTED
        await asyncio.wait_for(gate.started.wait(), timeout=1)
        # This is a host/controller dispatch gate, independent of the foreground stream.
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(runtime.stub.create_entered.wait(), timeout=0.02)
        assert runtime.stub.posts == []
        if phase == "before_dispatch":
            await asyncio.wait_for(inference.cancel(f"barge_{phase}"), timeout=1)
            gate.release.set()
            await asyncio.wait_for(runtime.stub.create_entered.wait(), timeout=1)
            runtime.stub.create_gate.set()
        elif phase == "during_ack":
            gate.release.set()
            await asyncio.wait_for(runtime.stub.create_entered.wait(), timeout=1)
            await asyncio.wait_for(inference.cancel(f"barge_{phase}"), timeout=1)
            runtime.stub.create_gate.set()
        else:
            gate.release.set()
            runtime.stub.create_gate.set()
            assert (await runtime.settle()).accepted
            await asyncio.wait_for(inference.cancel(f"barge_{phase}"), timeout=1)
        parts = await asyncio.wait_for(stream_task, timeout=1)
        _assert_proposal_only(parts, transport)
        assert (await runtime.settle()).accepted
        assert len(runtime.stub.posts) == 1 and len(runtime.context.snapshot().active_tasks) == 1
        assert runtime.stub.stop_calls == 0
        _assert_model_visible_values_are_private_token_free(
            transport.sent, transport.tool_responses,
            runtime.context.snapshot(), runtime.browser_events,
        )
    finally:
        gate.release.set()
        runtime.stub.create_gate.set()
        await asyncio.wait_for(inference.cancel(f"barge_{phase}"), timeout=1)
        await asyncio.wait_for(asyncio.gather(stream_task, return_exceptions=True), timeout=1)
        await runtime.close()


async def _collect(stream: AsyncIterator[Any]) -> list[Any]:
    return [segment async for segment in stream]


@pytest.mark.asyncio
async def test_stale_codex_evidence_cannot_route_through_replacement_runtime() -> None:
    old = await _runtime(runtime_name="old")
    fresh: NaturalWorkRuntime | None = None
    try:
        _, old_transport = await old.invoke("Start the old runtime work.")
        assert await old.confirm() is WorkCommandAdmission.ADMITTED
        old_started = await old.settle()
        assert old_started.task_id is not None
        old_cancel = await old.surface.cancel_work(
            task_id=old_started.task_id, invocation_id="old_direct_cancel",
        )
        assert old_cancel.accepted
        old.stub.complete(status="cancelled")
        terminal = await asyncio.wait_for(old.controller.next_completion(), timeout=1)
        assert terminal.status == "interrupted"
        old_evidence = old_transport.thread_id, old_transport.turn_id, old_transport.call_id
        await old.close()
        fresh = await _runtime(runtime_name="replacement")
        stale_start, start_transport = await fresh.invoke(
            "Offer stale start evidence.", evidence_identity=old_evidence,
        )
        stale_cancel, cancel_transport = await fresh.invoke(
            "Offer stale cancel evidence.", tool="cancel_active_work", arguments={},
            evidence_identity=old_evidence, allow_unadvertised_tool=True,
        )
        assert stale_start == stale_cancel == ["I couldn't start that work."]
        for transport in (start_transport, cancel_transport):
            assert _tool_payload(transport.tool_responses[0]) == {
                "accepted": False, "state": "rejected", "reason": "work request rejected",
            }
        assert fresh.stub.posts == [] and fresh.stub.stop_calls == 0
        assert fresh.cancel_attempts == [] and fresh.offered == []
        assert fresh.context.snapshot().active_tasks == () and fresh.browser_events == []
        assert fresh.surface.health == "open"
        _assert_model_visible_values_are_private_token_free(
            stale_start, start_transport.sent, start_transport.tool_responses,
            stale_cancel, cancel_transport.sent, cancel_transport.tool_responses,
            fresh.context.snapshot(), fresh.browser_events,
        )
    finally:
        if fresh is not None:
            await fresh.close()
        await old.close()
