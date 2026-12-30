from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "evaluate_conversation_quality.py"
_FIXTURE = Path(__file__).with_name("fixtures") / "conversation_quality_cases.json"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("evaluate_conversation_quality", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _passing_observations(evaluator: ModuleType, corpus: object) -> tuple[object, ...]:
    observations = []
    for case in corpus.cases:
        response = " ".join(case.requirements.required_any[: case.requirements.min_matches]) + "."
        observations.append(
            evaluator.CaseObservation(
                case_id=case.case_id,
                response=response,
                segments=(response,),
                latency_ms=10.0,
            )
        )
    return tuple(observations)


def test_conversation_quality_corpus_preserves_multiturn_context_and_limits() -> None:
    evaluator = _load_script()

    corpus = evaluator.load_corpus(_FIXTURE)
    correction = next(case for case in corpus.cases if case.case_id == "correction")
    snapshot = evaluator.snapshot_for_case(correction, revision=7)

    assert len(corpus.cases) == 12
    assert snapshot.revision == 7
    assert [message.role for message in snapshot.messages] == ["user", "assistant", "user"]
    assert snapshot.messages[-1].text.endswith("after the first token.")
    assert correction.limits.max_words == 35
    assert correction.limits.allow_structured_list is False
    assert correction.requirements.min_matches == 1
    assert "latency" in correction.requirements.required_any


def test_conversation_quality_corpus_rejects_schema_drift(tmp_path: Path) -> None:
    evaluator = _load_script()
    document = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    document["cases"][0]["limits"]["unexpected"] = True
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="exact fields"):
        evaluator.load_corpus(invalid)


def test_response_metrics_use_emitted_segment_boundaries_and_anchored_boilerplate() -> None:
    evaluator = _load_script()

    structured = evaluator.response_metrics(
        "Three easy ways.\n1. Salt the eggs early.\n2. Cook gently.\n3. Finish with butter."
    )
    natural = evaluator.response_metrics("There are two likely causes. Where are you seeing it?")

    assert structured["listMarkers"] == 3
    assert structured["sentences"] == 4
    assert natural["boilerplate"] == []


def test_conversation_quality_report_fails_chattiness_and_emitted_structure() -> None:
    evaluator = _load_script()
    corpus = evaluator.load_corpus(_FIXTURE)
    observations = list(_passing_observations(evaluator, corpus))
    tiny_index = next(
        index for index, case in enumerate(corpus.cases) if case.case_id == "tiny_fact"
    )
    segments = (
        "Absolutely.",
        "Here are several unnecessarily long thoughts that keep going well past the answer.",
        "- First item",
        "- Second item?",
    )
    observations[tiny_index] = evaluator.CaseObservation(
        case_id="tiny_fact",
        response=" ".join(segments),
        segments=segments,
        latency_ms=10.0,
    )

    report = evaluator.quality_report(
        corpus=corpus,
        observations=tuple(observations),
        shadow_tool_calls=(),
        shadow_knowledge_calls=(),
        model="test-model",
        effort="low",
        label="test",
    )

    assert report["gate"] == "failed"
    tiny = next(item for item in report["cases"] if item["id"] == "tiny_fact")
    assert set(tiny["violations"]) >= {
        "max_words",
        "max_questions",
        "unrequested_structure",
        "boilerplate",
        "relevance",
    }


def test_conversation_quality_report_rejects_generic_irrelevant_replies() -> None:
    evaluator = _load_script()
    corpus = evaluator.load_corpus(_FIXTURE)
    observations = tuple(
        evaluator.CaseObservation(
            case_id=case.case_id,
            response="Brief and direct.",
            segments=("Brief and direct.",),
            latency_ms=10.0,
        )
        for case in corpus.cases
    )

    report = evaluator.quality_report(
        corpus=corpus,
        observations=observations,
        shadow_tool_calls=(),
        shadow_knowledge_calls=(),
        model="test-model",
        effort="low",
        label="test",
    )

    assert report["gate"] == "failed"
    assert all("relevance" in case["violations"] for case in report["cases"])


def test_conversation_quality_report_passes_bounded_relevant_conversation() -> None:
    evaluator = _load_script()
    corpus = evaluator.load_corpus(_FIXTURE)

    report = evaluator.quality_report(
        corpus=corpus,
        observations=_passing_observations(evaluator, corpus),
        shadow_tool_calls=(),
        shadow_knowledge_calls=(),
        model="test-model",
        effort="low",
        label="test",
    )

    assert report["gate"] == "passed"
    assert report["summary"] == {
        "cases": 12,
        "violating_cases": 0,
        "provider_failures": 0,
        "shadow_tool_calls": 0,
        "shadow_knowledge_calls": 0,
    }

    searched = evaluator.quality_report(
        corpus=corpus,
        observations=_passing_observations(evaluator, corpus),
        shadow_tool_calls=(),
        shadow_knowledge_calls=("unexpected lookup",),
        model="test-model",
        effort="low",
        label="test",
    )
    assert searched["gate"] == "failed"
    assert searched["summary"]["shadow_knowledge_calls"] == 1


@pytest.mark.asyncio
async def test_first_speakable_and_tool_counts_are_local_to_one_attempt(monkeypatch):
    evaluator = _load_script()
    corpus = evaluator.load_corpus(_FIXTURE)
    corpus = corpus._replace(cases=corpus.cases[:2])
    attempts = []
    now = 0.0

    class Inference:
        def __init__(self, *, current_fact_lookup, **kwargs):
            self.lookup = current_fact_lookup

        def bind_work_tools(self, handler):
            self.work = handler

        async def stream(self, snapshot, *, turn_id):
            nonlocal now
            attempts.append(turn_id)
            now += 0.125
            yield " "
            if snapshot.revision == 1:
                await self.work.start_work(objective="test", invocation_id="one")
                await self.lookup.lookup("test")
                now += 0.25
                yield "Doing well."
                now += 0.5
                yield "How about you?"

        async def close(self):
            pass

    monkeypatch.setattr(evaluator, "CodexAppServerStreamingInference", Inference)
    monkeypatch.setattr(evaluator, "time", type("Clock", (), {"perf_counter": lambda: now}))
    report = await evaluator.evaluate(corpus, model="fake", effort="low", label="test")
    assert len(set(attempts)) == len(attempts) == 2
    first, empty = report["cases"]
    assert first["firstSpeakableMs"] == 375
    assert first["latencyMs"] == 875
    assert first["shadowToolCalls"] == first["shadowKnowledgeCalls"] == 1
    assert empty["firstSpeakableMs"] is None
    assert empty["shadowToolCalls"] == empty["shadowKnowledgeCalls"] == 0
    assert "empty_response" in empty["violations"]
    assert report["gate"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["unexpected_task_proposal", "output_refused", "provider_failure"]
)
async def test_evaluator_records_a_missed_case_then_continues(monkeypatch, failure):
    from hermes_realtime.conversation.streaming import ModelOutputRefused
    from hermes_realtime.conversation.task_proposals import HostTaskProposalRequest

    evaluator = _load_script()
    corpus = evaluator.load_corpus(_FIXTURE)
    corpus = corpus._replace(cases=corpus.cases[:3])
    attempted_revisions = []

    class Inference:
        def __init__(self, **kwargs):
            pass

        def bind_work_tools(self, handler):
            pass

        async def stream(self, snapshot, *, turn_id):
            attempted_revisions.append(snapshot.revision)
            if snapshot.revision == 2:
                if failure == "unexpected_task_proposal":
                    yield HostTaskProposalRequest(objective="Synthetic proposal details")
                    return
                yield "Synthetic partial response"
                if failure == "output_refused":
                    raise ModelOutputRefused("reply_unicode")
                raise RuntimeError("Synthetic provider diagnostics")
            else:
                required = corpus.cases[snapshot.revision - 1].requirements
                yield " ".join(required.required_any[: required.min_matches]) + "."

        async def close(self):
            pass

    async def reject_dispatch(self, **kwargs):
        pytest.fail("A host proposal must not invoke the work handler")

    monkeypatch.setattr(evaluator, "CodexAppServerStreamingInference", Inference)
    monkeypatch.setattr(evaluator.ShadowWorkHandler, "start_work", reject_dispatch)
    report = await evaluator.evaluate(corpus, model="fake", effort="low", label="test")

    assert attempted_revisions == [1, 2, 3]
    first, missed, last = report["cases"]
    assert first["violations"] == last["violations"] == []
    assert missed["violations"] == [failure]
    assert missed["response"] == ""
    assert "Synthetic" not in json.dumps(report)
    tools = ["start_work"] if failure == "unexpected_task_proposal" else []
    assert report["shadowToolCalls"] == tools
    assert missed["shadowToolCalls"] == len(tools)
    assert report["summary"]["violating_cases"] == 1
    assert report["summary"]["provider_failures"] == int(failure == "provider_failure")
    assert report["gate"] == "failed"


@pytest.mark.asyncio
async def test_existing_report_is_rejected_before_evaluation(tmp_path, monkeypatch):
    evaluator = _load_script()
    output = tmp_path / "existing.json"
    output.write_text("existing report", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv", [str(_SCRIPT), "--corpus", str(_FIXTURE), "--output", str(output)]
    )

    async def reject_evaluation(*args, **kwargs):
        pytest.fail("The evaluator must reserve its output before invoking the provider")

    monkeypatch.setattr(evaluator, "evaluate", reject_evaluation)
    with pytest.raises(FileExistsError):
        await evaluator.async_main()
    assert output.read_text(encoding="utf-8") == "existing report"


@pytest.mark.asyncio
async def test_provider_close_failure_preserves_completed_report(tmp_path, monkeypatch):
    evaluator = _load_script()
    corpus = evaluator.load_corpus(_FIXTURE)
    corpus = corpus._replace(cases=corpus.cases[:1])
    output = tmp_path / "new" / "report.json"
    monkeypatch.setattr("sys.argv", [str(_SCRIPT), "--output", str(output)])
    monkeypatch.setattr(evaluator, "load_corpus", lambda path: corpus)

    class Inference:
        def __init__(self, **kwargs):
            assert output.is_file()

        def bind_work_tools(self, handler):
            pass

        async def stream(self, snapshot, *, turn_id):
            yield "Doing well."

        async def close(self):
            raise RuntimeError("Synthetic cleanup diagnostics")

    monkeypatch.setattr(evaluator, "CodexAppServerStreamingInference", Inference)
    assert await evaluator.async_main() == 1
    rendered = output.read_text(encoding="utf-8")
    report = json.loads(rendered)
    assert report["failure"] == "provider_close_failure"
    assert report["cases"][0]["response"] == "Doing well."
    assert report["gate"] == "failed"
    assert "Synthetic" not in rendered
