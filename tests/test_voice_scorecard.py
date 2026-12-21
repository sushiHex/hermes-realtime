from scripts.voice_scorecard import summarize


def test_counts_refusals_and_missing_timing_without_treating_them_as_fast():
    def trial(outcome, ms):
        return {"version": 1, "executed": True, "outcome": outcome,
                "speak": {"kind": "speak_barge", "stopFromWordEndMs": ms}}

    report = summarize([trial("completed", n) for n in range(20)] + [
        trial("completed", None), trial("refused", 2000),
    ])
    assert report["journeys"] == 22
    assert report["completed"] == 21
    assert report["stopFromWordEndMs"] == {"n": 20, "median": 9.5, "p95": 18}
    assert report["bargeTrials"] == 22


def test_recall_and_cancellation_are_distinct():
    recall = {"terminal": "completed", "turns": 1, "turnsThroughEnd": 1,
              "deliveredSegments": 2, "totalSegments": 2}
    base = {"version": 1, "executed": True, "outcome": "completed"}
    report = summarize([
        dict(base, announcements={"steps": {"a": recall, "b": dict(recall, turnsThroughEnd=2)}}),
        dict(base, speak={"kind": "speak_confirm_cancel"}),
    ])
    assert report["announcements"] == 2
    assert report["singleFullAnnouncements"] == 1
    assert report["confirmCancelCompleted"] == 1
    assert report["stopFromWordEndMs"] is None
