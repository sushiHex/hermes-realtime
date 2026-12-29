"""Compare trusted, local native journey receipts. Descriptive only, never a release gate."""

import argparse
import json
import math
import statistics
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def _distribution(values: Iterable[Any]) -> dict[str, float] | None:
    samples = sorted(v for v in values if type(v) in (int, float) and 0 <= v < math.inf)
    if not samples:
        return None
    n = len(samples)
    return {"n": n, "median": statistics.median(samples), "p95": samples[math.ceil(.95 * n) - 1]}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows or any(
        row.get("version") != 1 or row.get("executed") is not True
        or row.get("outcome") not in ("completed", "refused") for row in rows
    ):
        raise ValueError("expected executed v1 journey receipts")
    completed = [row for row in rows if row["outcome"] == "completed"]
    refused = [row for row in rows if row["outcome"] == "refused"]
    reasons = {
        "journey_barge_audio_continued": "audioContinued",
        "journey_barge_target_completed": "targetCompleted",
        "journey_barge_target_not_interrupted": "notInterrupted",
        "journey_confirm_target_terminal": "targetTerminal",
        "journey_task_failed": "taskFailed",
    }
    speech = [row["speak"] for row in completed if row.get("speak")]
    barge = [s for s in speech if s.get("kind") == "speak_barge"]
    announcements = [
        step for row in completed
        for step in row.get("announcements", {}).get("steps", {}).values()
    ]
    return {
        "journeys": len(rows),
        "completedGreetingsWithoutTiming": sum(
            "kind" not in s and not s.get("voiceTimingMs") for s in speech
        ),
        "voiceTimingMs": {
            key: _distribution((s.get("voiceTimingMs") or {}).get(key) for s in speech)
            for key in ("endToTranscript", "transcriptToToken", "tokenToPlayable", "endToPlayable")
        },
        "completed": len(completed),
        "refusals": dict(Counter(reasons.get(r.get("failure", ""), "other") for r in refused)),
        "refusedStopFromWordEndMs": _distribution(
            r["speak"].get("stopFromWordEndMs") for r in refused
            if (r.get("speak") or {}).get("kind") == "speak_barge"
        ),
        "bargeTrials": sum((r.get("speak") or {}).get("kind") == "speak_barge" for r in rows),
        "bargeCompleted": len(barge),
        "recognizedStops": sum((r.get("speak") or {}).get("stopRecognized") is True for r in rows),
        "confirmCancelCompleted": sum(s.get("kind") == "speak_confirm_cancel" for s in speech),
        "announcements": len(announcements),
        "singleFullAnnouncements": sum(
            a["terminal"] == "completed" and a["turns"] == a["turnsThroughEnd"] == 1
            and a["deliveredSegments"] == a["totalSegments"] > 0 for a in announcements
        ),
        "firstPlayableAudioMs": _distribution(
            turn.get("firstPlayableAudioMs") for r in completed for turn in r.get("turns", [])
        ),
        **{key: _distribution(s.get(key) for s in barge) for key in (
            "stopFromWordEndMs", "stopSuppressionToPromotionMs",
            "stopPromotionToSpeechEndMs", "stopPromotionToInterruptMs",
        )},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+")
    paths = [path.resolve() for path in parser.parse_args().receipts]
    if len(paths) != len(set(paths)):
        parser.error("duplicate receipt")
    print(json.dumps(summarize([json.loads(p.read_bytes()) for p in paths]), indent=2))
