"""Compare trusted, local native journey receipts. Descriptive only, never a release gate."""

import argparse
import json
import math
import statistics
from pathlib import Path


def _distribution(values):
    samples = sorted(v for v in values if type(v) in (int, float) and 0 <= v < math.inf)
    if not samples:
        return None
    n = len(samples)
    return {"n": n, "median": statistics.median(samples), "p95": samples[math.ceil(.95 * n) - 1]}


def summarize(rows):
    if not rows or any(
        row.get("version") != 1 or row.get("executed") is not True
        or row.get("outcome") not in ("completed", "refused") for row in rows
    ):
        raise ValueError("expected executed v1 journey receipts")
    completed = [row for row in rows if row["outcome"] == "completed"]
    speech = [row["speak"] for row in completed if row.get("speak")]
    barge = [s for s in speech if s["kind"] == "speak_barge"]
    announcements = [
        step for row in completed
        for step in row.get("announcements", {}).get("steps", {}).values()
    ]
    return {
        "journeys": len(rows),
        "completed": len(completed),
        "bargeTrials": sum((r.get("speak") or {}).get("kind") == "speak_barge" for r in rows),
        "bargeCompleted": len(barge),
        "recognizedStops": sum((r.get("speak") or {}).get("stopRecognized") is True for r in rows),
        "confirmCancelCompleted": sum(s["kind"] == "speak_confirm_cancel" for s in speech),
        "announcements": len(announcements),
        "singleFullAnnouncements": sum(
            a["terminal"] == "completed" and a["turns"] == a["turnsThroughEnd"] == 1
            and a["deliveredSegments"] == a["totalSegments"] > 0 for a in announcements
        ),
        "firstPlayableAudioMs": _distribution(
            turn.get("firstPlayableAudioMs") for r in completed for turn in r.get("turns", [])
        ),
        **{key: _distribution(s.get(key) for s in barge) for key in (
            "stopFromWordEndMs", "stopSuppressionToPromotionMs", "stopPromotionToInterruptMs",
        )},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+")
    paths = [path.resolve() for path in parser.parse_args().receipts]
    if len(paths) != len(set(paths)):
        parser.error("duplicate receipt")
    print(json.dumps(summarize([json.loads(p.read_bytes()) for p in paths]), indent=2))
