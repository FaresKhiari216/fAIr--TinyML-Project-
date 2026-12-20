"""Summarise bridge_log.jsonl into the figures of the cahier (section 5, 'Mesuré').

    python bridge/analyze_log.py bridge_log.jsonl

Agreement with the MediaPipe baseline is NOT accuracy (MediaPipe can be wrong too):
real accuracy comes from the held-out test set in training/train_export.py.
"""

import json
import sys
from collections import Counter

import numpy as np


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def main(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    ard = [r for r in rows if r.get("source") == "arduino"]
    print(f"{len(rows)} logged frames, {len(ard)} answered by the Arduino")
    if not ard:
        return
    for key, label in [("frame_to_reply_ms", "camera frame -> Arduino decision (ms)"),
                       ("serial_rtt_ms", "serial round trip (ms)"),
                       ("mediapipe_ms", "MediaPipe landmarks on the laptop (ms)")]:
        v = [r[key] for r in ard]
        print(f"{label:46s} median {pct(v, 50):6.1f} | p95 {pct(v, 95):6.1f} | max {max(v):6.1f}")
    us = [r["infer_us"] for r in ard]
    print(f"{'model inference ON the Arduino (ms)':46s} median {pct(us, 50) / 1000:6.2f} | "
          f"p95 {pct(us, 95) / 1000:6.2f} | max {max(us) / 1000:6.2f}")
    agree = np.mean([r["cls"] == r["baseline"] for r in ard])
    print(f"agreement Arduino model vs MediaPipe canned gestures: {agree:.1%}")
    print("applied commands:", dict(Counter(r["applied"] for r in ard)))
    low = np.mean([r["conf"] < 0.65 for r in ard])
    print(f"frames below the 0.65 confidence threshold: {low:.1%}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bridge_log.jsonl")
