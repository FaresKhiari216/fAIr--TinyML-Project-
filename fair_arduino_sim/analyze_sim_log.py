"""Numbers for the cahier from the merged simulator's log.

    python fair_arduino_sim/analyze_sim_log.py gesture_events_arduino.jsonl

The simulator writes one line each time the decision changes. Latency = camera frame received ->
command applied in Pygame (it includes MediaPipe on the laptop, the serial round trip and the Uno).
Not included: video capture before the frame is read, and motor response.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def main(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    ard = [r for r in rows if r.get("decision_source") == "arduino"]
    print(f"{len(rows)} logged events, {len(ard)} decided by the Arduino")
    if not ard:
        return

    def line(label, values, unit=""):
        values = [v for v in values if v is not None]
        if values:
            print(f"{label:46s} median {pct(values, 50):7.2f} | p95 {pct(values, 95):7.2f} | max {max(values):7.2f} {unit}")

    line("camera frame -> command applied in Pygame", [r.get("image_to_command_ms") for r in ard], "ms")
    line("MediaPipe on the laptop", [r.get("inference_ms") for r in ard], "ms")
    line("serial round trip", [r.get("serial_rtt_ms") for r in ard], "ms")
    line("model inference ON the Arduino", [None if r.get("board_inference_us") is None else r["board_inference_us"] / 1000
                                            for r in ard], "ms")
    print("model ids seen:", dict(Counter(r.get("board_model_id") for r in ard)))
    print("applied commands:", dict(Counter(r["applied_command"] for r in ard)))
    print("automatic stop reasons:", dict(Counter(r["stop_reason"] for r in ard if r.get("stop_reason"))))
    moving = [r for r in ard if r["applied_command"] not in ("STOP", "KEYBOARD")]
    print(f"events applying a move command: {len(moving)} ({len(moving) / len(ard):.1%})")
    slow = [r for r in ard if (r.get("image_to_command_ms") or 0) > 350]
    print(f"events slower than 350 ms: {len(slow)} ({len(slow) / len(ard):.1%})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
