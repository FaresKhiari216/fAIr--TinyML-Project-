"""SYNTHETIC landmark data, only to test the pipeline and to build a DEMO model.h.
It says nothing about real accuracy: collect real data with training/collect_landmarks.py."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from features import CLASSES, N_FEATURES  # noqa: E402


def make(path, seed=0, per_class=150, sessions=("s1", "s2", "s3")):
    rng = np.random.default_rng(seed)
    centers = rng.integers(-100, 101, size=(len(CLASSES), N_FEATURES))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["session", "label"] + [f"f{i}" for i in range(N_FEATURES)])
        for s in sessions:
            for c in range(len(CLASSES)):
                x = np.clip(centers[c] + rng.normal(0, 14, size=(per_class, N_FEATURES)), -127, 127)
                for row in np.rint(x).astype(int):
                    w.writerow([s, c] + row.tolist())


if __name__ == "__main__":
    make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/synthetic_demo.csv"))
