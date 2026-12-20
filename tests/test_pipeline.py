"""End-to-end check of everything that can be checked without the physical board.

    python tests/test_pipeline.py

1. makes synthetic data and runs the real training/export script (in a temp copy of firmware/)
2. compiles the Arduino header on a PC and checks its logits against the Python twin
3. compiles the REAL .ino against a mock Arduino core and replays serial traffic:
   framing, checksum, resync, softmax confidence, hold-3-frames rule, STOP rules,
   link-loss watchdog and the T self-test.
Needs g++ (C++17). Not tested here: the AVR compile and the real timing (Arduino IDE shows both).
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "tests"))
from features import CLASSES, N_FEATURES  # noqa: E402
from int8_mlp_ref import Int8MLP  # noqa: E402
from make_synthetic_data import make  # noqa: E402

FW_SRC = ROOT / "firmware" / "gesture_classifier"
CONF_MIN, HOLD = 0.65, 3
STOP, AUTRE = 4, 5


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def build_frame(seq, feats, bad_checksum=False):
    body = bytes([seq]) + bytes(int(v) & 0xFF for v in feats)
    chk = (sum(body) + (1 if bad_checksum else 0)) & 0xFF
    return (bytes([0xA5]) + body + bytes([chk])).hex()


def mirror_decide(state, cls, conf):
    cand, n = state
    if cls in (AUTRE, STOP) or conf < CONF_MIN:
        return (STOP, 0), STOP
    cand, n = (cand, n + 1) if cls == cand else (cls, 1)
    return (cand, n), (cand if n >= HOLD else STOP)


def main():
    tmp = Path(tempfile.mkdtemp())
    FW = tmp / "firmware"                        # work on a copy: never touch your real model.h
    shutil.copytree(FW_SRC, FW)
    csv_path = tmp / "synthetic.csv"
    make(csv_path)

    # 1. training + export
    out = run([sys.executable, str(ROOT / "training" / "train_export.py"), "--csv", str(csv_path),
               "--test-sessions", "s3", "--firmware-dir", str(FW), "--reports-dir", str(tmp / "reports"),
               "--banner", "// DEMO MODEL trained on SYNTHETIC data: predictions are meaningless. "
                           "Run training/train_export.py on your real data to replace it."]).stdout
    print(out.strip().splitlines()[-6])
    ref = Int8MLP(tmp / "reports" / "model_int8.npz")

    # 2. header vs python twin
    cflags = ["g++", "-std=c++17", "-O1", "-ffp-contract=off", "-I", str(FW)]
    run(cflags + [str(ROOT / "tests" / "logits_host.cpp"), "-o", str(tmp / "logits")])
    rng = np.random.default_rng(1)
    xs = np.clip(rng.normal(0, 60, size=(2000, N_FEATURES)), -127, 127).astype(np.int8)
    res = run([str(tmp / "logits")], input="\n".join(" ".join(map(str, r)) for r in xs) + "\n")
    c_logits = np.array([[float(v) for v in l.split()] for l in res.stdout.strip().splitlines()])
    err = np.abs(c_logits - ref.logits(xs)).max()
    same_class = (c_logits.argmax(1) == ref.logits(xs).argmax(1)).mean()
    print(f"header vs python: max |logit diff| = {err:.2e}, same class on {same_class:.2%} of 2000 random inputs")
    assert err < 1e-3 and same_class == 1.0

    # 3. the real sketch on a mock core
    run(["g++", "-std=c++17", "-O1", "-ffp-contract=off", "-x", "c++", "-include",
         str(ROOT / "tests" / "arduino_mock.h"), "-I", str(FW), str(FW / "gesture_classifier.ino"),
         "-x", "c++", str(ROOT / "tests" / "host_main.cpp"), "-I", str(ROOT / "tests"),
         "-o", str(tmp / "sketch")])

    rng = np.random.default_rng(2)
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=range(1, 2 + N_FEATURES), dtype=int)
    labels, feats = data[:, 0], data[:, 1:]
    script, expected = [], []
    state, seq = (STOP, 0), 0
    for run_cls in [0, 0, 1, 4, 2, 3, 3, 5, 0, 1, 2]:                # runs of 6 frames per class
        idx = rng.choice(np.flatnonzero(labels == run_cls), 6, replace=False)
        for i in idx:
            x = feats[i].astype(np.int8)
            script.append("PKT " + build_frame(seq % 256, x))
            cls, conf = ref.predict(x)
            state, applied = mirror_decide(state, int(cls[0]), float(conf[0]))
            expected.append((seq % 256, int(cls[0]), int(round(conf[0] * 100)), applied))
            seq += 1
    script.append("PKT " + build_frame(200, feats[0].astype(np.int8), bad_checksum=True))   # dropped silently
    script.append("RAW 0001a5ff")                                                           # garbage, then resync
    script.append("PKT " + build_frame(201, feats[0].astype(np.int8)))
    cls, conf = ref.predict(feats[0].astype(np.int8))
    _, applied = mirror_decide(state, int(cls[0]), float(conf[0]))
    expected.append((201, int(cls[0]), int(round(conf[0] * 100)), applied))
    script += ["T", "TICK 400", "TICK 400"]

    proc = run([str(tmp / "sketch")], input="\n".join(script) + "\n").stdout.splitlines()
    assert proc[0].startswith("BOOT,"), proc[0]
    p_lines = [l.split(",") for l in proc if l.startswith("P,")]
    assert len(p_lines) == len(expected), (len(p_lines), len(expected))
    for got, exp in zip(p_lines, expected):
        seq_, cls_, conf_, _us, app_ = map(int, got[1:])
        assert (seq_, cls_, app_) == (exp[0], exp[1], exp[3]) and abs(conf_ - exp[2]) <= 1, (got, exp)
    print(f"sketch replay: {len(expected)} frames decoded, class/confidence/applied command all match; "
          f"bad checksum dropped; resync after garbage OK")

    t_lines = [l for l in proc if l.startswith("T,")]
    assert t_lines[-1] == "T,OK" and len(t_lines) == 7, t_lines
    assert proc.count("W,LINK_LOST") == 1, "watchdog must fire exactly once"
    pins_after_loss = [l for l in proc if l.startswith("S,")][-1]
    assert pins_after_loss == "S,0,0", pins_after_loss
    moved = any(a[3] in (0, 1, 2, 3) for a in expected)
    assert moved, "test never exercised a move command"
    print("self-test T,OK; watchdog fired once and outputs are off after link loss")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
