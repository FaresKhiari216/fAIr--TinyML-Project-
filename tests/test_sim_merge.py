"""Tests for the simulator + Arduino merge (folder fair_arduino_sim/), without camera, board or screen.

    python tests/test_sim_merge.py

1. protocol helpers equal the bridge's;
2. the Python twin link applies exactly the same safety rules as the sketch (hold 3, STOP, confidence);
3. the board's reply becomes the right simulator Decision (including the 1v1 closed-fist firing);
4. the camera thread: fake frames + fake MediaPipe + scripted board -> readings the simulator can use;
5. the real simulator loop runs headless with those readings and logs the applied commands.
"""
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "fair_arduino_sim"
for p in (ROOT / "tests", ROOT / "training", ROOT / "bridge", SIM):
    sys.path.insert(0, str(p))
from features import CLASSES  # noqa: E402
from make_synthetic_data import make  # noqa: E402
from test_pipeline import build_frame, mirror_decide, run  # noqa: E402
import arduino_link as AL  # noqa: E402
import arduino_gesture_input as AG  # noqa: E402
from gesture_input import Decision, GestureFilter  # noqa: E402

STOP = 4


def test_protocol():
    from gesture_bridge import build_packet, parse_reply
    rng = np.random.default_rng(0)
    f = rng.integers(-127, 128, 40).astype(np.int8)
    assert AL.build_packet(9, f) == build_packet(9, f) and AL.build_packet(9, f).hex() == build_frame(9, f)
    for line in ("P,7,3,92,4100,3", "W,LINK_LOST", "P,1,2", "BOOT,8b33355b"):
        assert AL.parse_reply(line) == parse_reply(line), line
    print("1 protocol helpers equal the bridge's")


def test_twin_rules():
    tmp = Path(tempfile.mkdtemp())
    make(tmp / "s.csv")
    run([sys.executable, str(ROOT / "training" / "train_export.py"), "--csv", str(tmp / "s.csv"),
         "--test-sessions", "s3", "--firmware-dir", str(tmp / "fw"), "--reports-dir", str(tmp / "rep")])
    link = AL.EmulatedLink(tmp / "rep" / "model_int8.npz")
    from int8_mlp_ref import Int8MLP
    ref = Int8MLP(tmp / "rep" / "model_int8.npz")
    data = np.loadtxt(tmp / "s.csv", delimiter=",", skiprows=1, usecols=range(1, 42), dtype=int)
    labels, feats = data[:, 0], data[:, 1:]
    rng = np.random.default_rng(3)
    state, moved = (STOP, 0), 0
    for seq, run_cls in enumerate([0, 0, 1, 4, 2, 3, 3, 5, 0, 1, 2] * 3):
        for i in rng.choice(np.flatnonzero(labels == run_cls), 6, replace=False):
            x = feats[i].astype(np.int8)
            cls, conf = ref.predict(x)
            state, expected = mirror_decide(state, int(cls[0]), float(conf[0]))
            reply = link.request(seq, x)
            assert reply["applied"] == expected and reply["cls"] == int(cls[0]), (reply, expected)
            moved += expected < 4
    assert moved > 10
    link.reset()
    assert link.applied == STOP and link.cand_n == 0
    print(f"2 python-twin link == sketch rules on {33 * 6} frames ({moved} move frames)")


def test_decisions():
    none = Decision("x")
    fist = Decision("Closed fist", gesture="Closed_Fist", confidence=0.9, fist_ready=True)
    cases = [  # reply (cls, conf, applied), google decision, expected (status, action, stop_reason)
        ((0, 0.93, 0), none, ("Thumb up", "AVANCER", None)),
        ((1, 0.80, 1), none, ("Thumb down", "RECULER", None)),
        ((2, 0.70, 4), none, ("Hold peace sign", "STOP", "unstable_gesture")),
        ((3, 0.40, 4), none, ("Low confidence", "STOP", "low_confidence")),
        ((4, 0.95, 4), none, ("Open palm", "STOP", None)),
        ((5, 0.90, 4), none, ("Other gesture", "STOP", "unmapped_gesture")),
        ((5, 0.90, 4), fist, ("Closed fist", "STOP", "unmapped_gesture")),
    ]
    for (cls, conf, applied), g, (status, action, reason) in cases:
        d = AG.decision_from_reply(dict(cls=cls, conf=conf, applied=applied), g)
        assert (d.status, d.action, d.stop_reason) == (status, action, reason), (d, status)
        assert d.classification == CLASSES[cls]
    d = AG.decision_from_reply(dict(cls=5, conf=0.9, applied=4), fist)
    assert d.fist_ready and d.gesture == "Closed_Fist"
    d = AG.decision_from_reply(dict(cls=4, conf=0.9, applied=4), Decision("Open palm", gesture="Open_Palm"))
    assert d.gesture == "Open_Palm" and d.classification == "STOP"
    print("3 board reply -> simulator Decision: all cases right")


class FakeLink:
    kind, model_id, error = "arduino", "fake0001", None

    def __init__(self, replies):
        self.replies, self.i, self.sent, self.resets = replies, 0, [], 0

    def request(self, seq, feats, timeout=0.15):
        self.sent.append((seq, np.asarray(feats).copy()))
        if self.i >= len(self.replies):
            return None
        r = dict(self.replies[self.i], seq=seq & 0xFF, infer_us=5200, rtt_ms=16.0)
        self.i += 1
        return r

    def reset(self):
        self.resets += 1


class P:
    def __init__(self, x, y):
        self.x, self.y = x, y


class Cat:
    def __init__(self, name, score):
        self.category_name, self.score = name, score


class Result:
    def __init__(self, hand, gesture):
        self.hand_landmarks = [[P(0.5 + 0.01 * (i - 10), 0.5 - 0.02 * (i - 10)) for i in range(21)]] if hand else []
        self.handedness = [[Cat("Right", 0.99)]] if hand else []
        self.gestures = [[Cat(gesture, 0.9)]] if hand and gesture else []


class FakeRecognizer:
    def __init__(self, results):
        self.results, self.i = results, 0

    def recognize_for_video(self, image, ts):
        r = self.results[min(self.i, len(self.results) - 1)]
        self.i += 1
        return r


def make_camera(link):
    import cv2
    import mediapipe as mp
    from threading import Condition, Event
    from gesture_input import Capture
    cam = AG.ArduinoGestureCamera.__new__(AG.ArduinoGestureCamera)
    cam.link, cam._reading, cam._startup_error = link, None, None
    cam._capture, cam._changed, cam._stop = Capture(), Condition(), Event()
    return cam, cv2, mp


def test_camera_thread():
    link = FakeLink([dict(cls=0, conf=0.9, applied=4), dict(cls=0, conf=0.9, applied=4),
                     dict(cls=0, conf=0.9, applied=0), dict(cls=4, conf=0.9, applied=4)])
    cam, cv2, mp = make_camera(link)
    results = [Result(True, "Thumb_Up")] * 3 + [Result(False, None)] + [Result(True, "Closed_Fist")] * 3
    rec = FakeRecognizer(results)
    t = threading.Thread(target=cam._recognize, args=(cv2, mp, rec), daemon=True)
    t.start()
    from gesture_input import Capture
    seen = []
    for gen in range(len(results)):
        frame = np.zeros((480, 640, 3), np.uint8)
        with cam._changed:
            cam._capture = Capture(1, frame, time.monotonic())
            cam._changed.notify_all()
        deadline = time.monotonic() + 2
        while (cam._reading is None or cam._reading.received_at != cam._capture.received_at) and time.monotonic() < deadline:
            time.sleep(0.005)
        r = cam._reading
        assert r is not None and r.received_at == cam._capture.received_at, f"no reading for frame {gen}"
        seen.append((r.decision.status, r.decision.action, r.board_us, r.model_id))
        time.sleep(0.002)
    cam._stop.set()
    with cam._changed:
        cam._changed.notify_all()
    t.join(2)
    assert [s[1] for s in seen[:4]] == ["STOP", "STOP", "AVANCER", "STOP"], seen
    assert seen[2][0] == "Thumb up" and seen[2][2] == 5200 and seen[2][3] == "fake0001"
    assert seen[3][0] == "No hand detected"                    # frame 4: no hand -> immediate stop, no packet
    assert len(link.sent) == 6 and link.resets >= 1            # 7 frames, 1 without a hand
    assert link.sent[0][1].shape == (40,) and link.sent[0][1].dtype == np.int8
    assert seen[4][0] == "Closed fist" and seen[4][1] == "STOP"          # fist frame, board says STOP
    assert seen[5][0] == "Arduino not answering" and seen[5][1] == "STOP"   # replies ran out -> stop
    print("4 camera thread: frames -> features -> board -> readings; no hand and silent board stop the drive")


def test_sim_loop():
    import pygame
    import robot_simulation as sim
    from gesture_input import Capture  # noqa: F401
    t0 = time.monotonic()

    class FakeCam:
        def __init__(self, source):
            pass

        def latest(self, now):
            phase = time.monotonic() - t0
            if phase < 0.6:
                d = AG.decision_from_reply(dict(cls=0, conf=0.95, applied=0), Decision("x"))
            elif phase < 1.0:
                d = AG.decision_from_reply(dict(cls=4, conf=0.95, applied=4), Decision("x", gesture="Open_Palm"))
            else:
                d = AG.decision_from_reply(dict(cls=1, conf=0.9, applied=1), Decision("x"))
            return AG.ArduinoReading(d, 1, now, 12.0, bytes(250 * 188 * 3), (250, 188), 5100, 16.0, "fake0001")

        def close(self, wait=True):
            pass

    sim.GestureCamera = FakeCam
    log = Path(tempfile.mkdtemp()) / "events.jsonl"
    threading.Timer(1.6, lambda: pygame.event.post(pygame.event.Event(pygame.QUIT))).start()
    sim.main(0, log)
    import json
    events = [json.loads(l) for l in log.read_text().splitlines()]
    cmds = [e["applied_command"] for e in events]
    assert {"AVANCER", "STOP", "RECULER"} <= set(cmds), set(cmds)
    assert cmds.index("AVANCER") < cmds.index("STOP") < cmds.index("RECULER")
    assert all(e["decision_source"] == "arduino" and e["board_inference_us"] == 5100 and
               e["board_model_id"] == "fake0001" for e in events)
    print(f"5 real simulator loop ran headless: {len(events)} logged frames, commands in order "
          f"AVANCER -> STOP -> RECULER, board fields in the log")


if __name__ == "__main__":
    test_protocol()
    test_twin_rules()
    test_decisions()
    test_camera_thread()
    test_sim_loop()
    print("SIM MERGE TESTS PASSED")
