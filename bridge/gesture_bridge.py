"""Laptop side of the robot: webcam -> MediaPipe hand landmarks -> int8 features -> Arduino.

    python bridge/gesture_bridge.py --port COM5                 # real board (Linux: /dev/ttyACM0)
    python bridge/gesture_bridge.py --emulate reports/model_int8.npz   # no board: Python twin of the model
    python bridge/gesture_bridge.py                             # camera + MediaPipe baseline only

The Arduino decides the command (confidence threshold, 3-frame hold, STOP rules, watchdog).
Every answered frame is logged to bridge_log.jsonl: use bridge/analyze_log.py for the numbers
of the cahier (latency, on-board inference time, agreement with the MediaPipe baseline).
"""

import argparse
import json
import sys
import threading
from pathlib import Path
from time import monotonic, perf_counter, sleep

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from features import CLASSES, landmarks_to_features  # noqa: E402

HEADER = 0xA5
MIN_INTERVAL = 0.025       # never send faster than 40 frames/s
# Same table as the PC simulator (gesture_input.py): MediaPipe canned gesture -> command
BASELINE = {"Thumb_Up": "AVANCER", "Thumb_Down": "RECULER", "Victory": "GAUCHE",
            "Pointing_Up": "DROITE", "Open_Palm": "STOP"}


def build_packet(seq, feats):
    """0xA5 | seq | 40 x int8 | checksum  (43 bytes)."""
    body = bytes([seq & 0xFF]) + np.asarray(feats, dtype=np.int8).tobytes()
    return bytes([HEADER]) + body + bytes([sum(body) & 0xFF])


def parse_reply(line):
    """'P,seq,cls,conf%,infer_us,applied' -> dict, or None for any other line."""
    parts = line.strip().split(",")
    if len(parts) == 6 and parts[0] == "P":
        try:
            seq, cls, conf, us, applied = map(int, parts[1:])
        except ValueError:
            return None
        return dict(seq=seq, cls=cls, conf=conf / 100.0, infer_us=us, applied=applied)
    return None


class BoardLink:
    """Serial port + a reader thread that collects the Arduino's answers."""

    def __init__(self, port, baud):
        import serial                      # pyserial
        self.ser = serial.Serial(port, baud, timeout=0.05)
        sleep(2.0)                         # opening the port resets an Uno: wait for the bootloader
        self.ser.reset_input_buffer()
        self.replies = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while not self.stop.is_set():
            raw = self.ser.readline()
            if not raw:
                continue
            line = raw.decode("ascii", errors="ignore").strip()
            reply = parse_reply(line)
            if reply:
                reply["t_recv"] = monotonic()
                with self.lock:
                    self.replies[reply["seq"]] = reply
            elif line:
                print("[arduino]", line)

    def send(self, packet):
        self.ser.write(packet)

    def pop_replies(self):
        with self.lock:
            out, self.replies = list(self.replies.values()), {}
        return out

    def close(self):
        self.stop.set()
        self.ser.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial port of the Arduino, e.g. COM5 or /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--emulate", type=Path, help="model_int8.npz: run the Python twin instead of a board")
    ap.add_argument("--task", type=Path, default=Path("gesture_recognizer.task"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--log", type=Path, default=Path("bridge_log.jsonl"))
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    link = BoardLink(args.port, args.baud) if args.port else None
    twin = None
    if args.emulate:
        from int8_mlp_ref import Int8MLP
        twin = Int8MLP(args.emulate)

    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.task)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1)
    cam = cv2.VideoCapture(args.camera)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    pending, seq, last_ts, last_send = {}, 0, -1, 0.0
    shown = "waiting"
    with args.log.open("a") as log, \
            mp.tasks.vision.GestureRecognizer.create_from_options(options) as rec:
        try:
            while True:
                ok, frame = cam.read()
                t_frame = monotonic()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                last_ts = max(last_ts + 1, int(t_frame * 1000))
                t0 = perf_counter()
                result = rec.recognize_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ts)
                mp_ms = (perf_counter() - t0) * 1000

                base_name = base_score = None
                if result.gestures and result.gestures[0]:
                    base_name, base_score = result.gestures[0][0].category_name, result.gestures[0][0].score
                feats = None
                if result.hand_landmarks:
                    hand = result.handedness[0][0].category_name if result.handedness else "Right"
                    feats = landmarks_to_features(result.hand_landmarks[0], hand)

                meta = dict(t_frame=t_frame, mp_ms=mp_ms, base_gesture=base_name, base_score=base_score,
                            base_cmd=BASELINE.get(base_name, "AUTRE"))
                if feats is None:
                    shown = "NO HAND -> Arduino stops after 350 ms"
                elif t_frame - last_send >= MIN_INTERVAL:
                    last_send = t_frame
                    if link:
                        meta["t_sent"] = monotonic()
                        pending[seq & 0xFF] = meta
                        link.send(build_packet(seq, feats))
                    elif twin:
                        t1 = perf_counter()
                        cls, conf = twin.predict(feats)
                        us = int((perf_counter() - t1) * 1e6)
                        shown = f"[python twin] {CLASSES[int(cls[0])]} {float(conf[0]):.0%}"
                        log.write(json.dumps(dict(source="python-twin", seq=seq, mediapipe_ms=round(mp_ms, 2),
                                                  infer_us=us, cls=CLASSES[int(cls[0])], conf=round(float(conf[0]), 3),
                                                  baseline=meta["base_cmd"])) + "\n")
                    else:
                        shown = f"features OK | MediaPipe: {base_name}"
                    seq += 1

                if link:
                    for r in link.pop_replies():
                        m = pending.pop(r["seq"], None)
                        if m is None:
                            continue
                        entry = dict(source="arduino", seq=r["seq"], mediapipe_ms=round(m["mp_ms"], 2),
                                     serial_rtt_ms=round((r["t_recv"] - m["t_sent"]) * 1000, 2),
                                     frame_to_reply_ms=round((r["t_recv"] - m["t_frame"]) * 1000, 2),
                                     infer_us=r["infer_us"], cls=CLASSES[r["cls"]], conf=r["conf"],
                                     applied=CLASSES[r["applied"]], baseline=m["base_cmd"])
                        log.write(json.dumps(entry) + "\n")
                        shown = (f"Arduino: {entry['cls']} {r['conf']:.0%} -> {entry['applied']} | "
                                 f"{entry['frame_to_reply_ms']:.0f} ms | board {r['infer_us'] / 1000:.1f} ms")
                    pending = {k: v for k, v in pending.items() if t_frame - v["t_frame"] < 2.0}

                if not args.no_window:
                    view = cv2.flip(frame, 1)
                    cv2.putText(view, shown, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(view, f"MediaPipe baseline: {meta['base_cmd']}", (10, 56),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    cv2.imshow("fAIr bridge (ESC to quit)", view)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
                log.flush()
        finally:
            cam.release()
            cv2.destroyAllWindows()
            if link:
                link.close()


if __name__ == "__main__":
    main()
