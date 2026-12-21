"""The link between the simulator and the Arduino (or its Python twin).

The simulator asks: "here are the 40 hand numbers of this camera frame, what is the decision?"
The answer comes from the Uno over USB serial (same protocol as bridge/gesture_bridge.py), or from
`EmulatedLink`, which runs the bit-exact Python twin of the model with the same safety rules, for
testing without a board.

A reply is a dict: seq, cls (what the model predicted), conf (0..1), infer_us (time ON the board),
applied (command the robot should apply now, after the hold-3 and STOP rules), rtt_ms (serial round trip).
"""

import sys
import threading
from pathlib import Path
from time import monotonic, perf_counter, sleep

ROOT = Path(__file__).resolve().parents[1]          # the repo root, next to training/ and bridge/
sys.path.insert(0, str(ROOT / "training"))
from features import CLASSES  # noqa: E402

import numpy as np  # noqa: E402

HEADER = 0xA5
STOP, AUTRE = CLASSES.index("STOP"), CLASSES.index("AUTRE")
CONF_MIN, HOLD_FRAMES = 0.65, 3                     # same values as the sketch


def build_packet(seq, feats):
    """0xA5 | seq | 40 x int8 | checksum  (43 bytes). Same as bridge/gesture_bridge.py."""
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


class ArduinoLink:
    """Real board over USB serial."""

    kind = "arduino"

    def __init__(self, port, baud=115200):
        import serial                                   # pyserial
        self.ser = serial.Serial(port, baud, timeout=0.05)
        sleep(2.0)                                      # opening the port resets an Uno
        self.ser.reset_input_buffer()
        self.model_id = None
        self.error = None
        self._replies = {}
        self._cond = threading.Condition()
        self._stop = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while not self._stop.is_set():
            try:
                raw = self.ser.readline()
            except Exception as exc:                    # cable pulled
                self.error = f"serial error: {exc}"
                return
            if not raw:
                continue
            line = raw.decode("ascii", errors="ignore").strip()
            reply = parse_reply(line)
            if reply:
                reply["t_recv"] = monotonic()
                with self._cond:
                    self._replies[reply["seq"]] = reply
                    self._cond.notify_all()
            elif line.startswith("BOOT,"):
                self.model_id = line.split(",", 1)[1]
                print("[arduino] model", self.model_id)
            elif line:
                print("[arduino]", line)

    def request(self, seq, feats, timeout=0.15):
        """Send one frame, wait for its reply. None = the board did not answer in time."""
        if self.error:
            return None
        key = seq & 0xFF
        with self._cond:
            self._replies.pop(key, None)
        t_sent = monotonic()
        try:
            self.ser.write(build_packet(seq, feats))
        except Exception as exc:
            self.error = f"serial error: {exc}"
            return None
        with self._cond:
            if not self._cond.wait_for(lambda: key in self._replies, timeout):
                return None
            reply = self._replies.pop(key)
        reply["rtt_ms"] = (reply["t_recv"] - t_sent) * 1000
        return reply

    def reset(self):
        """Nothing to do: with no frames the board's own watchdog stops the robot after 350 ms."""

    def close(self):
        self._stop.set()
        try:
            self.ser.close()
        except Exception:
            pass


class EmulatedLink:
    """Python twin of the board: same model, same safety rules. For tests without an Arduino."""

    kind = "python-twin"
    error = None

    def __init__(self, npz_path):
        from int8_mlp_ref import Int8MLP
        self.twin = Int8MLP(npz_path)
        self.model_id = "twin"
        self.reset()

    def reset(self):
        self.cand, self.cand_n, self.applied = STOP, 0, STOP

    def request(self, seq, feats, timeout=0.15):
        t0 = perf_counter()
        cls, conf = self.twin.predict(np.asarray(feats, dtype=np.int8))
        cls, conf = int(cls[0]), float(conf[0])
        us = int((perf_counter() - t0) * 1e6)
        if cls in (AUTRE, STOP) or conf < CONF_MIN:     # mirrors decide() in the sketch
            self.cand, self.cand_n = STOP, 0
            self.applied = STOP
        else:
            if cls == self.cand:
                self.cand_n = min(self.cand_n + 1, 255)
            else:
                self.cand, self.cand_n = cls, 1
            self.applied = self.cand if self.cand_n >= HOLD_FRAMES else STOP
        return dict(seq=seq & 0xFF, cls=cls, conf=round(conf, 2), infer_us=us,
                    applied=self.applied, rtt_ms=(perf_counter() - t0) * 1000)

    def close(self):
        pass


def make_link(port=None, emulate=None, baud=115200):
    if port:
        return ArduinoLink(port, baud)
    if emulate:
        return EmulatedLink(emulate)
    raise ValueError("give --port (the Arduino) or --emulate (Python twin)")
