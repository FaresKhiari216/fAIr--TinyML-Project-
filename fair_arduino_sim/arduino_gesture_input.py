"""Drop-in replacement for gesture_input.GestureCamera where the Arduino makes the decision.

What stays the same as the original simulator: the camera thread, the preview image, the 350 ms
"stale input" stop, the phone-stream support, the closed-fist firing in 1v1.
What changes: the movement decision. Instead of the MediaPipe canned gesture label + a Python
hold filter, each frame's 21 hand points become the 40 int8 numbers of training/features.py, go to
the Uno over USB, and the Uno's answer (class, confidence, applied command after its own safety
rules) becomes the Decision the simulator drives with.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from features import CLASSES, landmarks_to_features  # noqa: E402

from gesture_input import (CameraReading, Capture, Decision, GESTURES, GestureCamera,  # noqa: E402
                           GestureFilter, MIN_CONFIDENCE, PREVIEW_SIZE)

SIGN = {command: sign for sign, command in GESTURES.values()}       # AVANCER -> "Thumb up"
SIGN_BY_CLASS = {name: label for label, name in GESTURES.values()}
ANSWER_TIMEOUT = 0.15


@dataclass(frozen=True)
class ArduinoReading(CameraReading):
    board_us: int | None = None            # model inference time measured ON the Arduino
    link_ms: float | None = None           # serial round trip for this frame
    model_id: str | None = None
    source: str = "arduino"


def decision_from_reply(reply, google):
    """Turn the board's answer into the simulator's Decision.

    reply  : dict from ArduinoLink.request (cls, conf, applied)
    google : the Decision of the original MediaPipe filter for the same frame. Used ONLY to keep the
             closed-fist firing of the 1v1 mode and to log what Google's classifier said.
    """
    cls_name = CLASSES[reply["cls"]]
    action = CLASSES[reply["applied"]] if reply["applied"] < 5 else "STOP"
    conf = reply["conf"]
    gesture = google.gesture if google.gesture in {"Closed_Fist", *GESTURES} else None
    fist = google.gesture == "Closed_Fist"
    common = dict(classification=cls_name, action=action, gesture=gesture, confidence=conf,
                  fist_ready=fist and google.fist_ready)

    if action != "STOP":                                    # a move the board has confirmed
        return Decision(SIGN[action], stop_reason=None, **common)
    if fist:
        return Decision("Closed fist", stop_reason="unmapped_gesture", **common)
    if cls_name == "STOP":
        return Decision("Open palm", stop_reason=None, **common)
    if cls_name == "AUTRE":
        return Decision("Other gesture", stop_reason="unmapped_gesture", **common)
    if conf < MIN_CONFIDENCE:
        return Decision("Low confidence", stop_reason="low_confidence", **common)
    return Decision(f"Hold {SIGN_BY_CLASS[cls_name].lower()}", stop_reason="unstable_gesture", **common)


class ArduinoGestureCamera(GestureCamera):
    def __init__(self, source, link):
        self.link = link
        super().__init__(source)

    def _recognize(self, cv2, mp, recognizer):
        previous = Capture()
        timestamp = -1
        google_filter = GestureFilter()
        seq = 0
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._stop.is_set() or (
                    self._capture.frame is not None and self._capture is not previous))
                capture = self._capture
            if self._stop.is_set():
                return
            if capture.generation != previous.generation:
                google_filter = GestureFilter()
                self.link.reset()
            previous = capture

            frame = capture.frame
            height, width = frame.shape[:2]
            scale = min(1, 480 / width, 360 / height)
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            if scale < 1:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp = max(timestamp + 1, int(capture.received_at * 1000))
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            started_at = monotonic()
            result = recognizer.recognize_for_video(image, timestamp)
            inference_ms = (monotonic() - started_at) * 1000
            google = google_filter.update(result.gestures, capture.received_at)

            board_us = link_ms = None
            feats = None
            if result.hand_landmarks:
                hand = result.handedness[0][0].category_name if result.handedness else "Right"
                feats = landmarks_to_features(result.hand_landmarks[0], hand)
            if feats is None:
                self.link.reset()
                decision = Decision("No hand detected", stop_reason="no_hand")
            else:
                reply = self.link.request(seq, feats, ANSWER_TIMEOUT)
                seq += 1
                if reply is None:
                    why = self.link.error or "Arduino not answering"
                    decision = Decision(why[:28], stop_reason="arduino_timeout")
                else:
                    decision = decision_from_reply(reply, google)
                    board_us, link_ms = reply["infer_us"], reply.get("rtt_ms")

            scale = min(PREVIEW_SIZE[0] / size[0], PREVIEW_SIZE[1] / size[1])
            preview_size = tuple(max(1, round(dimension * scale)) for dimension in size)
            preview = cv2.resize(cv2.flip(rgb, 1), preview_size, interpolation=cv2.INTER_AREA)
            self._reading = ArduinoReading(decision, capture.generation, capture.received_at, inference_ms,
                                           preview.tobytes(), preview_size, board_us, link_ms,
                                           self.link.model_id, self.link.kind)
