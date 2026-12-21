from dataclasses import dataclass
from pathlib import Path
from sys import platform
from threading import Condition, Event, Thread
from time import monotonic


_HERE = Path(__file__).resolve().parent
MODEL_PATH = next((p for p in (_HERE / "gesture_recognizer.task", _HERE.parent / "gesture_recognizer.task")
                   if p.is_file()), _HERE.parent / "gesture_recognizer.task")   # merge: also look in the repo root
PREVIEW_SIZE = (250, 188)
MIN_CONFIDENCE = 0.65
HOLD_SECONDS = 0.15
STALE_AFTER = 0.35
MOTION = {
    "AVANCER": (1, 0), "RECULER": (-1, 0), "GAUCHE": (0, -1),
    "DROITE": (0, 1), "STOP": (0, 0),
}
GESTURES = {
    "Thumb_Up": ("Thumb up", "AVANCER"),
    "Thumb_Down": ("Thumb down", "RECULER"),
    "Victory": ("Peace sign", "GAUCHE"),
    "Pointing_Up": ("Index finger up", "DROITE"),
    "Open_Palm": ("Open palm", "STOP"),
}


@dataclass(frozen=True)
class Decision:
    status: str
    classification: str = "AUTRE"
    action: str = "STOP"
    gesture: str | None = None
    confidence: float | None = None
    stop_reason: str | None = None
    fist_ready: bool = False


class GestureFilter:
    def __init__(self):
        self.name = None
        self.started_at = 0.0
        self.last_seen = 0.0

    def update(self, categories, now):
        category = categories[0][0] if categories and categories[0] else None
        name = category.category_name if category else None
        score = category.score if category else None
        reason = None
        if not categories:
            reason = ("No hand detected", "no_hand")
        elif score is None:
            reason = ("Unknown gesture", "unknown_gesture")
        elif score <= MIN_CONFIDENCE:
            reason = ("Low confidence", "low_confidence")
        elif name not in GESTURES and name != "Closed_Fist":
            reason = ("Unknown gesture", "unknown_gesture")

        previous = self.name if now - self.last_seen < STALE_AFTER else None
        self.name = None if reason else name
        self.last_seen = now
        if reason:
            return Decision(reason[0], gesture=name, confidence=score, stop_reason=reason[1])

        if self.name != previous:
            self.started_at = now
        if name == "Closed_Fist":
            return Decision("Closed fist", gesture=name, confidence=score,
                            stop_reason="unmapped_gesture", fist_ready=now - self.started_at >= HOLD_SECONDS)
        sign, classification = GESTURES[name]
        if classification != "STOP" and now - self.started_at < HOLD_SECONDS:
            return Decision(f"Hold {sign.lower()}", classification, "STOP", name, score,
                            "unstable_gesture")
        return Decision(sign, classification, classification, name, score)


@dataclass(frozen=True)
class CameraReading:
    decision: Decision
    generation: int = 0
    received_at: float | None = None
    inference_ms: float | None = None
    preview: bytes = b""
    size: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class Capture:
    generation: int = 0
    frame: object = None
    received_at: float = 0.0
    status: str = "Opening video source"
    reason: str = "starting"


class GestureCamera:
    def __init__(self, source):
        self.source = source
        self._network = isinstance(source, str)
        self._reading = None
        self._startup_error = None
        self._capture = Capture()
        self._changed = Condition()
        self._stop = Event()
        self._worker = Thread(target=self._run, daemon=True)
        self._worker.start()

    def latest(self, now):
        if self._startup_error is not None:
            return CameraReading(self._startup_error)
        capture = self._capture
        reading = self._reading
        if capture.frame is None:
            return CameraReading(Decision(capture.status, stop_reason=capture.reason))
        if reading is None or reading.generation != capture.generation:
            if now - capture.received_at >= STALE_AFTER:
                return CameraReading(Decision("Video feed timed out", stop_reason="video_timeout"))
            return CameraReading(Decision("Waiting for recognition", stop_reason="starting"))
        if now - capture.received_at >= STALE_AFTER:
            return CameraReading(Decision("Video feed timed out", stop_reason="video_timeout"))
        if now - reading.received_at >= STALE_AFTER:
            return CameraReading(Decision("Recognition timed out", stop_reason="command_timeout"))
        return reading

    def close(self, *, wait=True):
        self._stop.set()
        with self._changed:
            self._changed.notify_all()
        if wait:
            self._worker.join(timeout=1)

    def _publish_capture(self, capture):
        with self._changed:
            self._capture = capture
            self._changed.notify_all()

    def _read_frames(self, cv2):
        generation = 0
        while not self._stop.is_set():
            generation += 1
            camera = None
            status, reason = "Video source unavailable", "source_unavailable"
            try:
                if self._network:
                    camera = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, [
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2000,
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1000,
                    ])
                else:
                    backend = cv2.CAP_DSHOW if platform == "win32" else cv2.CAP_ANY
                    camera = cv2.VideoCapture(self.source, backend)
                    if backend != cv2.CAP_ANY and not camera.isOpened() and not self._stop.is_set():
                        camera.release()
                        camera = cv2.VideoCapture(self.source)
                    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

                if camera.isOpened():
                    status, reason = "Video feed disconnected", "video_lost"
                    while not self._stop.is_set():
                        success, frame = camera.read()
                        received_at = monotonic()
                        if not success:
                            break
                        self._publish_capture(Capture(generation, frame, received_at))
            except cv2.error:
                pass  # Publish a stopped state and retry the source below.
            finally:
                self._publish_capture(Capture(generation, status=status, reason=reason))
                if camera is not None:
                    camera.release()

            if self._stop.wait(0.75):
                return

    def _run(self):
        if not MODEL_PATH.is_file():
            self._startup_error = Decision("Model missing. See README.", stop_reason="model_missing")
            return
        try:
            import cv2
            import mediapipe as mp

            options = mp.tasks.vision.GestureRecognizerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=1,
            )
            with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
                capture_worker = Thread(target=self._read_frames, args=(cv2,), daemon=True)
                capture_worker.start()
                try:
                    self._recognize(cv2, mp, recognizer)
                finally:
                    self._stop.set()
                    capture_worker.join(timeout=0.75)
        except Exception as error:
            self._startup_error = Decision("Gesture input error. See terminal.", stop_reason="input_error")
            print(f"Gesture input failed: {error}")

    def _recognize(self, cv2, mp, recognizer):
        previous = Capture()
        timestamp = -1
        gesture_filter = GestureFilter()
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._stop.is_set() or (
                    self._capture.frame is not None and self._capture is not previous
                ))
                capture = self._capture
            if self._stop.is_set():
                return
            if capture.generation != previous.generation:
                gesture_filter = GestureFilter()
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
            decision = gesture_filter.update(result.gestures, capture.received_at)

            scale = min(PREVIEW_SIZE[0] / size[0], PREVIEW_SIZE[1] / size[1])
            preview_size = tuple(max(1, round(dimension * scale)) for dimension in size)
            preview = cv2.resize(cv2.flip(rgb, 1), preview_size, interpolation=cv2.INTER_AREA)
            self._reading = CameraReading(decision, capture.generation, capture.received_at,
                                          inference_ms, preview.tobytes(), preview_size)
