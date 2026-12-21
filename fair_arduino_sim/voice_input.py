"""Offline, short-duration drive commands from the PC microphone."""

from dataclasses import dataclass
import json
from pathlib import Path
from threading import Event, Thread
from time import monotonic


MODEL_NAME = "vosk-model-small-en-us-0.15"
MODEL_PATH = Path(__file__).with_name(MODEL_NAME)
WORDS = {
    "forward": "AVANCER",
    "forwards": "AVANCER",
    "backward": "RECULER",
    "backwards": "RECULER",
    "left": "GAUCHE",
    "right": "DROITE",
    "stop": "STOP",
}
LABELS = {
    "AVANCER": "Forward",
    "RECULER": "Backward",
    "GAUCHE": "Left",
    "DROITE": "Right",
    "STOP": "Stop",
}
DURATION = {
    "AVANCER": 0.75,
    "RECULER": 0.75,
    "GAUCHE": 0.60,
    "DROITE": 0.60,
    "STOP": 0.75,
}


def command_from_result(result):
    command = WORDS.get(result.get("text", ""))
    words = result.get("result", [])
    if command is not None and len(words) == 1 and words[0].get("conf", 0) >= 0.65:
        return command
    return None


@dataclass(frozen=True)
class VoiceReading:
    status: str
    command: str | None = None
    issued_at: float = 0.0

    def active(self, now, since):
        if self.command is not None and since < self.issued_at <= now < self.issued_at + DURATION[self.command]:
            return self.command
        return None


class VoiceListener:
    def __init__(self):
        self.reading = VoiceReading("Starting microphone")
        self._stop = Event()
        self._worker = Thread(target=self._run, daemon=True)
        self._worker.start()

    def close(self):
        self._stop.set()
        self._worker.join(timeout=0.5)

    def _run(self):
        if not MODEL_PATH.is_dir():
            self.reading = VoiceReading("Voice model missing. See README.")
            return
        try:
            import sounddevice as audio
            from vosk import KaldiRecognizer, Model, SetLogLevel
        except (ImportError, OSError) as error:
            self.reading = VoiceReading("Voice setup required. See README.")
            print(f"Voice dependencies could not load: {error}")
            return

        try:
            SetLogLevel(-1)
            model = Model(str(MODEL_PATH))
            if self._stop.is_set():
                return
            rate = int(audio.query_devices(kind="input")["default_samplerate"])
            recognizer = KaldiRecognizer(model, rate, json.dumps([*WORDS, "[unk]"]))
            recognizer.SetWords(True)
            frames = max(1, rate // 20)
            with audio.RawInputStream(samplerate=rate, channels=1, dtype="int16", blocksize=frames) as mic:
                self.reading = VoiceReading("Listening for a command")
                while not self._stop.is_set():
                    samples, overflowed = mic.read(frames)
                    if overflowed:
                        recognizer.Reset()
                        self.reading = VoiceReading("Listening for a command")
                    elif recognizer.AcceptWaveform(bytes(samples)):
                        command = command_from_result(json.loads(recognizer.Result()))
                        if command:
                            self.reading = VoiceReading("Listening for a command", command, monotonic())
        except Exception as error:
            self.reading = VoiceReading("Voice input unavailable. See terminal.")
            print(f"Voice input failed: {error}")
