"""Record labelled hand-landmark samples from the laptop webcam.

Usage (from the project folder, with gesture_recognizer.task next to it):
    python training/collect_landmarks.py --session fares_lamp_close

Keys:   1 AVANCER   2 RECULER   3 GAUCHE   4 DROITE   5 STOP   6 AUTRE
        press the same key (or SPACE) again to stop recording, ESC to quit.

One CSV row per frame:  session,label,f0..f39
`session` = who / where / which light. Training can hold out whole sessions
(a different person or place) for an honest test set.
"""

import argparse
import csv
import sys
from pathlib import Path
from time import monotonic

import cv2
import mediapipe as mp

sys.path.insert(0, str(Path(__file__).parent))
from features import CLASSES, N_FEATURES, landmarks_to_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="e.g. ghofrane_window_far")
    ap.add_argument("--out", type=Path, default=Path("data/landmarks.csv"))
    ap.add_argument("--task", type=Path, default=Path("gesture_recognizer.task"))
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out.exists()
    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.task)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1)
    cam = cv2.VideoCapture(args.camera)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    counts = [0] * len(CLASSES)
    recording = None
    last_ts = -1
    with args.out.open("a", newline="") as fh, \
            mp.tasks.vision.GestureRecognizer.create_from_options(options) as rec:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(["session", "label"] + [f"f{i}" for i in range(N_FEATURES)])
        while True:
            ok, frame = cam.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = max(last_ts + 1, int(monotonic() * 1000))
            last_ts = ts
            result = rec.recognize_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            feats = None
            if result.hand_landmarks:
                hand = result.handedness[0][0].category_name if result.handedness else "Right"
                feats = landmarks_to_features(result.hand_landmarks[0], hand)
                if feats is not None and recording is not None:
                    writer.writerow([args.session, recording] + feats.tolist())
                    counts[recording] += 1

            view = cv2.flip(frame, 1)          # mirror for the human only
            if result.hand_landmarks:
                h, w = view.shape[:2]
                for p in result.hand_landmarks[0]:
                    cv2.circle(view, (int((1 - p.x) * w), int(p.y * h)), 3, (0, 255, 0), -1)
            status = f"REC {CLASSES[recording]}" if recording is not None else "not recording"
            cv2.putText(view, status + ("" if feats is not None else "  (no hand)"),
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255) if recording is not None else (255, 255, 255), 2)
            cv2.putText(view, " ".join(f"{i + 1}:{n}" for i, n in enumerate(counts)),
                        (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.imshow("collect_landmarks", view)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == 32:
                recording = None
            elif ord("1") <= key <= ord("6"):
                label = key - ord("1")
                recording = None if recording == label else label
            fh.flush()
    cam.release()
    cv2.destroyAllWindows()
    print("Samples this run:", dict(zip(CLASSES, counts)))


if __name__ == "__main__":
    main()
