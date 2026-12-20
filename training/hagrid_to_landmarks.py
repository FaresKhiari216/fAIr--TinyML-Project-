"""Turn a HaGRID image subset into the landmark CSV used for training.

    python training/hagrid_to_landmarks.py --root data/hagrid --annotations data/hagrid_ann

For every image: MediaPipe (the Google model) finds the hand and its 21 landmarks,
`features.py` turns them into the same 40 int8 numbers the Arduino model uses, and the
label comes from the HaGRID class (the folder name). Nothing is recorded by hand.

Layout it understands (it searches --root recursively, so extra sub-folders are fine):
    <root>/.../<class>/<image id>.jpg          e.g. like/00005c9c-....jpg or train_val_like/...
    <annotations>/<class>.json                 optional, official HaGRID format
Annotations are optional but recommended: they give the subject id (`user_id`) so that
training can keep whole persons out for an honest test, and the hand box, so the right
hand is used when two hands are in the picture.

Output: CSV `session,label,f0..f39` (session = u_<subject>), same format as collect_landmarks.py.
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from features import CLASSES, N_FEATURES, landmarks_to_features  # noqa: E402

# ---- HOW HaGRID CLASSES BECOME OUR 6 CLASSES (edit here if you disagree) -------------------
TO_COMMAND = {          # HaGRID class -> index in CLASSES
    "like": 0,          # thumb up            -> AVANCER
    "dislike": 1,       # thumb down          -> RECULER
    "peace": 2,         # V sign              -> GAUCHE
    "one": 3,           # index finger up     -> DROITE
    "palm": 4,          # open palm           -> STOP
    "stop": 4,          # open palm           -> STOP
}
AUTRE_CLASSES = ("fist", "ok", "call", "rock", "mute", "four", "three", "no_gesture")
AUTRE = CLASSES.index("AUTRE")
# Left out on purpose: they look too much like a command (two_up ~ peace, *_inverted ~ their
# normal version, three2 ~ three) and would add wrong labels: two_up, two_up_inverted,
# peace_inverted, stop_inverted, three2, and every class added in HaGRIDv2.

# What Google's GestureRecognizer should say for the command classes (used by --require-agree).
GOOGLE_EXPECTED = {"like": "Thumb_Up", "dislike": "Thumb_Down", "one": "Pointing_Up",
                   "palm": "Open_Palm", "stop": "Open_Palm", "peace": "Victory"}
KNOWN = set(TO_COMMAND) | set(AUTRE_CLASSES)
IMG_EXT = {".jpg", ".jpeg", ".png"}


def class_of(path):
    """HaGRID class from the parent folder name ('train_val_like' -> 'like')."""
    name = path.parent.name
    for prefix in ("train_val_", "trainval_", "test_", "train_", "val_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def load_annotations(folder):
    ann = {}
    if folder is None:
        return ann
    for js in sorted(Path(folder).rglob("*.json")):
        try:
            ann.update(json.loads(js.read_text()))
        except (ValueError, OSError):
            print("skipped unreadable annotation file", js)
    return ann


def pick_hand(hands, entry, hagrid_class):
    """Choose the detected hand that lies in the annotated box of this class."""
    if not hands:
        return None
    if entry is None:
        return hands[0]
    boxes = [b for b, lab in zip(entry.get("bboxes", []), entry.get("labels", []))
             if lab == hagrid_class]
    if not boxes:
        return hands[0]
    x, y, w, h = boxes[0]
    for hand in hands:
        cx = float(np.mean([p.x for p in hand["landmarks"]]))
        cy = float(np.mean([p.y for p in hand["landmarks"]]))
        if x - 0.15 * w <= cx <= x + 1.15 * w and y - 0.15 * h <= cy <= y + 1.15 * h:
            return hand
    return None


def make_mediapipe_detector(task_path):
    import cv2
    import mediapipe as mp
    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(task_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=2)
    rec = mp.tasks.vision.GestureRecognizer.create_from_options(options)

    def detect(path):
        bgr = cv2.imread(str(path))
        if bgr is None:
            return []
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)   # NOT flipped: same as the live bridge
        res = rec.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        out = []
        for i, lm in enumerate(res.hand_landmarks):
            out.append(dict(
                landmarks=lm,
                handedness=res.handedness[i][0].category_name if res.handedness else "Right",
                google=res.gestures[i][0].category_name if res.gestures and res.gestures[i] else "None"))
        return out
    return detect


def collect_files(root):
    by_class = defaultdict(list)
    skipped = Counter()
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() in IMG_EXT:
            c = class_of(p)
            if c in KNOWN:
                by_class[c].append(p)
            else:
                skipped[c] += 1
    return by_class, skipped


def quotas(by_class, per_class, autre_total):
    """How many images to take from each HaGRID class."""
    q = {}
    sources = Counter(TO_COMMAND[c] for c in TO_COMMAND)
    for c, target in TO_COMMAND.items():
        q[c] = per_class // sources[target]
    present_autre = [c for c in AUTRE_CLASSES if by_class.get(c)]
    for c in present_autre:
        q[c] = max(1, autre_total // len(present_autre))
    return q


def run(root, annotations, detect, out, per_class=600, autre_total=900, require_agree=False,
        seed=0):
    by_class, unknown = collect_files(root)
    ann = load_annotations(annotations)
    q = quotas(by_class, per_class, autre_total)
    rng = random.Random(seed)
    stats = {}
    rows = []
    for c in sorted(by_class):
        files = by_class[c][:]
        rng.shuffle(files)
        label = TO_COMMAND.get(c, AUTRE)
        st = Counter()
        for path in files:
            if st["kept"] >= q[c]:
                break
            st["seen"] += 1
            entry = ann.get(path.stem)
            hands = detect(path)
            if not hands:
                st["no_hand"] += 1
                continue
            hand = pick_hand(hands, entry, c)
            if hand is None:
                st["no_box_match"] += 1
                continue
            agree = (c not in GOOGLE_EXPECTED) or hand["google"] == GOOGLE_EXPECTED[c]
            st["google_agrees"] += int(agree)
            if require_agree and not agree:
                st["rejected_disagree"] += 1
                continue
            feats = landmarks_to_features(hand["landmarks"], hand["handedness"])
            if feats is None:
                st["bad_hand"] += 1
                continue
            session = "u_" + str(entry["user_id"])[:8] if entry and "user_id" in entry else "u_unknown"
            rows.append([session, label] + feats.tolist())
            st["kept"] += 1
        stats[c] = dict(st)
        print(f"{c:15s} -> {CLASSES[label]:8s} {dict(st)}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["session", "label"] + [f"f{i}" for i in range(N_FEATURES)])
        w.writerows(rows)
    per_label = Counter(r[1] for r in rows)
    sessions = len({r[0] for r in rows})
    print("\nrows per class:", {CLASSES[k]: per_label.get(k, 0) for k in range(len(CLASSES))})
    print(f"{len(rows)} rows from {sessions} subjects -> {out}")
    if sessions <= 1:
        print("WARNING: no subject ids (give --annotations): the honest person-level split is not possible.")
    if unknown:
        print("ignored classes (not used):", dict(unknown))
    return stats, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="folder with the HaGRID images")
    ap.add_argument("--annotations", type=Path, default=None, help="folder with <class>.json files")
    ap.add_argument("--task", type=Path, default=Path("gesture_recognizer.task"))
    ap.add_argument("--out", type=Path, default=Path("data/hagrid_landmarks.csv"))
    ap.add_argument("--per-class", type=int, default=600, help="rows per command class")
    ap.add_argument("--autre-total", type=int, default=900, help="rows for AUTRE in total")
    ap.add_argument("--require-agree", action="store_true",
                    help="keep a command image only if Google's own gesture label agrees with HaGRID's")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    stats, n = run(a.root, a.annotations, make_mediapipe_detector(a.task), a.out,
                   a.per_class, a.autre_total, a.require_agree, a.seed)
    rep = a.out.with_suffix(".report.json")
    rep.write_text(json.dumps(dict(per_hagrid_class=stats, rows=n), indent=2))
    print("report:", rep)


if __name__ == "__main__":
    main()
