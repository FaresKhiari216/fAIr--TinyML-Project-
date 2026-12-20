"""Test hagrid_to_landmarks.py with a fake hand detector (no MediaPipe, no real images needed)."""
import csv, json, sys, tempfile
from collections import Counter
from pathlib import Path
import numpy as np, cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
import hagrid_to_landmarks as h            # noqa: E402
from features import CLASSES, landmarks_to_features  # noqa: E402


class P:                                    # fake landmark
    def __init__(s, x, y): s.x, s.y = x, y


def fake_hand(cx, cy, google="Thumb_Up", side="Right"):
    pts = [P(cx + 0.01 * (i - 10), cy - 0.02 * (i - 10)) for i in range(21)]
    return dict(landmarks=pts, handedness=side, google=google)


def main():
    tmp = Path(tempfile.mkdtemp())
    root, ann_dir = tmp / "hagrid", tmp / "ann"
    ann_dir.mkdir()
    img = np.zeros((20, 20, 3), np.uint8)
    classes = ["like", "dislike", "peace", "one", "palm", "stop", "fist", "ok", "no_gesture",
               "two_up", "peace_inverted"]
    ann = {}
    for c in classes:
        folder = root / f"train_val_{c}"
        folder.mkdir(parents=True)
        for i in range(40):
            stem = f"{c}-{i}"
            cv2.imwrite(str(folder / f"{stem}.jpg"), img)
            ann[stem] = dict(bboxes=[[0.4, 0.4, 0.2, 0.2]], labels=[c], user_id=f"user{i % 8:02d}xxxx")
    (ann_dir / "all.json").write_text(json.dumps(ann))

    def detect(path):
        # two hands: a decoy far from the box first, the real one inside the box second
        g = {"like": "Thumb_Up", "dislike": "Thumb_Down", "one": "Pointing_Up",
             "palm": "Open_Palm", "stop": "Open_Palm", "peace": "Victory"}.get(h.class_of(path), "Closed_Fist")
        if path.stem.endswith("-0"):
            return []                       # image with no hand
        if path.stem.endswith("-1"):
            g = "None"                      # Google disagrees
        return [fake_hand(0.1, 0.1, "Closed_Fist"), fake_hand(0.5, 0.5, g)]

    out = tmp / "out.csv"
    stats, n = h.run(root, ann_dir, detect, out, per_class=12, autre_total=18)
    rows = list(csv.reader(open(out)))[1:]
    labels = Counter(int(r[1]) for r in rows)
    assert set(labels) == set(range(6)), labels
    assert labels[0] == 12 and labels[1] == 12 and labels[4] == 12, labels   # palm+stop share STOP
    assert labels[5] <= 18 + 3, labels                                         # AUTRE capped
    assert not any(c in stats for c in ("two_up", "peace_inverted")), "confusable classes must be excluded"
    assert stats["like"]["no_hand"] >= 1
    sessions = {r[0] for r in rows}
    assert len(sessions) == 8 and all(s.startswith("u_user") for s in sessions), sessions
    # the right hand (inside the annotated box) was chosen, not the decoy
    expect = landmarks_to_features(fake_hand(0.5, 0.5)["landmarks"], "Right").tolist()
    like_row = next(r for r in rows if int(r[1]) == 0)
    assert [int(v) for v in like_row[2:]] == expect
    # --require-agree drops the image where Google said "None"
    out2 = tmp / "out2.csv"
    st2, _ = h.run(root, ann_dir, detect, out2, per_class=40, autre_total=18, require_agree=True)
    assert st2["like"]["rejected_disagree"] >= 1
    # without annotations: still works, but one unknown subject
    out3 = tmp / "out3.csv"
    h.run(root, None, detect, out3, per_class=6, autre_total=9)
    assert {r[0] for r in list(csv.reader(open(out3)))[1:]} == {"u_unknown"}
    print("test_hagrid: ALL TESTS PASSED")


main()
