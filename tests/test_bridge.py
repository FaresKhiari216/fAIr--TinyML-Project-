"""The laptop packet builder must produce exactly the frames the Arduino test replays, and the
reply parser must read what the sketch prints.   python tests/test_bridge.py"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "training"))
from features import landmarks_to_features  # noqa: E402
from gesture_bridge import build_packet, parse_reply  # noqa: E402
from test_pipeline import build_frame  # noqa: E402


class P:
    def __init__(self, x, y):
        self.x, self.y = x, y


def main():
    rng = np.random.default_rng(0)
    feats = rng.integers(-127, 128, 40).astype(np.int8)
    assert build_packet(7, feats).hex() == build_frame(7, feats)
    assert len(build_packet(300, feats)) == 43 and build_packet(300, feats)[1] == 300 % 256
    assert parse_reply("P,7,3,92,4100,3") == dict(seq=7, cls=3, conf=0.92, infer_us=4100, applied=3)
    assert parse_reply("W,LINK_LOST") is None and parse_reply("P,1,2") is None

    # a flat open hand, wrist at the bottom: finger tips must land inside the int8 range
    hand = [P(0.5, 0.9)] + [P(0.5 + 0.02 * (i % 4 - 1.5), 0.9 - 0.04 * (i // 4 + 1) - 0.02 * (i % 4)) for i in range(20)]
    f = landmarks_to_features(hand)
    assert f.shape == (40,) and f.dtype == np.int8
    # same hand shifted and scaled in the image -> same features (position/distance invariance)
    moved = [P(0.2 + 0.5 * p.x, 0.1 + 0.5 * p.y) for p in hand]
    assert np.abs(landmarks_to_features(moved).astype(int) - f.astype(int)).max() <= 1
    # left hand is mirrored: mirrored hand gives identical features
    mirrored = [P(1 - p.x, p.y) for p in hand]
    assert np.abs(landmarks_to_features(mirrored, "Left").astype(int) - f.astype(int)).max() <= 1
    print("bridge + features tests passed")


if __name__ == "__main__":
    main()
