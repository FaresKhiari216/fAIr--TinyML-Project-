"""Landmarks -> int8 feature vector.

This single function is used by data collection, training AND the live bridge,
so the model always sees exactly the same preprocessing.

Input : the 21 MediaPipe hand landmarks of ONE hand (image coordinates 0..1).
Output: 40 int8 values = (x, y) of landmarks 1..20, relative to the wrist,
        divided by the palm size, clipped to +-CLIP and scaled to int8.

Why these choices (to explain in the report):
- relative to the wrist + divided by palm size  -> independent of where the hand
  is in the image and how far it is from the camera;
- no rotation normalisation -> hand orientation carries meaning (thumb up vs
  thumb down vs index pointing up);
- z is dropped -> noisy, and the gestures are readable in 2D;
- left hands are mirrored -> one model for both hands;
- int8 -> 40 bytes per frame on the serial link, and exactly what the Arduino
  model consumes (no float conversion needed on the board).
"""

import numpy as np

CLASSES = ("AVANCER", "RECULER", "GAUCHE", "DROITE", "STOP", "AUTRE")
N_FEATURES = 40
CLIP = 2.5          # palm-size units; fingertips stay below ~2.2
WRIST, MIDDLE_MCP = 0, 9


def landmarks_to_features(landmarks, handedness="Right"):
    """Return an int8 array of shape (40,), or None if the hand is degenerate."""
    pts = np.array([[p.x, p.y] for p in landmarks], dtype=np.float32)
    if pts.shape != (21, 2):
        return None
    rel = pts - pts[WRIST]
    if handedness == "Left":
        rel[:, 0] = -rel[:, 0]
    palm = float(np.hypot(*rel[MIDDLE_MCP]))
    if palm < 1e-4:
        return None
    rel = np.clip(rel[1:] / palm, -CLIP, CLIP)
    return np.rint(rel / CLIP * 127.0).astype(np.int8).reshape(-1)
