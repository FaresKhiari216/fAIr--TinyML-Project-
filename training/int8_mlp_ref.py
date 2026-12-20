"""Bit-exact Python twin of the Arduino inference (firmware/.../tinyml_mlp.h).

Same integer maths, same float32 scale factors, same rounding. The tests check
that the C++ code and this file give the same logits, so a result measured here
is a result you can expect on the board.
"""

import numpy as np


class Int8MLP:
    def __init__(self, npz_path):
        d = np.load(npz_path)
        self.w1 = d["w1"].astype(np.int32)            # (H, 40)
        self.b1 = d["b1"].astype(np.float32)          # (H,)
        self.w2 = d["w2"].astype(np.int32)            # (6, H)
        self.b2 = d["b2"].astype(np.float32)          # (6,)
        self.scale1 = np.float32(d["scale1"])
        self.h_inv_scale = np.float32(d["h_inv_scale"])
        self.scale2 = np.float32(d["scale2"])

    def logits(self, xq):
        xq = np.atleast_2d(xq).astype(np.int32)
        acc1 = xq @ self.w1.T
        v = acc1.astype(np.float32) * self.scale1 + self.b1
        v = np.maximum(v, np.float32(0))
        q = np.floor(v * self.h_inv_scale + np.float32(0.5)).astype(np.int32)
        q = np.clip(q, 0, 127)
        acc2 = q @ self.w2.T
        return acc2.astype(np.float32) * self.scale2 + self.b2

    def predict(self, xq):
        """Return (class index, softmax confidence) arrays."""
        lg = self.logits(xq).astype(np.float64)
        e = np.exp(lg - lg.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        cls = p.argmax(axis=1)
        return cls, p[np.arange(len(cls)), cls]
