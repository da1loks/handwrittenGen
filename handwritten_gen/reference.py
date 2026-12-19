"""Reference-line format and identity."""

import hashlib

import numpy as np


def read_reference(root, limit):
    ref_text = (root / "ref.txt").read_text(encoding="utf-8-sig").strip()
    points = np.load(root / "ref.npy", allow_pickle=False)
    if (points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 3 or not 2 <= len(points) <= limit
            or not np.isfinite(points).all() or not np.isin(points[:, 2], (0, 1)).all()
            or points[-1, 2] != 1 or np.ptp(points[:, 1].cumsum()) == 0):
        raise ValueError("Invalid reference line in ref.npy")
    if len(ref_text) > 200:
        raise ValueError("Reference text is longer than 200 characters")
    return points, ref_text


def reference_hash(root, text):
    return hashlib.sha256((root / "ref.npy").read_bytes() + text.encode()).hexdigest()
