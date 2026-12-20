"""Turn 3D hand joints into per-frame model inputs.

Per frame (D = 140):
- hand shape: each hand's 20 joints relative to its own wrist (2 x 20 x 3 = 120)
- wrist position relative to the recording's mean wrist position (2 x 3 = 6)
- wrist velocity, frame to frame (2 x 3 = 6)
- vector and distance between the two wrists (3 + 1 = 4)
- flags per hand: position known, position interpolated (2 x 2 = 4)

Unknown values (masked, low-confidence hands) become 0, and the "known"
flags tell the model which zeros are real. Coordinates are in mm and
divided by 100, so values are roughly in the range -10..10.
"""
from __future__ import annotations

import numpy as np

SCALE = 100.0
N_FEATURES = 140


def pose_features(joints: np.ndarray, filled: np.ndarray) -> np.ndarray:
    """joints (T, 2, 21, 3) with NaN for unknown; filled (T, 2) -> (T, 140)."""
    j = joints.astype(np.float32) / SCALE
    known = ~np.isnan(j).any(axis=(2, 3))                       # (T, 2)
    wrist = j[:, :, 0]                                           # (T, 2, 3)
    shape = (j[:, :, 1:] - wrist[:, :, None]).reshape(len(j), -1)  # (T, 120)

    center = np.nanmean(wrist.reshape(-1, 3), axis=0) if known.any() else np.zeros(3)
    pos = (wrist - center).reshape(len(j), -1)                   # (T, 6)
    vel = np.diff(wrist, axis=0, prepend=wrist[:1]).reshape(len(j), -1)  # (T, 6)
    between = wrist[:, 1] - wrist[:, 0]                          # (T, 3)
    dist = np.linalg.norm(between, axis=1, keepdims=True)        # (T, 1)

    feats = np.concatenate([shape, pos, vel, between, dist,
                            known.astype(np.float32), filled.astype(np.float32)], axis=1)
    return np.nan_to_num(feats, nan=0.0).astype(np.float32)
