"""Turn raw poses + labels into one compact training file per recording.

For every recording with a pose file:
- poses are resampled to the 30fps label timeline (label frame f = pose frame 2f)
- hands with tracking confidence below a threshold are masked, because their
  positions are guesses (measured: ~50-68 mm wrist jumps per frame vs 2-3 mm)
- short masked gaps are filled by linear interpolation; longer gaps stay
  masked, and a `valid` flag records which values are real
- every frame gets a step label (coarse action id, -1 = no step) and a
  mistake label (-1 unlabeled, 0 correct, 1 mistake, 2 correction)

Recordings are always matched by their full name (including timestamp),
never by toy ID: participant 9024 recorded toys b08b and c09b twice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from proctrust.data.poses import to_label_rate

MISTAKE_CODES = {"correct": 0, "mistake": 1, "correction": 2}


def mask_low_confidence(joints: np.ndarray, conf: np.ndarray, thr: float
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Set low-confidence hands to NaN. Returns (joints, valid[T, hands])."""
    valid = (conf >= thr) & ~np.isnan(joints).any(axis=(2, 3))
    out = joints.copy()
    out[~valid] = np.nan
    return out, valid


def interpolate_gaps(joints: np.ndarray, valid: np.ndarray, max_gap: int
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Linearly fill invalid runs of at most max_gap frames between valid frames.

    Gaps at the start or end of a recording, and gaps longer than max_gap,
    are left as NaN. Returns (joints, filled[T, hands]) where filled marks
    frames whose values came from interpolation.
    """
    out = joints.copy()
    filled = np.zeros_like(valid)
    T = len(valid)
    for h in range(valid.shape[1]):
        v = valid[:, h]
        t = 0
        while t < T:
            if v[t]:
                t += 1
                continue
            s = t
            while t < T and not v[t]:
                t += 1
            e = t  # gap is [s, e)
            if s == 0 or e == T or (e - s) > max_gap:
                continue
            a, b = out[s - 1, h], out[e, h]
            w = (np.arange(1, e - s + 1) / (e - s + 1))[:, None, None]
            out[s:e, h] = a + w * (b - a)
            filled[s:e, h] = True
    return out, filled


def frame_labels(n_frames: int, starts, ends, values, fill: int = -1) -> np.ndarray:
    """Paint segment values onto a per-frame array. Segments are [start, end)."""
    lab = np.full(n_frames, fill, dtype=np.int16)
    for s, e, v in zip(starts, ends, values):
        s, e = max(0, int(s)), min(n_frames, int(e))
        if e > s:
            lab[s:e] = v
    return lab


def build_recording(poses: dict[str, np.ndarray], coarse: pd.DataFrame | None,
                    mistakes: pd.DataFrame | None, thr: float = 0.5,
                    max_gap: int = 15) -> dict[str, np.ndarray]:
    """Assemble one recording's arrays on the 30fps label timeline.

    coarse: this recording's coarse segments (columns start, end, action_id, kind)
    mistakes: this recording's mistake segments (columns start, end, label)
    max_gap: longest gap to interpolate, in 30fps frames (15 = 0.5 s)
    """
    lr = to_label_rate(poses)
    n = len(lr["label_frame"])
    joints, valid = mask_low_confidence(lr["joints"], lr["conf"], thr)
    joints, filled = interpolate_gaps(joints, valid, max_gap)

    step = np.full(n, -1, dtype=np.int16)
    phase = np.zeros(n, dtype=np.int8)  # 0 none, 1 disassembly, 2 assembly
    if coarse is not None and len(coarse):
        step = frame_labels(n, coarse["start"], coarse["end"],
                            coarse["action_id"].fillna(-1).astype(int))
        for kind, code in [("disassembly", 1), ("assembly", 2)]:
            k = coarse[coarse["kind"] == kind]
            phase = np.maximum(phase, frame_labels(
                n, k["start"], k["end"], np.full(len(k), code), fill=0).astype(np.int8))

    mistake = np.full(n, -1, dtype=np.int8)
    if mistakes is not None and len(mistakes):
        mistake = frame_labels(n, mistakes["start"], mistakes["end"],
                               mistakes["label"].map(MISTAKE_CODES)).astype(np.int8)

    last_label = max([int(d["end"].max()) for d in (coarse, mistakes)
                      if d is not None and len(d)], default=0)
    return {
        "joints": joints.astype(np.float32),     # (T, 2, 21, 3), NaN = unknown
        "conf": lr["conf"].astype(np.float16),   # (T, 2)
        "valid": valid,                          # (T, 2) tracked above threshold
        "filled": filled,                        # (T, 2) interpolated
        "step": step,                            # (T,) coarse action id or -1
        "phase": phase,                          # (T,) 0/1/2
        "mistake": mistake,                      # (T,) -1/0/1/2
        "labels_past_end": np.int32(max(0, last_label - n)),
    }
