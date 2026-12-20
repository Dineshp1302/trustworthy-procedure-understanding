"""Load Assembly101 3D hand poses (poses@60fps/<recording>.json).

Each file is a JSON list with one entry per video frame at 60fps:
    {"frame_index": int, "timestamp": float (seconds),
     "landmarks": {"0": [[x, y, z] * 21], "1": [[x, y, z] * 21]},
     "tracking_confidence": {"0": float, "1": float}}

Findings from recording 9011-b06b (14,242 frames):
- Both hands have coordinates in every frame, even when tracking confidence
  is 0.0, so confidence (not presence) says whether a hand is really seen.
- Label files use 30fps frame numbers: label frame f == pose frame 2f.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

N_HANDS, N_JOINTS = 2, 21
POSE_FPS, LABEL_FPS = 60, 30
HAND_KEYS = ("0", "1")


def load_pose_json(path: str | Path) -> dict[str, np.ndarray]:
    """Read one recording into arrays.

    Returns
        frame_index (T,), timestamp (T,),
        joints (T, 2, 21, 3) float32, NaN where a hand has no landmarks,
        conf (T, 2) float32, 0.0 where confidence is missing.
    """
    frames = json.loads(Path(path).read_text())
    T = len(frames)
    joints = np.full((T, N_HANDS, N_JOINTS, 3), np.nan, dtype=np.float32)
    conf = np.zeros((T, N_HANDS), dtype=np.float32)
    frame_index = np.empty(T, dtype=np.int64)
    timestamp = np.empty(T, dtype=np.float64)

    for t, fr in enumerate(frames):
        frame_index[t] = fr["frame_index"]
        timestamp[t] = fr["timestamp"]
        lm = fr.get("landmarks", {})
        tc = fr.get("tracking_confidence", {})
        for h, key in enumerate(HAND_KEYS):
            if key in lm and len(lm[key]) == N_JOINTS:
                joints[t, h] = lm[key]
            if key in tc and tc[key] is not None:
                conf[t, h] = tc[key]

    order = np.argsort(frame_index)  # make sure frames are in order
    return {"frame_index": frame_index[order], "timestamp": timestamp[order],
            "joints": joints[order], "conf": conf[order]}


def to_label_rate(poses: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Resample 60fps poses onto the 30fps label frame grid.

    Label frame f takes pose frame 2f. Label frames past the end of the pose
    file are not created; callers must clip label segments to n_frames.
    """
    step = POSE_FPS // LABEL_FPS
    keep = poses["frame_index"] % step == 0
    out = {k: v[keep] for k, v in poses.items()}
    out["label_frame"] = out["frame_index"] // step
    return out


def low_conf_runs(conf_1d: np.ndarray, thr: float) -> list[tuple[int, int]]:
    """(start, end) index pairs of consecutive frames with conf < thr."""
    low = np.concatenate([[False], conf_1d < thr, [False]])
    edges = np.flatnonzero(np.diff(low.astype(int)))
    return list(zip(edges[::2], edges[1::2]))


def confidence_summary(conf: np.ndarray, fps: float = POSE_FPS,
                       thr: float = 0.5) -> dict[str, float]:
    """Per-hand tracking quality for one recording."""
    out: dict[str, float] = {"frames": int(len(conf)), "threshold": thr}
    for h in range(conf.shape[1]):
        runs = low_conf_runs(conf[:, h], thr)
        lengths = [e - s for s, e in runs]
        out[f"hand{h}_mean_conf"] = round(float(conf[:, h].mean()), 3)
        out[f"hand{h}_low_frac"] = round(float((conf[:, h] < thr).mean()), 3)
        out[f"hand{h}_dropouts"] = len(runs)
        out[f"hand{h}_longest_dropout_s"] = round(max(lengths, default=0) / fps, 2)
    out["both_low_frac"] = round(float((conf < thr).all(axis=1).mean()), 3)
    return out
