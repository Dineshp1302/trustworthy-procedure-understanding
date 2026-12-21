"""Per-segment features for detecting mistakes in an assembly.

Segments come from the mistake annotations (start, end, verb, this, that,
label). Three feature groups, kept separate so we can tell what a deployed
system could compute from what only annotators know:

- duration: log segment length
- observable (hands + step model): hand-motion statistics over the segment,
  and how confident / stable the step-segmentation model is inside it
- annotation context: verb, position in the recording, and whether the same
  pair of parts is handled earlier or later (needs perfect action labels)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from proctrust.features import pose_features

DURATION = ["log_dur"]
OBSERVABLE = [
    "tracked_frac", "wrist_speed_mean", "wrist_speed_max", "wrist_speed_std",
    "hand_dist_mean", "hand_dist_std", "shape_change_mean",
    "model_conf_mean", "model_conf_min", "model_entropy_mean",
    "model_p_verb_mean", "model_agree_frac", "model_switches_per_s",
]
CONTEXT = [
    "verb_attach", "verb_detach", "verb_position", "rel_pos", "pos", "n_in_seq",
    "pair_seen_before", "pair_seen_after", "part_seen_before", "part_seen_after",
]


def context_features(seg: pd.DataFrame) -> pd.DataFrame:
    """Annotation-derived features for one recording's segments (ordered)."""
    seg = seg.sort_values("start").reset_index(drop=True)
    out = pd.DataFrame(index=seg.index)
    for v in ["attach", "detach", "position"]:
        out[f"verb_{v}"] = (seg["verb"] == v).astype(float)
    out["rel_pos"] = seg["rel_pos"].astype(float)
    out["pos"] = seg["pos"].astype(float)
    out["n_in_seq"] = seg["n_in_seq"].astype(float)
    pairs = list(zip(seg["this"], seg["that"]))
    parts = list(seg["this"])
    out["pair_seen_before"] = [sum(p == q for q in pairs[:i]) for i, p in enumerate(pairs)]
    out["pair_seen_after"] = [sum(p == q for q in pairs[i + 1:]) for i, p in enumerate(pairs)]
    out["part_seen_before"] = [sum(p == q for q in parts[:i]) for i, p in enumerate(parts)]
    out["part_seen_after"] = [sum(p == q for q in parts[i + 1:]) for i, p in enumerate(parts)]
    return out


def observable_features(joints: np.ndarray, filled: np.ndarray, valid: np.ndarray,
                        probs: np.ndarray | None, start: int, end: int, stride: int,
                        verb_class: int | None) -> dict[str, float]:
    """Hand-motion and model statistics over frames [start, end) at 30fps.

    probs: step-model class probabilities at the model's stride (T / stride, C).
    verb_class: model class index of the segment's annotated verb, if known.
    """
    nan = float("nan")
    f = {k: nan for k in OBSERVABLE}
    s, e = max(0, start), min(len(joints), end)
    if e - s < 2:
        return f
    j = joints[s:e]
    feats = pose_features(j, filled[s:e])
    wrist = j[:, :, 0] / 100.0                              # dm
    speed = np.linalg.norm(np.diff(wrist, axis=0), axis=-1) * 30   # dm/s per hand
    speed = speed[~np.isnan(speed)]
    dist = feats[:, 135] * 100                              # inter-wrist distance (mm)
    known = ~np.isnan(j).any(axis=(2, 3)).any(axis=1)
    shape = feats[:, :120]
    f["tracked_frac"] = float(valid[s:e].mean())
    if len(speed):
        f["wrist_speed_mean"] = float(speed.mean())
        f["wrist_speed_max"] = float(speed.max())
        f["wrist_speed_std"] = float(speed.std())
    if known.any():
        f["hand_dist_mean"] = float(dist[known].mean())
        f["hand_dist_std"] = float(dist[known].std())
    if known.sum() > 1:
        f["shape_change_mean"] = float(np.abs(np.diff(shape[known], axis=0)).mean())

    if probs is not None:
        ps, pe = s // stride, max(s // stride + 1, -(-e // stride))
        p = probs[ps:min(pe, len(probs))]
        if len(p):
            conf = p.max(axis=1)
            pred = p.argmax(axis=1)
            f["model_conf_mean"] = float(conf.mean())
            f["model_conf_min"] = float(conf.min())
            f["model_entropy_mean"] = float(-(p * np.log(np.maximum(p, 1e-12))).sum(1).mean())
            f["model_switches_per_s"] = float((np.diff(pred) != 0).sum() / ((e - s) / 30))
            if verb_class is not None:
                f["model_p_verb_mean"] = float(p[:, verb_class].mean())
                f["model_agree_frac"] = float((pred == verb_class).mean())
    return f
