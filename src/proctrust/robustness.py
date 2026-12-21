"""Controlled corruption of hand-pose recordings, for robustness tests.

Starts from what the tracker actually observed (valid frames only; earlier
interpolation is undone), then applies:
- occlusion: one hand disappears for bursts of 0.1-2 s (3-60 frames at 30fps),
  a mix of short dropouts (fillable) and long ones (not fillable)
  until a target fraction of that hand's frames is hidden
- jitter: Gaussian noise (mm) added to every visible joint
and re-runs the same gap filling as the training pipeline.
"""
from __future__ import annotations

import numpy as np

from proctrust.data.dataset import interpolate_gaps


def observed(joints: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Joints with every not-really-tracked frame set to NaN (undo interpolation)."""
    out = joints.copy()
    out[~valid] = np.nan
    return out


def occlude(valid: np.ndarray, frac: float, rng: np.random.Generator,
            burst: tuple[int, int] = (3, 60)) -> np.ndarray:
    """Hide each hand in random bursts until about `frac` of its frames are hidden."""
    v = valid.copy()
    T = len(v)
    if frac <= 0 or T == 0:
        return v
    for h in range(v.shape[1]):
        hidden = np.zeros(T, dtype=bool)
        target = int(frac * T)
        tries = 0
        while hidden.sum() < target and tries < 10_000:
            length = int(rng.integers(burst[0], burst[1] + 1))
            start = int(rng.integers(0, max(T - length, 1)))
            hidden[start:start + length] = True
            tries += 1
        v[hidden, h] = False
    return v


def corrupt(joints: np.ndarray, valid: np.ndarray, rng: np.random.Generator,
            occlusion: float = 0.0, jitter_mm: float = 0.0, max_gap: int = 15
            ) -> tuple[np.ndarray, np.ndarray]:
    """Return (joints, filled) after corruption and gap filling (max_gap 0 = no filling)."""
    v = occlude(valid, occlusion, rng)
    j = observed(joints, v)
    if jitter_mm > 0:
        j = j + rng.normal(0.0, jitter_mm, size=j.shape).astype(np.float32)
    if max_gap > 0:
        return interpolate_gaps(j, v, max_gap)
    return j, np.zeros_like(v)
