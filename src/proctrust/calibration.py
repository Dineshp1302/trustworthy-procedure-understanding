"""Is the model's confidence trustworthy, and can it abstain when unsure?

- ECE (expected calibration error): group predictions by confidence and
  compare average confidence with actual accuracy in each group. 0 = honest.
- Temperature scaling: divide logits by one number T fitted on validation.
  T > 1 softens over-confident predictions; the predicted class never changes.
- Risk-coverage: answer only on the most confident fraction of frames
  ("coverage") and measure accuracy on those. AURC summarises the curve
  (area under the risk = 1 - accuracy curve; lower is better).
"""
from __future__ import annotations

import numpy as np


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> tuple[float, dict]:
    """Expected calibration error, plus per-bin data for a reliability diagram."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    total, err = len(conf), 0.0
    bins = {"conf": [], "acc": [], "count": []}
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        c, a = float(conf[m].mean()), float(correct[m].mean())
        err += m.sum() / total * abs(c - a)
        bins["conf"].append(c)
        bins["acc"].append(a)
        bins["count"].append(int(m.sum()))
    return float(err), bins


def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, labels: np.ndarray, T: float = 1.0) -> float:
    p = softmax(logits, T)[np.arange(len(labels)), labels]
    return float(-np.log(np.maximum(p, 1e-12)).mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray,
                    grid: np.ndarray | None = None) -> float:
    """Temperature minimising validation NLL (grid search, robust and simple)."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 300)) if grid is None else grid
    return float(min(grid, key=lambda T: nll(logits, labels, T)))


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Accuracy when keeping only the most confident fraction of frames.

    Returns (coverage, accuracy, aurc) with coverage from 1/N to 1.
    """
    order = np.argsort(-conf, kind="stable")
    hits = np.cumsum(correct[order])
    n = np.arange(1, len(conf) + 1)
    acc = hits / n
    return n / len(conf), acc, float(np.mean(1 - acc))


def accuracy_at_coverage(conf: np.ndarray, correct: np.ndarray, coverage: float) -> float:
    k = max(1, int(round(coverage * len(conf))))
    order = np.argsort(-conf, kind="stable")
    return float(correct[order[:k]].mean())


def threshold_for_accuracy(conf: np.ndarray, correct: np.ndarray, target: float) -> float:
    """Lowest confidence threshold whose kept frames reach `target` accuracy.

    Chosen on validation, then applied unchanged to test. Returns 1.0 (abstain
    on everything) if the target is never reached.
    """
    order = np.argsort(-conf, kind="stable")
    acc = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    ok = np.flatnonzero(acc >= target)
    return float(conf[order][ok.max()]) if len(ok) else 1.0
