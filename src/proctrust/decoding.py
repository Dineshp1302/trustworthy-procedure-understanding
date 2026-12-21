"""Order-aware decoding of frame-wise step probabilities.

Learned from training label sequences (a data-driven stand-in for a protocol):
- which step tends to follow which (segment-to-segment transitions)
- how long each kind of step lasts (mean segment length, in frames)
- which step a recording usually starts with

These define a hidden Markov model: each frame either stays in the current
step (probability set by that step's mean duration) or moves to a new step
(chosen by the learned transitions). Viterbi then finds the single most
likely step sequence given the model's frame probabilities. A weight `lam`
sets how much the structure counts relative to the model (0 = plain argmax).
"""
from __future__ import annotations

import numpy as np

from proctrust.metrics import IGNORE, segments


def segment_stats(label_seqs: list[np.ndarray], n_classes: int, alpha: float = 1.0
                  ) -> dict[str, np.ndarray]:
    """Transition, duration and start statistics from labeled sequences.

    Unlabeled frames (IGNORE) are skipped, so the steps on either side of a
    gap count as consecutive. alpha is add-alpha smoothing, so transitions
    never seen in training stay possible, just unlikely.
    """
    trans = np.full((n_classes, n_classes), alpha, dtype=np.float64)
    np.fill_diagonal(trans, 0.0)
    start = np.full(n_classes, alpha, dtype=np.float64)
    total_len = np.zeros(n_classes)
    count = np.zeros(n_classes)
    for y in label_seqs:
        segs = segments(y)
        if not segs:
            continue
        start[segs[0][0]] += 1
        for lab, s, e in segs:
            total_len[lab] += e - s
            count[lab] += 1
        merged = [segs[0][0]]
        for lab, _, _ in segs[1:]:
            if lab != merged[-1]:          # a gap can split one step into two runs
                merged.append(lab)
        for a, b in zip(merged[:-1], merged[1:]):
            trans[a, b] += 1
    rows = trans.sum(axis=1, keepdims=True)
    # A step never followed by another in training: allow any next step equally.
    uniform = (1 - np.eye(n_classes)) / max(n_classes - 1, 1)
    trans = np.where(rows > 0, trans / np.maximum(rows, 1e-12), uniform)
    overall = total_len.sum() / max(count.sum(), 1)
    mean_len = np.where(count > 0, total_len / np.maximum(count, 1), overall)
    return {"trans": trans, "start": start / start.sum(), "mean_len": mean_len}


def log_transition(stats: dict[str, np.ndarray]) -> np.ndarray:
    """Frame-level log transition matrix: stay with p = 1 - 1/mean_len, else switch."""
    stay = 1.0 - 1.0 / np.maximum(stats["mean_len"], 1.5)
    A = (1.0 - stay)[:, None] * stats["trans"]
    A[np.diag_indices_from(A)] = stay
    return np.log(np.maximum(A, 1e-12))


def viterbi(log_emis: np.ndarray, log_A: np.ndarray, log_start: np.ndarray) -> np.ndarray:
    """Most likely class path. log_emis (T, C), log_A (C, C), log_start (C,)."""
    T, C = log_emis.shape
    score = log_start + log_emis[0]
    back = np.zeros((T, C), dtype=np.int32)
    for t in range(1, T):
        cand = score[:, None] + log_A            # (from, to)
        back[t] = cand.argmax(axis=0)
        score = cand[back[t], np.arange(C)] + log_emis[t]
    path = np.empty(T, dtype=np.int64)
    path[-1] = int(score.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def decode(probs: np.ndarray, stats: dict[str, np.ndarray], lam: float) -> np.ndarray:
    """Order-aware prediction from frame probabilities (T, C). lam=0 gives argmax."""
    if lam == 0:
        return probs.argmax(axis=1)
    log_emis = np.log(np.maximum(probs, 1e-9))
    return viterbi(log_emis, lam * log_transition(stats), lam * np.log(stats["start"]))


__all__ = ["segment_stats", "log_transition", "viterbi", "decode", "IGNORE"]
