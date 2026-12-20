"""Temporal action segmentation metrics (as used by MS-TCN and Assembly101).

- frame accuracy: fraction of labeled frames with the right class
- edit score: how similar the ORDER of predicted steps is to the true order
  (penalises over-segmentation, i.e. flickering between classes)
- F1@k: a predicted segment counts as correct if it has the right class and
  overlaps a true segment by at least k% (IoU); k = 10, 25, 50

Frames with label -1 (no step annotated) are ignored everywhere.
"""
from __future__ import annotations

import numpy as np

IGNORE = -1


def segments(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """(label, start, end) for each run of equal labels, skipping IGNORE runs."""
    labels = np.asarray(labels)
    if len(labels) == 0:
        return []
    change = np.flatnonzero(np.diff(labels)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(labels)]])
    return [(int(labels[s]), int(s), int(e)) for s, e in zip(starts, ends)
            if labels[s] != IGNORE]


def _levenshtein(a: list[int], b: list[int]) -> int:
    d = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int32)
    d[:, 0] = np.arange(len(a) + 1)
    d[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return int(d[-1, -1])


def edit_score(pred: np.ndarray, gt: np.ndarray) -> float:
    p = [s[0] for s in segments(pred)]
    g = [s[0] for s in segments(gt)]
    if not p and not g:
        return 100.0
    return (1 - _levenshtein(p, g) / max(len(p), len(g))) * 100


def f1_counts(pred: np.ndarray, gt: np.ndarray, overlap: float) -> tuple[int, int, int]:
    """True positives, false positives, false negatives at an IoU threshold."""
    ps, gs = segments(pred), segments(gt)
    used = np.zeros(len(gs), dtype=bool)
    tp = fp = 0
    for lab, s, e in ps:
        best, best_j = 0.0, -1
        for j, (gl, gs_, ge) in enumerate(gs):
            if gl != lab:
                continue
            inter = max(0, min(e, ge) - max(s, gs_))
            union = max(e, ge) - min(s, gs_)
            iou = inter / union if union else 0.0
            if iou > best:
                best, best_j = iou, j
        if best >= overlap and not used[best_j]:
            tp += 1
            used[best_j] = True
        else:
            fp += 1
    return tp, fp, int((~used).sum())


def evaluate(pairs: list[tuple[np.ndarray, np.ndarray]],
             overlaps: tuple[float, ...] = (0.10, 0.25, 0.50)) -> dict[str, float]:
    """Score a list of (pred, gt) sequences. Predictions on unlabeled frames are ignored."""
    correct = total = 0
    edits = []
    counts = {k: np.zeros(3) for k in overlaps}
    for pred, gt in pairs:
        pred = np.where(gt == IGNORE, IGNORE, pred)
        m = gt != IGNORE
        correct += int((pred[m] == gt[m]).sum())
        total += int(m.sum())
        edits.append(edit_score(pred, gt))
        for k in overlaps:
            counts[k] += f1_counts(pred, gt, k)
    out = {"acc": round(100 * correct / max(total, 1), 2),
           "edit": round(float(np.mean(edits)) if edits else 0.0, 2)}
    for k, (tp, fp, fn) in counts.items():
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        out[f"F1@{int(k * 100)}"] = round(100 * 2 * prec * rec / max(prec + rec, 1e-9), 2)
    return out
