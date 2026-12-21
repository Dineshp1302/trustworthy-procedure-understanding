"""Day 12: precompute everything the demo app shows, into one small JSON file.

For every TEST recording with step labels:
- step timeline: true verbs and the 3-seed ensemble's decoded verbs (5 fps)
- calibrated confidence of each decoded step, and the 85%-accuracy threshold
  (temperature, decoding strength and threshold all chosen on VAL)
- hand-tracking quality per frame
- mistake segments with the "hands + model" classifier's mistake probability
  and flag (classifier from results/mistake_segments.csv, threshold from VAL)

Usage:
    python scripts/export_demo.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robustness import build_model, labels  # noqa: E402

from proctrust.calibration import fit_temperature, softmax, threshold_for_accuracy  # noqa: E402
from proctrust.data.coarse import load_actions  # noqa: E402
from proctrust.data.mistakes import load_mistakes  # noqa: E402
from proctrust.decoding import decode, segment_stats  # noqa: E402
from proctrust.features import pose_features  # noqa: E402
from proctrust.metrics import IGNORE, evaluate  # noqa: E402
from proctrust.mistake_features import DURATION, OBSERVABLE  # noqa: E402


@torch.no_grad()
def ensemble_logits(models, joints, filled, stride, device) -> np.ndarray:
    """Log of the mean probability over seeds (so softmax(·/T) works as usual)."""
    feats = pose_features(joints, filled)[::stride]
    ps = []
    for model, ckpt in models:
        x = ((feats - ckpt["mu"]) / ckpt["sd"]).astype(np.float32)
        ps.append(torch.softmax(model(torch.from_numpy(x)[None].to(device))[0], -1).cpu().numpy())
    return np.log(np.maximum(np.mean(ps, axis=0), 1e-12))


def runs(arr: np.ndarray) -> list[list[int]]:
    """[[value, start, end], ...] for runs of equal values (compact timeline)."""
    if len(arr) == 0:
        return []
    change = np.flatnonzero(np.diff(arr)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(arr)]
    return [[int(arr[s]), int(s), int(e)] for s, e in zip(starts, ends)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", default=["seg_verb_gru_s1", "seg_verb_gru_s2", "seg_verb_gru_s3"])
    p.add_argument("--runs", default="runs")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--segments", default="results/mistake_segments.csv")
    p.add_argument("--mistake-dir", default="external/assembly101-mistake-detection/annots")
    p.add_argument("--target-acc", type=float, default=0.85)
    p.add_argument("--out", default="results/demo/demo_data.json")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    models = []
    for name in args.names:
        ckpt = torch.load(Path(args.runs) / f"{name}.pt", map_location=device, weights_only=False)
        models.append((build_model(ckpt, 140).to(device), ckpt))
    cfg = models[0][1]["config"]
    stride = cfg["stride"]
    data_dir = Path(args.data)
    acts = load_actions(cfg["actions"])
    verb_name = dict(zip(acts["verb_id"], acts["verb_cls"]))
    classes = list(models[0][1]["classes"])
    raw_to_target = dict(zip(acts["action_id"], acts["verb_id"]))
    to_class = {int(r): classes.index(t) for r, t in raw_to_target.items() if t in classes}

    index = pd.read_csv(data_dir / "index.csv")
    usable = index[index["has_coarse"] & (index["labels_past_end"] <= cfg["max_past_end"])]
    load = lambda s: np.load(data_dir / f"{s}.npz")  # noqa: E731
    stats = segment_stats([labels(load(s)["step"], stride, to_class)
                           for s in usable.loc[usable["split"] == "train", "seq"]], len(classes))

    # Validation: decoding strength, temperature and abstention threshold for the ensemble.
    val = [(ensemble_logits(models, load(s)["joints"], load(s)["filled"], stride, device),
            labels(load(s)["step"], stride, to_class))
           for s in usable.loc[usable["split"] == "val", "seq"]]
    best_lam, best = 0.0, -1.0
    for lam in [0, 0.25, 0.5, 1, 2]:
        r = evaluate([(decode(softmax(lg), stats, lam), y) for lg, y in val])
        sc = (r["F1@25"] + r["edit"] + r["acc"]) / 3
        if sc > best:
            best, best_lam = sc, lam
    flat_lg = np.concatenate([lg[y != IGNORE] for lg, y in val])
    flat_y = np.concatenate([y[y != IGNORE] for _, y in val])
    T = fit_temperature(flat_lg, flat_y)
    v_conf, v_ok = [], []
    for lg, y in val:
        pred = decode(softmax(lg), stats, best_lam)
        m = y != IGNORE
        v_conf.append(softmax(lg, T)[np.arange(len(pred)), pred][m])
        v_ok.append((pred[m] == y[m]).astype(float))
    thr = threshold_for_accuracy(np.concatenate(v_conf), np.concatenate(v_ok), args.target_acc)
    print(f"ensemble: decoding strength {best_lam}, temperature {T:.2f}, threshold {thr:.3f}")

    # Mistake classifier ("hands + model": observable only), threshold from val F1.
    seg = pd.read_csv(args.segments)
    parts = load_mistakes(args.mistake_dir)[0][["seq", "start", "end", "this", "that"]]
    seg = seg.drop(columns=[c for c in ["this", "that"] if c in seg]).merge(
        parts.drop_duplicates(["seq", "start", "end"]), on=["seq", "start", "end"], how="left")
    cols = DURATION + OBSERVABLE
    lab = seg[seg["label"].isin(["correct", "mistake"])]
    tr, va = lab[lab["split"] == "train"], lab[lab["split"] == "val"]
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         l2_regularization=1.0, class_weight="balanced",
                                         random_state=0).fit(tr[cols], tr["label"] == "mistake")
    prec, rec, th = precision_recall_curve(va["label"] == "mistake", clf.predict_proba(va[cols])[:, 1])
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    m_thr = float(th[np.argmax(f1[:-1])])

    recordings = []
    for seq in usable.loc[usable["split"] == "test", "seq"]:
        z = load(seq)
        lg = ensemble_logits(models, z["joints"], z["filled"], stride, device)
        y = labels(z["step"], stride, to_class)
        pred = decode(softmax(lg), stats, best_lam)
        conf = softmax(lg, T)[np.arange(len(pred)), pred]
        tracked = z["valid"][::stride].mean(axis=1)[: len(pred)]
        r = evaluate([(pred, y)])
        m = y != IGNORE
        kept = m & (conf >= thr)
        s = seg[seg["seq"] == seq].sort_values("start")
        s_prob = clf.predict_proba(s[cols])[:, 1] if len(s) else np.array([])
        recordings.append({
            "seq": seq, "short": seq.split("_both_")[1].split("_")[0],
            "toy": str(index.loc[index["seq"] == seq, "toy"].iloc[0]),
            "fps": 30 / stride, "n": int(len(pred)),
            "acc": r["acc"], "F1@25": r["F1@25"], "edit": r["edit"],
            "answered_pct": round(100 * kept.sum() / max(m.sum(), 1), 1),
            "answered_acc": round(100 * float((pred[kept] == y[kept]).mean()), 1) if kept.any() else None,
            "gt": runs(y), "pred": runs(pred),
            "conf": np.round(conf, 3).tolist(), "tracked": np.round(tracked, 2).tolist(),
            "segments": [{"start_s": round(a / 30, 1), "end_s": round(b / 30, 1), "verb": v,
                          "this": str(t), "that": str(u), "label": l, "type": mt,
                          "p_mistake": round(float(pp), 3), "flagged": bool(pp >= m_thr)}
                         for a, b, v, t, u, l, mt, pp in zip(
                             s["start"], s["end"], s["verb"],
                             s["this"].fillna(""), s["that"].fillna(""),
                             s["label"], s["mistake_type"], s_prob)],
        })
    out = {"verbs": [verb_name[c] for c in classes], "threshold": thr, "temperature": T,
           "decoding_strength": best_lam, "mistake_threshold": m_thr,
           "target_acc": args.target_acc, "recordings": recordings}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    size = Path(args.out).stat().st_size / 1e6
    print(f"wrote {len(recordings)} recordings to {args.out} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
