"""Day 11: detect mistake segments in assemblies (held-out toys).

Segments and labels come from the mistake annotations; corrections are set
aside. A gradient-boosted classifier is trained on TRAIN toys for each
feature group, its decision threshold is chosen on VAL (best F1), and it is
scored on TEST: AUROC, AUPRC (vs the base rate), precision / recall / F1 and
recall per mistake type. Repeated with 3 classifier seeds.

Usage:
    python scripts/mistake_detection.py --names seg_verb_gru_s1 seg_verb_gru_s2 seg_verb_gru_s3
    python scripts/mistake_detection.py --reuse      # skip feature building
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robustness import build_model  # noqa: E402

from proctrust.data.coarse import load_actions  # noqa: E402
from proctrust.data.mistakes import load_mistakes  # noqa: E402
from proctrust.features import pose_features  # noqa: E402
from proctrust.mistake_features import (CONTEXT, DURATION, OBSERVABLE,  # noqa: E402
                                        context_features, observable_features)

GROUPS = {
    "duration only": DURATION,
    "hands + model": DURATION + OBSERVABLE,
    "context, past only": DURATION + ["verb_attach", "verb_detach", "verb_position",
                                      "pos", "pair_seen_before", "part_seen_before"],
    "hands + past context": DURATION + OBSERVABLE + ["verb_attach", "verb_detach",
                                      "verb_position", "pos", "pair_seen_before", "part_seen_before"],
    "annotation context": DURATION + CONTEXT,
    "all": DURATION + OBSERVABLE + CONTEXT,
}
TYPES = ["unnecessary", "wrong_order", "wrong_position", "consequential"]


@torch.no_grad()
def ensemble_probs(models, joints, filled, stride, device) -> np.ndarray:
    feats = pose_features(joints, filled)[::stride]
    ps = []
    for model, ckpt in models:
        x = ((feats - ckpt["mu"]) / ckpt["sd"]).astype(np.float32)
        lg = model(torch.from_numpy(x)[None].to(device))[0]
        ps.append(torch.softmax(lg, -1).cpu().numpy())
    return np.mean(ps, axis=0)


def build_table(args, device) -> pd.DataFrame:
    data_dir = Path(args.data)
    index = pd.read_csv(data_dir / "index.csv")
    index = index[index["labels_past_end"] <= args.max_past_end]
    mistakes, _ = load_mistakes(args.mistake_dir)

    models = []
    for name in args.names:
        ckpt = torch.load(Path(args.runs) / f"{name}.pt", map_location=device, weights_only=False)
        models.append((build_model(ckpt, 140).to(device), ckpt))
    cfg = models[0][1]["config"]
    stride = cfg["stride"]
    acts = load_actions(cfg["actions"])
    verb_name = dict(zip(acts["verb_id"], acts["verb_cls"]))
    classes = list(models[0][1]["classes"])
    verb_to_class = {verb_name[v]: i for i, v in enumerate(classes) if v in verb_name}

    rows = []
    for k, (seq, split) in enumerate(zip(index["seq"], index["split"])):
        seg = mistakes[mistakes["seq"] == seq].sort_values("start").reset_index(drop=True)
        if seg.empty:
            continue
        z = np.load(data_dir / f"{seq}.npz")
        probs = ensemble_probs(models, z["joints"], z["filled"], stride, device)
        ctx = context_features(seg)
        for i, r in seg.iterrows():
            obs = observable_features(z["joints"], z["filled"], z["valid"], probs,
                                      int(r["start"]), int(r["end"]), stride,
                                      verb_to_class.get(r["verb"]))
            rows.append({"seq": seq, "split": split, "toy": r["toy"], "start": r["start"],
                         "end": r["end"], "verb": r["verb"], "label": r["label"],
                         "mistake_type": r["mistake_type"],
                         "log_dur": float(np.log(max(r["dur_s"], 1 / 30))),
                         **obs, **ctx.loc[i].to_dict()})
        if (k + 1) % 25 == 0:
            print(f"features: {k + 1}/{len(index)} recordings")
    return pd.DataFrame(rows)


def evaluate_group(df: pd.DataFrame, cols: list[str], seed: int) -> dict:
    data = df[df["label"].isin(["correct", "mistake"])]
    sets = {s: data[data["split"] == s] for s in ["train", "val", "test"]}
    y = {s: (d["label"] == "mistake").astype(int).to_numpy() for s, d in sets.items()}
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         l2_regularization=1.0, class_weight="balanced",
                                         random_state=seed)
    clf.fit(sets["train"][cols], y["train"])
    p = {s: clf.predict_proba(sets[s][cols])[:, 1] for s in ["val", "test"]}

    prec, rec, thr = precision_recall_curve(y["val"], p["val"])
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    t = thr[np.argmax(f1[:-1])] if len(thr) else 0.5
    pred = p["test"] >= t
    yt = y["test"]
    tp, fp, fn = int((pred & (yt == 1)).sum()), int((pred & (yt == 0)).sum()), int((~pred & (yt == 1)).sum())
    out = {"AUROC": 100 * roc_auc_score(yt, p["test"]),
           "AUPRC": 100 * average_precision_score(yt, p["test"]),
           "base_rate": 100 * yt.mean(),
           "precision": 100 * tp / max(tp + fp, 1), "recall": 100 * tp / max(tp + fn, 1)}
    out["F1"] = 2 * out["precision"] * out["recall"] / max(out["precision"] + out["recall"], 1e-9)
    mt = sets["test"]["mistake_type"].to_numpy()
    for typ in TYPES:
        m = mt == typ
        out[f"recall_{typ}"] = 100 * pred[m].mean() if m.any() else float("nan")
    out["_curve"] = precision_recall_curve(yt, p["test"])[:2]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", default=["seg_verb_gru_s1", "seg_verb_gru_s2", "seg_verb_gru_s3"])
    p.add_argument("--runs", default="runs")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--mistake-dir", default="external/assembly101-mistake-detection/annots")
    p.add_argument("--max-past-end", type=int, default=90)
    p.add_argument("--reuse", action="store_true", help="reuse results/mistake_segments.csv")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    table_path = out / "mistake_segments.csv"

    df = pd.read_csv(table_path) if args.reuse and table_path.exists() else build_table(args, device)
    df.to_csv(table_path, index=False)
    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    print("segments per split:\n", counts.to_string(), "\n")

    rows, curves = [], {}
    for group, cols in GROUPS.items():
        for seed in range(3):
            r = evaluate_group(df, cols, seed)
            curve = r.pop("_curve")
            if seed == 0:
                curves[group] = curve
            rows.append({"group": group, "seed": seed, **r})
        print(f"done: {group}")
    res = pd.DataFrame(rows)
    res.to_csv(out / "mistake_detection.csv", index=False)
    metrics = ["AUROC", "AUPRC", "precision", "recall", "F1"] + [f"recall_{t}" for t in TYPES]
    g = res.groupby("group", sort=False)[metrics]
    table = g.mean().round(1).astype(str) + " ± " + g.std().round(1).astype(str)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    base = res["base_rate"].iloc[0]
    for group, (prec, rec) in curves.items():
        ax[0].plot(rec, prec, label=group)
    ax[0].axhline(base / 100, ls=":", color="grey", label=f"chance ({base:.0f}% mistakes)")
    ax[0].set(title="Mistake detection on unseen toys", xlabel="recall", ylabel="precision",
              xlim=(0, 1), ylim=(0, 1))
    ax[0].legend(fontsize=8)
    w = 0.2
    for k, group in enumerate(GROUPS):
        vals = [res[res["group"] == group][f"recall_{t}"].mean() for t in TYPES]
        ax[1].bar(np.arange(len(TYPES)) + (k - 1.5) * w, vals, w, label=group)
    ax[1].set_xticks(np.arange(len(TYPES)), [t.replace("_", " ") for t in TYPES])
    ax[1].set(title="Recall by mistake type (threshold from val)", ylabel="recall (%)", ylim=(0, 100))
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figures" / "mistake_detection.png", dpi=150)

    (out / "mistake_detection_summary.json").write_text(json.dumps(
        {"base_rate_test_pct": round(float(base), 1), "table": table.to_dict()}, indent=2))
    print(f"\nTEST (mean ± std over 3 classifier seeds); mistakes are {base:.1f}% of test segments")
    print(table.to_string())


if __name__ == "__main__":
    main()
