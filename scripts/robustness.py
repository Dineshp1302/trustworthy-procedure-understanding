"""Days 8-9: how does step segmentation degrade as hand tracking gets worse?

For each saved model (one per seed), on the TEST toys:
- occlusion sweep: hide each hand in 0.1-2 s bursts (0-50% of frames),
  with gap filling ON (as in training) and OFF -> does gap filling help?
- jitter sweep: add 0-40 mm Gaussian noise to visible joints
- real tracking quality: per-recording scores vs how well hands were tracked
Order-aware decoding is applied at each model's strength chosen on val.

Usage:
    python scripts/robustness.py --names seg_verb_gru_s1 seg_verb_gru_s2 seg_verb_gru_s3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from proctrust.data.coarse import load_actions
from proctrust.decoding import decode, segment_stats
from proctrust.features import pose_features
from proctrust.metrics import IGNORE, evaluate
from proctrust.models import MODELS
from proctrust.robustness import corrupt

METRICS = ["acc", "edit", "F1@25", "F1@50"]


def build_model(ckpt: dict, d_in: int) -> torch.nn.Module:
    cfg = ckpt["config"]
    kw = {} if cfg.get("hidden") is None else {"hidden": cfg["hidden"]}
    if cfg["model"] == "mstcn":
        kw.update(stages=cfg.get("stages", 4), layers=cfg.get("layers", 10))
    m = MODELS[cfg["model"]](d_in, len(ckpt["classes"]), **kw)
    m.load_state_dict(ckpt["state_dict"])
    return m.eval()


def labels(step: np.ndarray, stride: int, to_class: dict) -> np.ndarray:
    s = step[::stride]
    return np.array([to_class.get(int(v), IGNORE) if v >= 0 else IGNORE for v in s])


@torch.no_grad()
def predict(model, joints, filled, ckpt, stride, stats, lam, device) -> np.ndarray:
    x = (pose_features(joints, filled)[::stride] - ckpt["mu"]) / ckpt["sd"]
    logits = model(torch.from_numpy(x.astype(np.float32))[None].to(device))[0]
    return decode(torch.softmax(logits, -1).cpu().numpy(), stats, lam)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--runs", default="runs")
    p.add_argument("--data", default=None)
    p.add_argument("--decode-dir", default="results", help="where decode_<name>.json lives")
    p.add_argument("--occlusions", type=float, nargs="+", default=[0, 0.05, 0.1, 0.2, 0.3, 0.5])
    p.add_argument("--jitters", type=float, nargs="+", default=[5, 10, 20, 40])
    p.add_argument("--seed", type=int, default=0, help="corruption random seed")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    conditions = ([("occlusion", f, 15) for f in args.occlusions] +
                  [("occlusion", f, 0) for f in args.occlusions] +
                  [("jitter", j, 15) for j in args.jitters])
    rows, per_rec = [], []
    for name in args.names:
        ckpt = torch.load(Path(args.runs) / f"{name}.pt", map_location=device, weights_only=False)
        cfg = ckpt["config"]
        stride = cfg["stride"]
        data_dir = Path(args.data or cfg["data"])
        acts = load_actions(cfg["actions"])
        raw_to_target = (dict(zip(acts["action_id"], acts["verb_id"])) if cfg["target"] == "verb"
                         else {int(a): int(a) for a in acts["action_id"]})
        classes = list(ckpt["classes"])
        to_class = {int(r): classes.index(t) for r, t in raw_to_target.items() if t in classes}

        index = pd.read_csv(data_dir / "index.csv")
        usable = index[index["has_coarse"] & (index["labels_past_end"] <= cfg["max_past_end"])]
        train = [labels(np.load(data_dir / f"{s}.npz")["step"], stride, to_class)
                 for s in usable.loc[usable["split"] == "train", "seq"]]
        stats = segment_stats(train, len(classes))
        dec_file = Path(args.decode_dir) / f"decode_{name}.json"
        lam = json.loads(dec_file.read_text())["chosen_lam"] if dec_file.exists() else 0.0

        test = usable[usable["split"] == "test"]
        recs = []
        for seq in test["seq"]:
            z = np.load(data_dir / f"{seq}.npz")
            recs.append((seq, z["joints"], z["valid"], labels(z["step"], stride, to_class)))
        model = build_model(ckpt, 140).to(device)

        for kind, level, gap in conditions:
            rng = np.random.default_rng(args.seed)
            pairs = []
            for seq, joints, valid, y in recs:
                j, filled = corrupt(joints, valid, rng,
                                    occlusion=level if kind == "occlusion" else 0.0,
                                    jitter_mm=level if kind == "jitter" else 0.0, max_gap=gap)
                pred = predict(model, j, filled, ckpt, stride, stats, lam, device)
                pairs.append((pred, y))
                if kind == "occlusion" and level == 0 and gap == 15:
                    per_rec.append({"name": name, "seq": seq, **evaluate([(pred, y)])})
            r = evaluate(pairs)
            rows.append({"name": name, "kind": kind, "level": level, "gap_fill": gap > 0,
                         "lam": lam, **r})
            print(f"{name}  {kind:9s} {level:<5} fill={'on ' if gap else 'off'}  "
                  f"acc {r['acc']:.1f}  edit {r['edit']:.1f}  F1@25 {r['F1@25']:.1f}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "robustness.csv", index=False)
    agg = df.groupby(["kind", "gap_fill", "level"])[METRICS].agg(["mean", "std"]).round(1)

    qcols = [c for c in ["tracked_frac", "still_missing_frac"] if c in index.columns]
    pr = pd.DataFrame(per_rec).merge(index[["seq"] + qcols], on="seq")
    if "tracked_frac" not in pr:
        pr["tracked_frac"] = np.nan
    pr.to_csv(out / "robustness_per_recording.csv", index=False)
    rec_mean = pr.groupby("seq")[["acc", "F1@25", "tracked_frac"]].mean()
    rho = rec_mean[["acc", "tracked_frac"]].rank().corr().iloc[0, 1]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for fill, style in [(True, "-o"), (False, "--s")]:
        s = agg.loc[("occlusion", fill)]
        ax[0].errorbar(s.index * 100, s[("F1@25", "mean")], yerr=s[("F1@25", "std")],
                       fmt=style, capsize=3, label=f"gap filling {'on' if fill else 'off'}")
    ax[0].set(title="Simulated occlusion", xlabel="% of each hand's frames hidden",
              ylabel="test F1@25 (mean ± std, 3 seeds)")
    ax[0].legend()
    clean = agg.loc[("occlusion", True)].loc[0]
    jit = agg.loc[("jitter", True)]
    xs = [0] + list(jit.index)
    ys = [clean[("F1@25", "mean")]] + list(jit[("F1@25", "mean")])
    es = [clean[("F1@25", "std")]] + list(jit[("F1@25", "std")])
    ax[1].errorbar(xs, ys, yerr=es, fmt="-o", capsize=3, color="#d62728")
    ax[1].set(title="Simulated jitter", xlabel="noise added to joints (mm)", ylabel="test F1@25")
    ax[2].scatter(rec_mean["tracked_frac"] * 100, rec_mean["acc"], s=18)
    ax[2].set(title=f"Real tracking quality (Spearman rho = {rho:.2f})",
              xlabel="% of hand-frames tracked (real data)", ylabel="test accuracy per recording")
    fig.tight_layout()
    fig.savefig(out / "figures" / "robustness.png", dpi=150)

    print("\nTEST, mean (std) over models:")
    print(agg.to_string())
    print(f"\nPer-recording accuracy vs tracked fraction: Spearman rho = {rho:.2f} "
          f"({len(rec_mean)} recordings)")


if __name__ == "__main__":
    main()
