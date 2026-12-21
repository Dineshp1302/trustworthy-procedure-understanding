"""Day 10: calibration and abstention.

For each saved model (seed): fit a temperature on clean VAL frames, then on
TEST measure, for clean data and under simulated tracking degradation:
- ECE before / after temperature scaling
- mean confidence (does it drop when tracking gets worse?)
- accuracy when answering only on the most confident 50 / 80 / 90% of frames
- a confidence threshold chosen on VAL for 85% accuracy: does it hold on TEST,
  and how many frames does the model still answer on?
Predictions use order-aware decoding exactly as before; confidence is the
calibrated probability of the decoded step.

Usage:
    python scripts/calibration.py --names seg_verb_gru_s1 seg_verb_gru_s2 seg_verb_gru_s3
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robustness import build_model, labels  # noqa: E402

from proctrust.calibration import (accuracy_at_coverage, ece, fit_temperature,  # noqa: E402
                                   risk_coverage, softmax, threshold_for_accuracy)
from proctrust.data.coarse import load_actions  # noqa: E402
from proctrust.decoding import decode, segment_stats  # noqa: E402
from proctrust.features import pose_features  # noqa: E402
from proctrust.metrics import IGNORE  # noqa: E402
from proctrust.robustness import corrupt  # noqa: E402

CONDITIONS = [("clean", 0.0, 0.0), ("occlusion 20%", 0.2, 0.0),
              ("occlusion 50%", 0.5, 0.0), ("jitter 20 mm", 0.0, 20.0)]


@torch.no_grad()
def logits_for(model, joints, filled, ckpt, stride, device) -> np.ndarray:
    x = (pose_features(joints, filled)[::stride] - ckpt["mu"]) / ckpt["sd"]
    return model(torch.from_numpy(x.astype(np.float32))[None].to(device))[0].cpu().numpy()


def frame_arrays(recs_logits, recs_y, stats, lam, T):
    """Concatenate labeled frames: confidence (raw, calibrated), correctness."""
    conf_raw, conf_cal, correct, per_rec = [], [], [], []
    for lg, y in zip(recs_logits, recs_y):
        p_raw, p_cal = softmax(lg), softmax(lg, T)
        pred = decode(p_raw, stats, lam)
        m = y != IGNORE
        if not m.any():
            continue
        cr = p_raw[np.arange(len(pred)), pred][m]
        cc = p_cal[np.arange(len(pred)), pred][m]
        ok = (pred[m] == y[m]).astype(float)
        conf_raw.append(cr)
        conf_cal.append(cc)
        correct.append(ok)
        per_rec.append((float(cc.mean()), float(ok.mean())))
    return (np.concatenate(conf_raw), np.concatenate(conf_cal),
            np.concatenate(correct), per_rec)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--runs", default="runs")
    p.add_argument("--data", default=None)
    p.add_argument("--decode-dir", default="results")
    p.add_argument("--target-acc", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    rows, curves, diagrams, rec_points = [], {}, {}, []
    for si, name in enumerate(args.names):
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
        load = lambda s: np.load(data_dir / f"{s}.npz")  # noqa: E731
        stats = segment_stats([labels(load(s)["step"], stride, to_class)
                               for s in usable.loc[usable["split"] == "train", "seq"]], len(classes))
        dec = Path(args.decode_dir) / f"decode_{name}.json"
        lam = json.loads(dec.read_text())["chosen_lam"] if dec.exists() else 0.0
        model = build_model(ckpt, 140).to(device)

        def run(split, occ, jit):
            rng = np.random.default_rng(args.seed)
            lgs, ys = [], []
            for seq in usable.loc[usable["split"] == split, "seq"]:
                z = load(seq)
                j, filled = corrupt(z["joints"], z["valid"], rng, occlusion=occ, jitter_mm=jit)
                lgs.append(logits_for(model, j, filled, ckpt, stride, device))
                ys.append(labels(z["step"], stride, to_class))
            return lgs, ys

        # Temperature and abstention threshold: fitted on clean validation only.
        v_lg, v_y = run("val", 0.0, 0.0)
        flat_lg = np.concatenate([lg[y != IGNORE] for lg, y in zip(v_lg, v_y)])
        flat_y = np.concatenate([y[y != IGNORE] for y in v_y])
        T = fit_temperature(flat_lg, flat_y)
        _, v_cal, v_ok, _ = frame_arrays(v_lg, v_y, stats, lam, T)
        thr = threshold_for_accuracy(v_cal, v_ok, args.target_acc)

        for cond, occ, jit in CONDITIONS:
            t_lg, t_y = run("test", occ, jit)
            c_raw, c_cal, ok, per_rec = frame_arrays(t_lg, t_y, stats, lam, T)
            e_raw, _ = ece(c_raw, ok)
            e_cal, bins = ece(c_cal, ok)
            cov, acc_curve, aurc = risk_coverage(c_cal, ok)
            keep = c_cal >= thr
            rows.append({
                "name": name, "condition": cond, "T": round(T, 3), "threshold": round(thr, 3),
                "acc": 100 * ok.mean(), "mean_conf": 100 * c_cal.mean(),
                "ECE_before": 100 * e_raw, "ECE_after": 100 * e_cal, "AURC": 100 * aurc,
                "acc@90%": 100 * accuracy_at_coverage(c_cal, ok, 0.9),
                "acc@80%": 100 * accuracy_at_coverage(c_cal, ok, 0.8),
                "acc@50%": 100 * accuracy_at_coverage(c_cal, ok, 0.5),
                "sel_coverage": 100 * keep.mean(),
                "sel_acc": 100 * ok[keep].mean() if keep.any() else float("nan")})
            if si == 0:
                curves[cond] = (cov, acc_curve)
                if cond == "clean":
                    diagrams["before"] = ece(c_raw, ok)[1]
                    diagrams["after"] = bins
            if cond == "clean":
                rec_points += per_rec
            r = rows[-1]
            print(f"{name}  {cond:14s} T={T:.2f}  acc {r['acc']:.1f}  conf {r['mean_conf']:.1f}  "
                  f"ECE {r['ECE_before']:.1f}->{r['ECE_after']:.1f}  acc@50% {r['acc@50%']:.1f}  "
                  f"85%-rule: covers {r['sel_coverage']:.0f}% at acc {r['sel_acc']:.1f}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "calibration.csv", index=False)
    cols = ["acc", "mean_conf", "ECE_before", "ECE_after", "AURC", "acc@90%", "acc@80%",
            "acc@50%", "sel_coverage", "sel_acc"]
    g = df.groupby("condition", sort=False)[cols]
    table = g.mean().round(1).astype(str) + " ± " + g.std().round(1).astype(str)
    rp = pd.DataFrame(rec_points, columns=["conf", "acc"])
    rho = rp.rank().corr().iloc[0, 1]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for key, col in [("before", "#999999"), ("after", "#1f77b4")]:
        b = diagrams[key]
        ax[0].plot(b["conf"], b["acc"], "-o", color=col, ms=4,
                   label=f"{'before' if key == 'before' else 'after'} temperature scaling")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfectly honest")
    ax[0].set(title="Reliability (clean test, seed 1)", xlabel="model confidence",
              ylabel="actual accuracy", xlim=(0, 1), ylim=(0, 1))
    ax[0].legend(fontsize=8)
    for cond, (cov, acc_curve) in curves.items():
        ax[1].plot(cov * 100, acc_curve * 100, label=cond)
    ax[1].axhline(args.target_acc * 100, ls=":", color="grey")
    ax[1].set(title="Abstention: answer only when confident", xlabel="% of frames answered",
              ylabel="accuracy on answered frames", ylim=(0, 100))
    ax[1].legend(fontsize=8)
    ax[2].scatter(rp["conf"] * 100, rp["acc"] * 100, s=14)
    ax[2].set(title=f"Per recording: confidence vs accuracy (rho = {rho:.2f})",
              xlabel="mean calibrated confidence", ylabel="accuracy")
    fig.tight_layout()
    fig.savefig(out / "figures" / "calibration.png", dpi=150)

    summary = {"table": table.to_dict(), "recording_conf_acc_spearman": round(float(rho), 3),
               "target_acc": args.target_acc}
    (out / "calibration_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nTEST, mean ± std over models (all values in %):")
    print(table.to_string())
    print(f"\nPer-recording mean confidence vs accuracy: Spearman rho = {rho:.2f}")


if __name__ == "__main__":
    main()
