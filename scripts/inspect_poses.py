"""Day 2: how reliable is the hand tracking?

For each pose file: tracking-confidence summary per hand, and whether poses
jump around more when confidence is low (a sign the positions are guesses).
Also plots confidence over time for one recording, with its coarse steps.

Usage:
    python scripts/inspect_poses.py --pose-dir "data/raw/poses@60fps" \
        --coarse-dir data/raw/coarse-annotations --out results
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

from proctrust.data.coarse import parse_coarse_file
from proctrust.data.poses import (LABEL_FPS, POSE_FPS, confidence_summary,
                                  load_pose_json)

WRIST = 0


def jitter_by_confidence(joints: np.ndarray, conf: np.ndarray, thr: float) -> dict:
    """Median frame-to-frame wrist movement (mm) when tracking is good vs poor."""
    out = {}
    for h in range(joints.shape[1]):
        step = np.linalg.norm(np.diff(joints[:, h, WRIST], axis=0), axis=1)
        c = conf[1:, h]
        good, poor = step[c >= thr], step[c < thr]
        out[f"hand{h}_wrist_step_mm_good"] = round(float(np.nanmedian(good)), 2) if len(good) else None
        out[f"hand{h}_wrist_step_mm_poor"] = round(float(np.nanmedian(poor)), 2) if len(poor) else None
    return out


def plot_recording(seq: str, poses: dict, coarse_dir: Path | None, out: Path,
                   thr: float) -> None:
    t = poses["frame_index"] / POSE_FPS
    fig, ax = plt.subplots(figsize=(12, 3.5))
    colors = {"assembly": "#cfe8d5", "disassembly": "#f6dcc6"}
    if coarse_dir is not None:
        for kind, col in colors.items():
            f = coarse_dir / "coarse_labels" / f"{kind}_{seq}.txt"
            if f.exists():
                seg, _ = parse_coarse_file(f)
                ax.axvspan(seg["start"].min() / LABEL_FPS, seg["end"].max() / LABEL_FPS,
                           color=col, label=kind, zorder=0)
    for h, col in enumerate(["#1f77b4", "#d62728"]):
        ax.plot(t, poses["conf"][:, h], lw=0.6, color=col, label=f"hand {h}")
    ax.axhline(thr, ls="--", color="grey", lw=1, label=f"threshold {thr}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("tracking confidence")
    ax.set_title(f"Hand tracking confidence: {seq.split('_both_')[1].split('_')[0]}")
    ax.legend(loc="lower right", fontsize=8, ncol=5)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pose-dir", required=True)
    p.add_argument("--coarse-dir", default=None)
    p.add_argument("--out", default="results")
    p.add_argument("--thr", type=float, default=0.5)
    args = p.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    coarse_dir = Path(args.coarse_dir) if args.coarse_dir else None

    files = sorted(Path(args.pose_dir).glob("*.json"))
    if not files:
        raise SystemExit(f"No .json pose files in {args.pose_dir}")

    rows = []
    for i, f in enumerate(files):
        poses = load_pose_json(f)
        row = {"seq": f.stem, "duration_s": round(len(poses["conf"]) / POSE_FPS, 1)}
        row.update(confidence_summary(poses["conf"], thr=args.thr))
        row.update(jitter_by_confidence(poses["joints"], poses["conf"], args.thr))
        rows.append(row)
        if i == 0:
            plot_recording(f.stem, poses, coarse_dir, out / "figures" / "pose_confidence.png",
                           args.thr)
        print(f"[{i + 1}/{len(files)}] {f.stem}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "pose_quality.csv", index=False)
    print(json.dumps(rows[0] if len(rows) == 1 else
                     df.drop(columns="seq").mean(numeric_only=True).round(3).to_dict(),
                     indent=2))


if __name__ == "__main__":
    main()
