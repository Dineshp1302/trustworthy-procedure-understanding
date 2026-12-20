"""Day 3: build one compact .npz training file per recording, plus an index.

Usage:
    python scripts/build_dataset.py --pose-dir "data/raw/poses@60fps" \
        --coarse-dir data/raw/coarse-annotations \
        --mistake-dir external/assembly101-mistake-detection/annots \
        --out data/processed
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from proctrust.data.coarse import load_coarse
from proctrust.data.dataset import build_recording
from proctrust.data.mistakes import load_mistakes, make_toy_split, parse_sequence_name
from proctrust.data.poses import load_pose_json


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pose-dir", required=True)
    p.add_argument("--coarse-dir", required=True)
    p.add_argument("--mistake-dir", required=True)
    p.add_argument("--out", default="data/processed")
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--max-gap", type=int, default=15, help="30fps frames (15 = 0.5 s)")
    p.add_argument("--limit", type=int, default=0, help="process only N files (testing)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    coarse = pd.concat([load_coarse(args.coarse_dir, kind=k)[0]
                        for k in ["assembly", "disassembly"]], ignore_index=True)
    mistakes, _ = load_mistakes(args.mistake_dir)
    split = make_toy_split(mistakes)          # same toy split as Day 1
    c_by = dict(tuple(coarse.groupby("seq")))
    m_by = dict(tuple(mistakes.groupby("seq")))

    files = sorted(Path(args.pose_dir).glob("*.json"))
    if args.limit:
        files = files[: args.limit]

    rows = []
    for i, f in enumerate(files):
        seq = f.stem
        rec = build_recording(load_pose_json(f), c_by.get(seq), m_by.get(seq),
                              thr=args.thr, max_gap=args.max_gap)
        np.savez_compressed(out / f"{seq}.npz", **rec)
        known = ~np.isnan(rec["joints"]).any(axis=(2, 3))
        meta = parse_sequence_name(seq)
        rows.append({
            "seq": seq, "actor": meta["actor"], "toy": meta["toy"],
            "split": split.get(meta["toy"], "unassigned"),
            "frames": len(rec["step"]),
            "has_coarse": seq in c_by, "has_mistakes": seq in m_by,
            "tracked_frac": round(float(rec["valid"].mean()), 4),
            "interpolated_frac": round(float(rec["filled"].mean()), 4),
            "still_missing_frac": round(float((~known).mean()), 4),
            "step_labeled_frac": round(float((rec["step"] >= 0).mean()), 4),
            "labels_past_end": int(rec["labels_past_end"]),
        })
        print(f"[{i + 1}/{len(files)}] {seq}")

    idx = pd.DataFrame(rows)
    idx.to_csv(out / "index.csv", index=False)
    summary = {
        "recordings": len(idx),
        "by_split": idx["split"].value_counts().to_dict(),
        "with_coarse": int(idx["has_coarse"].sum()),
        "with_mistakes": int(idx["has_mistakes"].sum()),
        "with_both": int((idx["has_coarse"] & idx["has_mistakes"]).sum()),
        "total_hours": round(idx["frames"].sum() / 30 / 3600, 2),
        "mean_tracked_frac": round(idx["tracked_frac"].mean(), 4),
        "mean_interpolated_frac": round(idx["interpolated_frac"].mean(), 4),
        "mean_still_missing_frac": round(idx["still_missing_frac"].mean(), 4),
        "recordings_with_labels_past_end": int((idx["labels_past_end"] > 0).sum()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
