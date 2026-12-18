"""Day 2: how well do the coarse labels and the mistake labels agree?

For every assembly recording that has both kinds of labels, each mistake
segment is matched to the coarse segment that overlaps it most in time,
then the two descriptions are compared.

Usage:
    python scripts/compare_labels.py \
        --coarse-dir data/raw/coarse-annotations \
        --mistake-dir external/assembly101-mistake-detection/annots --out results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from proctrust.data.coarse import load_coarse, load_split_lists
from proctrust.data.mistakes import load_mistakes


def iou(a0: int, a1: int, b0: int, b1: int) -> float:
    inter = max(0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def match_segments(mis: pd.DataFrame, coarse: pd.DataFrame) -> pd.DataFrame:
    """For each mistake segment, find the coarse segment with the highest IoU."""
    rows = []
    by_seq = {s: g for s, g in coarse.groupby("seq")}
    for _, m in mis.iterrows():
        cands = by_seq.get(m["seq"])
        best, best_iou = None, 0.0
        if cands is not None:
            for _, c in cands.iterrows():
                v = iou(m["start"], m["end"], c["start"], c["end"])
                if v > best_iou:
                    best, best_iou = c, v
        rows.append({
            "seq": m["seq"], "m_start": m["start"], "m_end": m["end"],
            "m_verb": m["verb"], "m_this": m["this"], "m_that": m["that"],
            "m_label": m["label"],
            "c_start": None if best is None else best["start"],
            "c_end": None if best is None else best["end"],
            "c_action": None if best is None else best["action"],
            "c_verb": None if best is None else best.get("verb"),
            "c_noun": None if best is None else best.get("noun"),
            "iou": round(best_iou, 3),
        })
    out = pd.DataFrame(rows)
    out["exact_boundaries"] = (out["m_start"] == out["c_start"]) & (out["m_end"] == out["c_end"])

    def obj_match(r):
        if pd.isna(r["c_noun"]):
            return "no coarse match"
        if r["c_noun"] == r["m_this"]:
            return "noun = this"
        if r["c_noun"] == r["m_that"]:
            return "noun = that"
        return "different object"

    out["object_agreement"] = out.apply(obj_match, axis=1)
    out["verb_agrees"] = out["m_verb"] == out["c_verb"]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--coarse-dir", required=True)
    p.add_argument("--mistake-dir", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--min-iou", type=float, default=0.5)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    coarse, c_issues = load_coarse(args.coarse_dir, kind="assembly")
    mis, _ = load_mistakes(args.mistake_dir)
    splits = load_split_lists(args.coarse_dir, kind="assembly")

    both = sorted(set(coarse["seq"]) & set(mis["seq"]))
    m = match_segments(mis[mis["seq"].isin(both)], coarse[coarse["seq"].isin(both)])
    good = m[m["iou"] >= args.min_iou]

    summary = {
        "coarse_assembly_recordings": int(coarse["seq"].nunique()),
        "coarse_segments": int(len(coarse)),
        "coarse_action_classes": int(coarse["action"].nunique()),
        "coarse_issues": c_issues["issue"].value_counts().to_dict(),
        "mistake_recordings": int(mis["seq"].nunique()),
        "recordings_with_both": len(both),
        "mistake_only_recordings_by_official_split": {
            s: len((set(mis["seq"]) - set(coarse["seq"])) & names)
            for s, names in splits.items()},
        "mistake_segments_compared": int(len(m)),
        "exact_boundary_match_frac": round(float(m["exact_boundaries"].mean()), 3),
        f"matched_iou_ge_{args.min_iou}_frac": round(float(len(good) / len(m)), 3),
        "verb_agreement_frac (matched)": round(float(good["verb_agrees"].mean()), 3),
        "object_agreement (matched)": good["object_agreement"].value_counts().to_dict(),
    }
    (out / "label_agreement.json").write_text(json.dumps(summary, indent=2))
    c_issues.to_csv(out / "coarse_issues.csv", index=False)
    good[good["object_agreement"] == "different object"].to_csv(
        out / "label_disagreements.csv", index=False)
    m[m["iou"] < args.min_iou].to_csv(
        out / "granularity_mismatches.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
