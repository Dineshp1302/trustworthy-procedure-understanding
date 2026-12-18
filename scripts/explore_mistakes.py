"""Day 1: explore the Assembly101 mistake annotations.

Usage:
    python scripts/explore_mistakes.py \
        --annot-dir external/assembly101-mistake-detection/annots --out results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from proctrust.data.mistakes import load_mistakes, make_toy_split

TYPE_ORDER = ["unnecessary", "wrong_order", "wrong_position", "consequential"]


def summarise(df: pd.DataFrame, issues: pd.DataFrame, split: dict) -> dict:
    per_seq = df.groupby("seq")
    seq_split = df.drop_duplicates("seq")["toy"].map(split).value_counts()
    return {
        "sequences": int(df["seq"].nunique()),
        "segments": int(len(df)),
        "actors": int(df["actor"].nunique()),
        "toys": int(df["toy"].nunique()),
        "distinct_actions": int(df["action"].nunique()),
        "objects": int(len(set(df["this"]) | set(df["that"]))),
        "labels": df["label"].value_counts().to_dict(),
        "mistake_types": df.loc[df["label"] == "mistake", "mistake_type"]
                           .value_counts().to_dict(),
        "segments_per_seq": per_seq.size().describe().round(1).to_dict(),
        "seq_with_mistake_frac": round(float(
            per_seq["label"].apply(lambda s: (s == "mistake").any()).mean()), 3),
        "median_dur_s_by_label": df.groupby("label")["dur_s"].median()
                                   .round(1).to_dict(),
        "recordings_per_toy": df.drop_duplicates("seq")["toy"].value_counts()
                                .describe().round(1).to_dict(),
        "split_sequences": seq_split.to_dict(),
        "data_issues": issues["issue"].str.split(r" ['\"]", regex=True).str[0]
                                      .value_counts().to_dict(),
    }


def plot(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    counts = df["label"].value_counts().reindex(["correct", "mistake", "correction"])
    ax.bar(counts.index, counts.values, color=["#4c956c", "#d1495b", "#edae49"])
    ax.set_title("Segment labels")
    ax.set_ylabel("segments")

    ax = axes[0, 1]
    m = df[df["label"] == "mistake"]["mistake_type"].value_counts().reindex(TYPE_ORDER)
    ax.barh(m.index[::-1], m.values[::-1], color="#d1495b")
    ax.set_title("Mistake types (after cleaning)")
    ax.set_xlabel("segments")

    ax = axes[1, 0]
    data = [df.loc[df["label"] == l, "dur_s"].clip(upper=60)
            for l in ["correct", "mistake", "correction"]]
    ax.boxplot(data, tick_labels=["correct", "mistake", "correction"], showfliers=False)
    ax.set_title("Segment duration (s, clipped at 60)")

    ax = axes[1, 1]
    for t in TYPE_ORDER:
        ax.hist(df.loc[df["mistake_type"] == t, "rel_pos"], bins=10, range=(0, 1),
                histtype="step", linewidth=2, label=t)
    ax.set_title("Where mistakes happen in a sequence")
    ax.set_xlabel("relative position (0 = first segment, 1 = last)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--annot-dir", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    df, issues = load_mistakes(args.annot_dir)
    split = make_toy_split(df, seed=args.seed)
    df["split"] = df["toy"].map(split)

    summary = summarise(df, issues, split)
    (out / "mistakes_summary.json").write_text(json.dumps(summary, indent=2))
    issues.to_csv(out / "data_quality_issues.csv", index=False)
    pd.Series(split, name="split").rename_axis("toy").to_csv(out / "toy_split.csv")
    plot(df, out / "figures" / "mistakes_overview.png")

    print(json.dumps(summary, indent=2))
    print(f"\n{len(issues)} data-quality issues -> {out / 'data_quality_issues.csv'}")


if __name__ == "__main__":
    main()
