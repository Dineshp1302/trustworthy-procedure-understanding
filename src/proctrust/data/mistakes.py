"""Load and clean Assembly101 mistake-detection annotations.

Each CSV in assembly101-mistake-detection/annots/ describes one assembly
recording, one coarse segment per row, with no header:

    start, end, verb, this, that, label, remark

The raw files contain real annotation noise (typos in remarks, a few wrong
verbs, zero-length and overlapping segments). Instead of silently fixing it,
`clean` normalises what it safely can and records every change in an
issues table, so downstream results can be traced back to the raw data.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["start", "end", "verb", "this", "that", "label", "remark"]

# Assumption: mistake timestamps use the same 30fps frame convention as the
# coarse labels (frames extracted at 30fps from 60fps video). Verify on Day 1
# by comparing against coarse_labels for the same sequence.
FPS = 30

VALID_VERBS = {"attach", "detach", "position"}
VALID_LABELS = {"correct", "mistake", "correction"}

SEQ_RE = re.compile(
    r"^nusar-2021_action_both_(?P<actor>\d+)-(?P<toy>[a-z0-9]+)_(?P<actor2>\d+)"
    r"_user_id_(?P<date>\d{4}-\d{2}-\d{2})_(?P<time>\d{6})$"
)


def parse_sequence_name(name: str) -> dict:
    """Split a recording name into actor, toy and timestamp fields."""
    m = SEQ_RE.match(name)
    if m is None:
        raise ValueError(f"Unrecognised sequence name: {name!r}")
    d = m.groupdict()
    d["toy_prefix"] = d["toy"][0]  # first character of the toy ID
    d["actor_id_mismatch"] = d["actor"] != d["actor2"]
    return d


def canonical_mistake_type(label: str, remark: str) -> str:
    """Map free-text remarks (with typos) onto a fixed set of mistake types."""
    if label != "mistake":
        return "none"
    r = remark.strip().lower()
    if "order" in r:          # "wrong order", "worng order"
        return "wrong_order"
    if "position" in r:       # "wrong position"
        return "wrong_position"
    if "happened" in r:       # "shouldn't have happened", "shouln't ..."
        return "unnecessary"
    if "previous" in r:       # "previous one is (a) mistake", "previous is ..."
        return "consequential"
    return "unknown"


def load_raw(annot_dir: str | Path) -> pd.DataFrame:
    """Read every annotation CSV into one long DataFrame (no cleaning)."""
    annot_dir = Path(annot_dir)
    files = sorted(annot_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No annotation CSVs found in {annot_dir}")
    frames = []
    for f in files:
        d = pd.read_csv(f, header=None, names=COLUMNS, keep_default_na=False,
                        dtype={"verb": str, "this": str, "that": str,
                               "label": str, "remark": str})
        d.insert(0, "seq", f.stem)
        d.insert(1, "row", np.arange(len(d)))
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalise annotations and return (clean_df, issues_df)."""
    df = raw.copy()
    issues: list[dict] = []

    def log(idx, issue, action):
        issues.append({"seq": df.at[idx, "seq"], "row": int(df.at[idx, "row"]),
                       "issue": issue, "action": action})

    for col in ["verb", "this", "that", "label", "remark"]:
        df[col] = df[col].str.strip().str.lower()

    # Metadata from the file name.
    meta = df["seq"].map(parse_sequence_name).apply(pd.Series)
    df = pd.concat([df, meta[["actor", "toy", "toy_prefix"]]], axis=1)
    mism = df.drop_duplicates("seq")
    mism = mism[mism["seq"].map(lambda n: parse_sequence_name(n)["actor_id_mismatch"])]
    for _, r in mism.iterrows():
        issues.append({"seq": r["seq"], "row": -1,
                       "issue": "two different participant IDs in file name",
                       "action": "kept first ID as actor"})

    # Labels must be one of the three known values.
    bad_label = ~df["label"].isin(VALID_LABELS)
    for idx in df.index[bad_label]:
        log(idx, f"unknown label {df.at[idx, 'label']!r}", "dropped row")

    # Verbs: an unknown verb on a correction row is the undo of an earlier
    # attach (see the mistake-detection README example), so infer "detach".
    for idx in df.index[~df["verb"].isin(VALID_VERBS)]:
        old = df.at[idx, "verb"]
        if df.at[idx, "label"] == "correction":
            df.at[idx, "verb"] = "detach"
            log(idx, f"unknown verb {old!r} on correction", "inferred 'detach'")
        else:
            df.at[idx, "verb"] = "unknown"
            log(idx, f"unknown verb {old!r}", "set to 'unknown'")

    # Mistake types from free-text remarks.
    df["mistake_type"] = [canonical_mistake_type(l, r)
                          for l, r in zip(df["label"], df["remark"])]
    typo = (df["label"] == "mistake") & ~df["remark"].isin(
        ["wrong order", "wrong position", "shouldn't have happened",
         "previous one is a mistake"])
    for idx in df.index[typo]:
        log(idx, f"non-standard remark {df.at[idx, 'remark']!r}",
            f"mapped to {df.at[idx, 'mistake_type']!r}")

    # Timing problems.
    for idx in df.index[df["end"] <= df["start"]]:
        log(idx, "non-positive duration", "kept, flagged")
    df = df.sort_values(["seq", "start", "end"]).reset_index(drop=True)
    next_start = df.groupby("seq")["start"].shift(-1)
    for idx in df.index[next_start < df["end"]]:
        issues.append({"seq": df.at[idx, "seq"], "row": int(df.at[idx, "row"]),
                       "issue": "overlaps next segment", "action": "kept, flagged"})

    df = df[df["label"].isin(VALID_LABELS)].copy()

    # Derived fields used throughout the project.
    df["action"] = df["verb"] + " " + df["this"] + " -> " + df["that"]
    df["dur_s"] = (df["end"] - df["start"]) / FPS
    df["pos"] = df.groupby("seq").cumcount()
    df["n_in_seq"] = df.groupby("seq")["seq"].transform("size")
    df["rel_pos"] = df["pos"] / (df["n_in_seq"] - 1).clip(lower=1)

    issues_df = pd.DataFrame(issues, columns=["seq", "row", "issue", "action"])
    return df.reset_index(drop=True), issues_df


def load_mistakes(annot_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper: load_raw + clean."""
    return clean(load_raw(annot_dir))


def make_toy_split(df: pd.DataFrame, val_frac: float = 0.15,
                   test_frac: float = 0.15, seed: int = 0) -> dict[str, str]:
    """Assign whole toys to train/val/test so evaluation toys are unseen.

    Holding out toys (not just recordings) is the stand-in for "a protocol
    the model has never seen" in the Transfyr setting.
    """
    toys = np.array(sorted(df["toy"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(toys)
    n_test = max(1, round(len(toys) * test_frac))
    n_val = max(1, round(len(toys) * val_frac))
    split = {}
    for i, t in enumerate(toys):
        split[t] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return split
