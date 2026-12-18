"""Load Assembly101 coarse action labels (temporal action segmentation).

Each file in coarse-annotations/coarse_labels/ is named
    {assembly|disassembly}_{sequence}.txt
and holds one segment per line, whitespace-separated:
    start_frame  end_frame  action name (may contain spaces)
Frame numbers are at 30fps, the same convention as the mistake labels
(verified on 9011-b06b: identical start/end frames).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from proctrust.data.mistakes import FPS, parse_sequence_name

ACTION_COLS = ["action_id", "verb_id", "noun_id", "action_cls", "verb_cls", "noun_cls"]


def parse_coarse_file(path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Parse one coarse label file. Returns (segments, bad_lines)."""
    rows, bad = [], []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(maxsplit=2)
        if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
            bad.append(line)
            continue
        rows.append((int(parts[0]), int(parts[1]), parts[2].strip().lower()))
    return pd.DataFrame(rows, columns=["start", "end", "action"]), bad


def load_actions(actions_csv: str | Path) -> pd.DataFrame:
    """Read actions.csv (action -> verb, noun), with or without a header row."""
    df = pd.read_csv(actions_csv)
    if "action_cls" not in df.columns:
        df = pd.read_csv(actions_csv, header=None, names=ACTION_COLS)
    for c in ["action_cls", "verb_cls", "noun_cls"]:
        df[c] = df[c].astype(str).str.strip().str.lower()
    return df


def load_coarse(coarse_dir: str | Path, kind: str = "assembly"
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all coarse label files of one kind. Returns (segments, issues).

    coarse_dir is the folder that contains coarse_labels/ and actions.csv.
    """
    coarse_dir = Path(coarse_dir)
    files = sorted((coarse_dir / "coarse_labels").glob(f"{kind}_*.txt"))
    if not files:
        raise FileNotFoundError(f"No {kind}_*.txt files in {coarse_dir / 'coarse_labels'}")

    frames, issues = [], []
    for f in files:
        seq = f.stem[len(kind) + 1:]          # drop "assembly_" prefix
        seg, bad = parse_coarse_file(f)
        for line in bad:
            issues.append({"seq": seq, "issue": "unparseable line", "detail": line})
        seg.insert(0, "seq", seq)
        frames.append(seg)
    df = pd.concat(frames, ignore_index=True)

    # Metadata from the recording name.
    meta = df["seq"].map(parse_sequence_name).apply(pd.Series)
    df["actor"], df["toy"] = meta["actor"], meta["toy"]
    df["kind"] = kind

    # Verb and object for every action, via actions.csv.
    actions_csv = coarse_dir / "actions.csv"
    if actions_csv.exists():
        acts = load_actions(actions_csv)
        df = df.merge(acts[["action_cls", "action_id", "verb_cls", "noun_cls"]]
                      .rename(columns={"action_cls": "action", "verb_cls": "verb",
                                       "noun_cls": "noun"}),
                      on="action", how="left")
        for a in df.loc[df["action_id"].isna(), "action"].unique():
            issues.append({"seq": "*", "issue": "action not in actions.csv", "detail": a})

    # Timing checks.
    df = df.sort_values(["seq", "start", "end"]).reset_index(drop=True)
    for _, r in df[df["end"] <= df["start"]].iterrows():
        issues.append({"seq": r["seq"], "issue": "non-positive duration",
                       "detail": f"{r['start']}-{r['end']}"})
    nxt = df.groupby("seq")["start"].shift(-1)
    for i in df.index[nxt < df["end"]]:
        issues.append({"seq": df.at[i, "seq"], "issue": "overlaps next segment",
                       "detail": f"{df.at[i, 'start']}-{df.at[i, 'end']}"})

    df["dur_s"] = (df["end"] - df["start"]) / FPS
    df["pos"] = df.groupby("seq").cumcount()
    return df, pd.DataFrame(issues, columns=["seq", "issue", "detail"])


def load_split_lists(coarse_dir: str | Path, kind: str = "assembly") -> dict[str, set[str]]:
    """Official split -> set of sequence names (without the kind prefix).

    Only the first column of each split file is used, so this works whether
    the file has one row per sequence or one row per segment.
    """
    out = {}
    for split in ["train", "val", "test"]:
        path = Path(coarse_dir) / "coarse_splits" / f"{split}_coarse_{kind}.txt"
        if not path.exists():
            continue
        names = set()
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            first = line.replace(",", " ").replace("\t", " ").split()[0]
            first = first.removesuffix(".txt").removeprefix(f"{kind}_")
            if first.startswith("nusar"):
                names.add(first)
        out[split] = names
    return out
