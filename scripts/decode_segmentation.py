"""Days 6-7: order-aware decoding of saved segmentation models.

For each saved model: learn step transitions and durations from TRAIN labels,
pick the decoding strength on VAL, then report TEST before vs after decoding.

Usage:
    python scripts/decode_segmentation.py --names seg_verb_gru_s1 seg_verb_gru_s2 seg_verb_gru_s3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_segmentation import load_split  # noqa: E402

from proctrust.data.coarse import load_actions  # noqa: E402
from proctrust.decoding import decode, segment_stats  # noqa: E402
from proctrust.metrics import evaluate  # noqa: E402
from proctrust.models import MODELS  # noqa: E402

METRICS = ["acc", "edit", "F1@10", "F1@25", "F1@50"]


def build_model(ckpt: dict, d_in: int) -> torch.nn.Module:
    cfg = ckpt["config"]
    kw = {} if cfg.get("hidden") is None else {"hidden": cfg["hidden"]}
    if cfg["model"] == "mstcn":
        kw.update(stages=cfg.get("stages", 4), layers=cfg.get("layers", 10))
    model = MODELS[cfg["model"]](d_in, len(ckpt["classes"]), **kw)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


@torch.no_grad()
def frame_probs(model, seqs, device) -> list[np.ndarray]:
    out = []
    for _, x, _ in seqs:
        logits = model(torch.from_numpy(x)[None].to(device))[0]
        out.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return out


def score(r: dict) -> float:
    return (r["F1@25"] + r["edit"] + r["acc"]) / 3


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", required=True, help="checkpoint names in --runs")
    p.add_argument("--runs", default="runs")
    p.add_argument("--data", default=None, help="override the data dir saved in the checkpoint")
    p.add_argument("--lams", type=float, nargs="+", default=[0, 0.25, 0.5, 1, 2, 4, 8])
    p.add_argument("--out", default="results")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = []
    for name in args.names:
        ckpt = torch.load(Path(args.runs) / f"{name}.pt", map_location=device, weights_only=False)
        cfg = ckpt["config"]
        data_dir = Path(args.data or cfg["data"])
        acts = load_actions(cfg["actions"])
        raw_to_target = (dict(zip(acts["action_id"], acts["verb_id"])) if cfg["target"] == "verb"
                         else {int(a): int(a) for a in acts["action_id"]})
        classes = list(ckpt["classes"])
        to_class = {int(r): classes.index(t) for r, t in raw_to_target.items() if t in classes}

        index = pd.read_csv(data_dir / "index.csv")
        usable = index[index["has_coarse"] & (index["labels_past_end"] <= cfg["max_past_end"])]
        data = {s: load_split(usable[usable["split"] == s], data_dir, cfg["stride"], to_class)
                for s in ["train", "val", "test"]}
        for s in ["val", "test"]:
            data[s] = [(q, (x - ckpt["mu"]) / ckpt["sd"], y) for q, x, y in data[s]]

        stats = segment_stats([y for _, _, y in data["train"]], len(classes))
        model = build_model(ckpt, data["val"][0][1].shape[1]).to(device)
        probs = {s: frame_probs(model, data[s], device) for s in ["val", "test"]}
        gts = {s: [y for _, _, y in data[s]] for s in ["val", "test"]}

        sweep = []
        for lam in args.lams:
            val = evaluate([(decode(pr, stats, lam), y) for pr, y in zip(probs["val"], gts["val"])])
            sweep.append({"lam": lam, **val})
            print(f"{name}  lam {lam:<5} val acc {val['acc']:.1f}  edit {val['edit']:.1f}  "
                  f"F1@25 {val['F1@25']:.1f}  F1@50 {val['F1@50']:.1f}")
        best = max(sweep, key=score)["lam"]
        test_before = evaluate([(decode(pr, stats, 0), y) for pr, y in zip(probs["test"], gts["test"])])
        test_after = evaluate([(decode(pr, stats, best), y) for pr, y in zip(probs["test"], gts["test"])])

        res = {"name": name, "chosen_lam": best, "val_sweep": sweep,
               "test_argmax": test_before, "test_decoded": test_after,
               "mean_step_len_s": dict(zip(map(str, classes),
                                           np.round(stats["mean_len"] * cfg["stride"] / 30, 1)))}
        (out / f"decode_{name}.json").write_text(json.dumps(res, indent=2))
        summary.append({"name": name, "lam": best, "when": "argmax", **test_before})
        summary.append({"name": name, "lam": best, "when": "decoded", **test_after})
        print(f"{name}: chose lam={best}  test F1@25 {test_before['F1@25']} -> {test_after['F1@25']}, "
              f"edit {test_before['edit']} -> {test_after['edit']}\n")

    df = pd.DataFrame(summary)
    g = df.groupby("when")[METRICS]
    table = g.mean().round(1).astype(str) + " ± " + g.std().round(1).fillna(0).astype(str)
    print("TEST, mean ± std over models:")
    print(table.reindex(["argmax", "decoded"]).to_string())
    df.to_csv(out / "decode_summary.csv", index=False)


if __name__ == "__main__":
    main()
