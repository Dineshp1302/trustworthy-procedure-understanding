"""Day 3: train a step-segmentation baseline from hand poses.

Recordings are split by toy, so val/test toys are never seen in training.
Usable recordings: have coarse step labels, and labels end <= 3 s after the
poses (excludes the 8 recordings with truncated pose files).

Usage:
    python scripts/train_segmentation.py --model gru --target verb
    python scripts/train_segmentation.py --model mlp --target action
    python scripts/train_segmentation.py --model mstcn --target verb --epochs 50 --lr 5e-4
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from proctrust.data.coarse import load_actions
from proctrust.features import pose_features
from proctrust.metrics import IGNORE, evaluate
from proctrust.models import MODELS, smoothing_loss


def load_split(index: pd.DataFrame, data_dir: Path, stride: int, to_target: dict):
    seqs = []
    for seq in index["seq"]:
        z = np.load(data_dir / f"{seq}.npz")
        x = pose_features(z["joints"], z["filled"])[::stride]
        y = z["step"][::stride].astype(np.int64)
        y = np.array([to_target.get(int(v), IGNORE) if v >= 0 else IGNORE for v in y])
        seqs.append((seq, x, y))
    return seqs


def batches(seqs, batch_size: int, shuffle: bool, rng: np.random.Generator):
    order = rng.permutation(len(seqs)) if shuffle else np.arange(len(seqs))
    for i in range(0, len(order), batch_size):
        chunk = [seqs[j] for j in order[i:i + batch_size]]
        T = max(len(c[1]) for c in chunk)
        x = np.zeros((len(chunk), T, chunk[0][1].shape[1]), dtype=np.float32)
        y = np.full((len(chunk), T), IGNORE, dtype=np.int64)
        for k, (_, xs, ys) in enumerate(chunk):
            x[k, :len(xs)], y[k, :len(ys)] = xs, ys
        lengths = torch.tensor([len(c[1]) for c in chunk])
        yield torch.from_numpy(x), torch.from_numpy(y), lengths


@torch.no_grad()
def predict(model, seqs, device):
    model.eval()
    out = []
    for _, x, y in seqs:
        logits = model(torch.from_numpy(x)[None].to(device))
        out.append((logits[0].argmax(-1).cpu().numpy(), y))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--actions", default="data/raw/coarse-annotations/actions.csv")
    p.add_argument("--target", choices=["action", "verb"], default="action")
    p.add_argument("--model", choices=list(MODELS), default="gru")
    p.add_argument("--stride", type=int, default=6, help="keep every Nth 30fps frame (6 = 5 fps)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=None,
                   help="hidden size (default: 128 for gru/mlp, 64 for mstcn)")
    p.add_argument("--smooth", type=float, default=None,
                   help="weight of the smoothing loss (default: 0.15 for mstcn, 0 otherwise)")
    p.add_argument("--stages", type=int, default=4, help="mstcn only")
    p.add_argument("--layers", type=int, default=10, help="mstcn only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="suffix for result file names, e.g. s1")
    p.add_argument("--max-past-end", type=int, default=90)
    p.add_argument("--out", default="results")
    p.add_argument("--runs", default="runs")
    args = p.parse_args()

    # Use only the CPUs this job was given (Slurm), not every core on the node.
    n_cpu = int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or os.cpu_count() or 1
    torch.set_num_threads(n_cpu)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data)
    out, runs = Path(args.out), Path(args.runs)
    out.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)

    index = pd.read_csv(data_dir / "index.csv")
    usable = index[index["has_coarse"] & (index["labels_past_end"] <= args.max_past_end)]

    # Raw label -> target id (action id itself, or its verb id).
    acts = load_actions(args.actions)
    raw_to_target = (dict(zip(acts["action_id"], acts["verb_id"])) if args.target == "verb"
                     else {int(a): int(a) for a in acts["action_id"]})

    # Classes are defined by what appears in TRAIN; unseen val/test classes are ignored
    # in training-space metrics but counted, since held-out toys can bring new actions.
    train_ids = set()
    for seq in usable.loc[usable["split"] == "train", "seq"]:
        steps = np.load(data_dir / f"{seq}.npz")["step"]
        train_ids |= {raw_to_target[int(v)] for v in np.unique(steps) if v >= 0}
    classes = sorted(train_ids)
    to_class = {raw: classes.index(t) for raw, t in raw_to_target.items() if t in train_ids}

    data, unseen = {}, {}
    for split in ["train", "val", "test"]:
        idx = usable[usable["split"] == split]
        data[split] = load_split(idx, data_dir, args.stride, to_class)
        labeled = unk = 0
        for seq in idx["seq"]:
            s = np.load(data_dir / f"{seq}.npz")["step"][::args.stride]
            s = s[s >= 0]
            labeled += len(s)
            unk += int(sum(int(v) not in to_class for v in s))
        unseen[split] = round(100 * unk / max(labeled, 1), 2)
    print({k: len(v) for k, v in data.items()}, f"{len(classes)} classes,",
          f"unseen-class frames %: {unseen}")

    # Normalise with training statistics only.
    allx = np.concatenate([x for _, x, _ in data["train"]])
    mu, sd = allx.mean(0), np.maximum(allx.std(0), 1e-3)
    for split in data:
        data[split] = [(s, (x - mu) / sd, y) for s, x, y in data[split]]

    if args.smooth is None:
        args.smooth = 0.15 if args.model == "mstcn" else 0.0
    kw = {} if args.hidden is None else {"hidden": args.hidden}
    if args.model == "mstcn":
        kw.update(stages=args.stages, layers=args.layers)
    model = MODELS[args.model](allx.shape[1], len(classes), **kw).to(device)
    print(f"model {args.model}: {sum(p.numel() for p in model.parameters()):,} parameters,",
          f"smoothing weight {args.smooth}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)

    best, best_state, history = -1.0, None, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y, lengths in batches(data["train"], args.batch, True, rng):
            x, y = x.to(device), y.to(device)
            # MS-TCN: supervise every stage; other models have a single output.
            outs = (model.forward_stages(x, lengths) if hasattr(model, "forward_stages")
                    else [model(x, lengths)])
            loss = 0.0
            for logits in outs:
                loss = loss + loss_fn(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                if args.smooth > 0:
                    loss = loss + args.smooth * smoothing_loss(logits, lengths)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        val = evaluate(predict(model, data["val"], device))
        score = (val["F1@25"] + val["edit"] + val["acc"]) / 3
        history.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 4), **val})
        if score > best:
            best, best_state, best_epoch = score, copy.deepcopy(model.state_dict()), epoch
        print(f"epoch {epoch:3d}  loss {np.mean(losses):.3f}  val acc {val['acc']:.1f}  "
              f"edit {val['edit']:.1f}  F1@25 {val['F1@25']:.1f}  ({time.time() - t0:.0f}s)")

    model.load_state_dict(best_state)
    test = evaluate(predict(model, data["test"], device))
    val = evaluate(predict(model, data["val"], device))

    # Reference point: always predict the most common training class.
    counts = np.bincount(np.concatenate([y[y >= 0] for _, _, y in data["train"]]),
                         minlength=len(classes))
    majority = evaluate([(np.full_like(y, counts.argmax()), y) for _, _, y in data["test"]])

    name = f"seg_{args.target}_{args.model}" + (f"_{args.tag}" if args.tag else "")
    result = {"config": vars(args), "device": device, "classes": len(classes),
              "recordings": {k: len(v) for k, v in data.items()},
              "unseen_class_frames_pct": unseen, "best_epoch": best_epoch,
              "val": val, "test": test, "test_majority_baseline": majority,
              "history": history}
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))
    torch.save({"state_dict": model.state_dict(), "classes": classes,
                "mu": mu, "sd": sd, "config": vars(args)}, runs / f"{name}.pt")
    print(json.dumps({k: result[k] for k in
                      ["classes", "unseen_class_frames_pct", "best_epoch", "val", "test",
                       "test_majority_baseline"]}, indent=2))


if __name__ == "__main__":
    main()
