
## Poses coverage
- 324 of 328 mistake-labeled recordings have a pose file.
- Missing: 9025-c12a, 9026-b08a (no pose file in the release), and
  9024-b08b (02-23) and 9024-c09b (02-03).
- Participant 9024 assembled b08b and c09b twice (Feb 3 and Feb 23).
  Mistake labels and poses cover *different* sessions of the same toy
  (confirmed by length: c09b labels end at frame 15,355, the other
  c09b session's poses end at 8,798). Recordings must be matched by
  full name including timestamp, never by toy ID alone.
- Pose tracking (9011-b06b): confidence < 0.5 only 0.3-0.5% of the time,
  but in those frames the wrist "moves" 50-68 mm/frame vs 2-3 mm normally
  (physically impossible), so low-confidence frames must be masked.

## Dataset build (Day 3)
- 324 recordings, 39.2 hours; 223 train / 41 val / 60 test (by toy).
  247 have step labels; all have mistake labels. 1.8 GB as .npz (from 22 GB JSON).
- Hands tracked 97.3% of frames; 0.5% filled by interpolation (gaps <= 0.5 s);
  2.2% still unknown after filling.
- 8 recordings have truncated pose files: labels continue 31 s to 9.7 min past
  the end of the poses (e.g. 9054-c01a: 32 s of poses, labels run 8 min longer).
  Rule: usable only if labels end <= 3 s after the poses. Excluded 8 (2.5%):
  9014-c01b, 9015-c10c, 9024-c04c, 9024-c13b, 9026-b04b, 9054-c01a,
  9061-c13d, 9074-a03. Kept 9024-c12c (1.9 s over, rounding).
  To check later: are these complete in the cleaned AssemblyPoses.zip?

## Baselines and compute (Day 3)
- Frame-by-frame MLP (verb, 11 classes, held-out toys): test acc 45.1, edit 22.7,
  F1@25 8.1 vs majority baseline acc 45.0, edit 15.9, F1@25 9.1. A single pose
  frame barely beats guessing; predictions flicker between verbs.
- BiGRU on CPU: 45 min/epoch (sequential model + PyTorch using all 28 node cores
  while the job had 4). Fixed thread count; moved training to GPU via sbatch.
- Explorer GPU driver is 570 (CUDA <= 12.8). Default PyPI PyTorch (CUDA 13.2)
  cannot use it ("driver too old"); installed torch 2.11.0+cu128 instead.
  H200s start fastest; limit is 2 GPU jobs per user on gpu-short.
- BiGRU (verb, H200, 20 epochs, ~5 s/epoch): test acc 70.2, edit 46.8,
  F1@10 38.7, F1@25 35.4, F1@50 24.3 (val similar: generalizes to unseen toys).
  Temporal context turns pose from useless (MLP = majority) into informative.
  Remaining issue: over-segmentation (edit 47) and loose boundaries (F1@50 24).
- BiGRU on actions (verb+object, 186 classes, 20 epochs): test acc 25.0, edit 20.4,
  F1@25 16.2 vs majority acc 12.3. Unseen actions only 3.7% of test time, so the
  gap to verbs (acc 70.2) is mostly that hand motion shows HOW something is
  manipulated, not WHICH object: object identity needs object information
  (e.g. detected object positions), as in the Transfyr setup. Best epoch 18/20,
  still improving -> rerun with 60 epochs.
- Action BiGRU with 60 epochs: best epoch still 18 (test acc 25.0). Train loss
  fell 3.1 -> 0.36 while val acc dropped 26.7 -> 24.4: overfitting, not
  under-training. ~25% is the hands-only ceiling for this model on 186 actions.

## Day 4: MS-TCN and smoothing loss (verb, test = unseen toys, single seed)
- BiGRU: acc 70.2, edit 46.8, F1@25 35.4, F1@50 24.3
- BiGRU + smoothing loss (0.15): acc 72.6, edit 48.3, F1@25 41.3, F1@50 29.6
- MS-TCN (4x10) + smoothing: acc 67.3, edit 48.6, F1@25 39.3, F1@50 26.1
- Ablation: the smoothing loss explains the gain; MS-TCN does not beat the GRU
  on 140-d hand-pose input. Edit ~48 for all: local smoothing is not enough,
  motivating order-aware decoding. Single seeds -> repeat with 3 seeds.
- 3 seeds (test, mean ± std): BiGRU+smooth acc 71.7±0.7, edit 49.9±2.2,
  F1@25 39.8±3.3, F1@50 28.4±3.1 | MS-TCN+smooth acc 69.0±1.1, edit 46.9±1.1,
  F1@25 38.6±0.2, F1@50 25.7±1.3. Tied on F1/val; GRU more accurate on test
  but more seed-sensitive (F1@25 36.0-41.8). Single-seed 41.3 was optimistic.
  Decision: BiGRU + smoothing is the main model; always report 3-seed mean±std.

## Days 6-7: order-aware decoding (learned transitions + durations, Viterbi)
- Strength tuned on val per seed (chose 0.25, 0.25, 0.5). Test, 3 seeds:
  F1@25 39.8±3.3 -> 45.5±3.8, F1@50 28.4±3.1 -> 32.6±4.8, F1@10 +5.5,
  acc unchanged (71.9), edit unchanged (50.5).
- Paired per seed, F1@25 improved +4.4, +5.3, +7.3: consistent gain.
- Stronger decoding lowers edit (e.g. 52.6 -> 38.2 at strength 8): it removes
  spurious fragments but then merges away real short steps. Remaining edit
  errors are wrong/missed steps, not flicker -> need richer input (objects).

## Days 8-9: robustness (test, 3 seeds, decoded)
- Occlusion (each hand hidden in 0.1-2 s bursts), gap fill on:
  acc 71.9 / 70.6 / 68.3 / 65.6 / 56.9 / 34.8 and F1@25 45.5 / 46.0 / 44.0 /
  42.8 / 37.5 / 26.8 at 0 / 5 / 10 / 20 / 30 / 50% hidden. Graceful to ~20%.
- Gap filling (<= 0.5 s) beats no filling at every level, same corruption:
  +0.1-1.3 F1@25, +0.4-2.4 acc, larger with heavier occlusion. Small but free.
- Jitter: F1@25 45.8 / 44.9 / 38.4 / 23.0 at 5 / 10 / 20 / 40 mm.
  Tracker error should stay below ~1 cm (finger joints are 2-4 cm apart).
- Real data: per-recording accuracy vs tracked fraction, Spearman rho = 0.49
  (48 recordings). Worse real tracking -> worse results (could be partly toy
  difficulty).
- Operating envelope: trust when < ~20% hand frames missing and error < ~1 cm.

## Day 10: calibration and abstention (test, 3 seeds; T and threshold fit on clean val)
- Temperatures 1.14-1.70 (raw model overconfident). Clean ECE 8.5 -> 3.0;
  mean confidence 70.6 vs accuracy 71.9.
- Abstention: acc@50% coverage 85.7 (vs 71.9 overall). 85%-target threshold
  from val gives 85.0% acc on test at 54% coverage: transfers to unseen toys.
- 20% occlusion: confidence drops (60.7) with accuracy (65.6); same threshold
  answers 34% of frames at 84.8% acc. 20 mm jitter: 47% at 83.3%.
- 50% occlusion: overconfident (conf 46.4 vs acc 34.8), threshold gives 66.0%
  at 8% coverage. Calibration breaks under severe shift -> add a tracking-
  quality gate (flag recordings with > ~20% hand frames untracked).
- Per-recording mean confidence vs accuracy: Spearman 0.74 (vs 0.49 for
  tracking quality): useful "review this recording" signal.

## Day 11: mistake detection (segments given; test = unseen toys; 19.3% mistakes)
- Duration only: AUROC 66.7, AUPRC 36.6.
- Hands + model (observable): AUROC 84.0, AUPRC 69.2, P 65 / R 58, F1 61.5.
  Recall: unnecessary 82%, wrong order 37%, wrong position 15%.
- Annotation context incl. future: AUROC 96.7 -> LEAKAGE: "same parts handled
  again later" reads the answer from the later correction.
- Context, past only: AUROC 80.4, P 98.6 / R 52.2 = essentially the rule
  "detach during assembly = mistake": catches 97% of unnecessary actions,
  0% of wrong order/position. Precision is inflated because corrections
  (also detaches) are excluded from evaluation.
- Hands + past context: AUROC 86.4, AUPRC 77.0 (best non-leaking).
- Takeaway: "shouldn't have happened" is easy; "right action, wrong time or
  place" needs object identity + protocol knowledge (object positions from CV).
- Classifier is deterministic (std 0 across seeds); per-type recalls rest on
  few test examples (wrong position, consequential) -> treat as rough.
- Demo example 9036-c13b: acc 94.9% but answers only 35% of frames; tracking
  drops out repeatedly (200-350 s, 450-520 s) and confidence stays near the
  threshold: cautious when input is unreliable. Two consecutive unnecessary
  detaches at 270-276 s: 4.5 s one caught (P=0.66), 1.6 s one missed (P=0.07;
  ~8 frames at 5 fps). No false alarms; redo attach after the mistakes scored
  0.42 (below threshold). Step model also missed the 1.6 s detach.
