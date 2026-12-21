# Trustworthy procedure understanding from noisy hand tracking

Can a system watch someone carry out a multi-step procedure through **3D hand
tracking alone**, tell which step they are on, flag mistakes, and **know when
not to trust itself**?

This project answers that on **Assembly101** (people assembling and
disassembling take-apart toys), used as a stand-in for hands-on lab work:
ordered steps, hand-object manipulation, imperfect tracking, and real human
mistakes. Everything is evaluated on **toys never seen in training**, and
headline numbers are **means over 3 training seeds**.

## Results at a glance

| Question | Answer (test toys) |
|---|---|
| Which step is happening? (11 verbs) | **71.9%** frame accuracy, **F1@25 45.5**, vs 45.0 / 9.1 for always guessing the most common step |
| Does order knowledge help? | Order-aware decoding adds **+5.7 F1@25**, improving every seed (+4.4, +5.3, +7.3) |
| Is confidence honest? | After temperature scaling, calibration error **3.0%** (from 8.5%); confidence 70.6% vs accuracy 71.9% |
| Can it abstain when unsure? | A threshold set on validation for 85% accuracy gives **85.0%** on test, answering 54% of frames |
| Does it notice bad tracking? | With 20% of hand frames hidden, it answers less (34%) and **stays at 84.8%** accuracy |
| Can it flag mistakes? | From hand data alone: **AUPRC 69.2** vs a 19.3% base rate; catches **82%** of unnecessary actions |

**The main finding:** hands reveal *how* something is being manipulated, but
not *what*. Verbs are recognised well (72%), full actions with objects much
less so (25%, 186 classes), and the mistakes that are hard to catch (right
action, wrong time or place) are exactly the ones that need object identity
and protocol knowledge. Combining hand tracking with object positions is the
obvious next step.

<p align="center"><img src="docs/images/demo_mistakes_timeline.png" width="900"></p>

*Demo, test recording 9036-c13b: true steps, model predictions, and the same
predictions greyed out where the model is unsure. The red band marks two
annotated mistakes.*

---

## Contents

1. [Approach](#approach)
2. [Data and what was wrong with it](#data-and-what-was-wrong-with-it)
3. [Step segmentation](#step-segmentation)
4. [Robustness to bad tracking](#robustness-to-bad-tracking)
5. [Calibration and abstention](#calibration-and-abstention)
6. [Mistake detection](#mistake-detection)
7. [Demo](#demo)
8. [Limitations](#limitations)
9. [What I would do with real lab data](#what-i-would-do-with-real-lab-data)
10. [Reproduce](#reproduce)
11. [Data, license and citation](#data-license-and-citation)

## Approach

```mermaid
flowchart LR
    A[3D hand poses<br/>60 fps, 21 joints x 2 hands] --> B[Mask low-confidence hands<br/>fill gaps up to 0.5 s]
    B --> C[140 features per frame<br/>hand shape, wrist motion,<br/>hand distance, known flags]
    C --> D[BiGRU, 3 seeds<br/>+ smoothing loss]
    D --> E[Order-aware decoding<br/>learned step transitions<br/>and durations, Viterbi]
    E --> F[Temperature scaling<br/>+ abstention threshold]
    F --> G[Steps with honest<br/>confidence]
    D --> H[Segment features<br/>motion + model signals]
    H --> I[Mistake classifier]
```

Design rules followed throughout:

- **Split by toy, not by recording**, so test toys are genuinely new procedures.
- **Choose everything on validation** (epochs, decoding strength, temperature,
  thresholds) and touch test only once.
- **Never silently fix data**: every cleaning rule is logged and tested.
- **Report spread, not single runs**: 3 seeds, and paired comparisons where
  they matter.
- **Ablate one thing at a time**, so each gain is attributed correctly.

## Data and what was wrong with it

Assembly101 provides coarse step labels, mistake labels and 3D hand poses.
The usable set after cleaning: **324 recordings, 39.2 hours**, split by toy
into 223 train / 41 val / 60 test recordings (165 / 29 / 48 with step labels).

Problems found and how they were handled (details in `docs/notes.md`):

| Finding | Handling |
|---|---|
| 29 issues in the mistake labels: typos in mistake types, a wrong verb, overlapping and zero-length segments, file names with two participant IDs | Normalised and logged in `results/data_quality_issues.csv`, each rule unit-tested |
| The two label sources disagree on the object in 13% of matched segments | Mostly vocabulary (toy-specific "crane arm" vs generic "turntable top"), not errors; documented |
| 11% of mistake segments do not line up with any step segment | Step annotators merged short steps, including corrections, into one |
| Hand positions are recorded even when tracking confidence is 0; in those frames the wrist "moves" 50-68 mm per frame vs 2-3 mm normally (physically impossible) | Hands below 0.5 confidence are masked; gaps up to 0.5 s interpolated; the model sees "known" flags |
| 8 recordings have truncated pose files (labels run 31 s to 9.7 min past the end) | Excluded (2.5%) by a rule: labels may end at most 3 s after the poses |
| One participant assembled two toys twice; labels and poses cover different sessions | Recordings always matched by full name including timestamp, never by toy |

After masking, hands are tracked in 97.3% of frames, 0.5% are filled by
interpolation, and **2.2% remain unknown**: the partial-observability problem
the models have to live with.

## Step segmentation

Predict one of 11 verbs (attach, detach, screw, inspect, ...) for every frame
at 5 fps. Metrics: frame accuracy, edit score (is the order of steps right?)
and F1@k (are step segments found with at least k% overlap?).

| Model (test toys) | Acc | Edit | F1@10 | F1@25 | F1@50 |
|---|---|---|---|---|---|
| Always guess the most common verb | 45.0 | 15.9 | 11.5 | 9.1 | 2.3 |
| MLP, one frame at a time | 45.1 | 22.7 | 9.9 | 8.1 | 3.0 |
| BiGRU, whole sequence (1 seed) | 70.2 | 46.8 | 38.7 | 35.4 | 24.3 |
| MS-TCN + smoothing loss (3 seeds) | 69.0 ± 1.1 | 46.9 ± 1.1 | 40.9 ± 0.5 | 38.6 ± 0.2 | 25.7 ± 1.3 |
| BiGRU + smoothing loss (3 seeds) | 71.7 ± 0.7 | 49.9 ± 2.2 | 43.3 ± 2.3 | 39.8 ± 3.3 | 28.4 ± 3.1 |
| **+ order-aware decoding (3 seeds)** | **71.9 ± 0.8** | **50.5 ± 4.0** | **48.8 ± 3.5** | **45.5 ± 3.8** | **32.6 ± 4.8** |

What the comparisons show:

- **Time is what makes hand poses informative.** A single frame is useless
  (the MLP ties with guessing); the same input over time reaches 70%.
- **The smoothing loss, not the architecture, explains the gain.** Adding it
  to the same BiGRU improved every metric; MS-TCN (built for rich video
  features) did not beat the BiGRU on 140-d pose input, and they are tied
  within the seed spread on F1.
- **Order-aware decoding** (step transitions and durations learned from
  training recordings, applied with Viterbi) adds about 5 F1 points. Edit
  score does not improve: stronger decoding starts merging away real short
  steps, so the remaining errors are wrong or missed steps, not flicker.
- **Verbs generalise, objects do not.** On the 186 verb + object actions, the
  same model reaches only 25.0% accuracy (F1@25 16.2; guessing 12.3%), and
  longer training only overfits. Unseen actions explain little (3.7% of test
  time): the hands simply do not show which part is being held.

Compute note: a BiGRU epoch took 45 minutes on 4 CPUs and 5 seconds on one
H200. The cluster's driver supports CUDA 12.8, so the default PyPI PyTorch
(CUDA 13.2) could not use the GPU; the cu128 build was needed.

## Robustness to bad tracking

Test recordings were degraded in controlled ways and run through the same
pipeline: **occlusion** (each hand hidden in 0.1-2 s bursts) and **jitter**
(Gaussian noise on joints).

<p align="center"><img src="results/figures/robustness.png" width="900"></p>

| Each hand's frames hidden | 0% | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|
| Accuracy | 71.9 | 70.6 | 68.3 | 65.6 | 56.9 | 34.8 |
| F1@25 | 45.5 | 46.0 | 44.0 | 42.8 | 37.5 | 26.8 |

- **Graceful up to about 20% occlusion**, then a steep drop.
- **Gap filling helps a little, every time**: same corruption, filling on vs
  off, +0.1 to +1.3 F1@25 at every level, growing with heavier occlusion.
- **Jitter is harmless up to 10 mm** (F1@25 44.9) and damaging from 20 mm
  (38.4) to 40 mm (23.0). Finger joints are 2-4 cm apart, so the tracker
  should stay **below about 1 cm** of error.
- **Real tracking quality matters**: per-recording accuracy correlates with
  how well hands were actually tracked (Spearman 0.49, 48 recordings).

## Calibration and abstention

<p align="center"><img src="results/figures/calibration.png" width="900"></p>

Temperature and an abstention threshold (for 85% accuracy) were fitted on
clean validation data, then applied unchanged to test:

| Test condition | Accuracy | Mean confidence | Calibration error | Frames answered | Accuracy when answering |
|---|---|---|---|---|---|
| Clean | 71.9 | 70.6 | 3.0 | 54% | **85.0** |
| 20% occlusion | 65.6 | 60.7 | 5.5 | 34% | **84.8** |
| 20 mm jitter | 65.0 | 67.0 | 4.1 | 47% | **83.3** |
| 50% occlusion | 34.8 | 46.4 | 12.4 | 8% | 66.0 |

- The raw models were overconfident (temperatures 1.14-1.70); one number fixes
  it on clean data.
- Answering only on the most confident half of frames raises accuracy from
  71.9% to 85.7%.
- Under moderate degradation the model **knows it is struggling**: confidence
  drops with accuracy, so the same threshold answers less often and keeps its
  promise.
- Under **severe** degradation it is **overconfident** (46% confidence, 35%
  accuracy), the known failure of calibration under large shift. This is why a
  separate gate is needed: flag recordings with more than ~20% of hand frames
  untracked, the envelope found in the robustness tests.
- Per recording, mean confidence predicts accuracy (Spearman **0.74**),
  better than tracking quality alone: a useful "review this one" signal.

## Mistake detection

Given each assembly segment, predict whether it is a mistake (19.3% of test
segments). Corrections are set aside. A gradient-boosted classifier is
trained on training toys per feature group; its threshold is chosen on
validation.

<p align="center"><img src="results/figures/mistake_detection.png" width="900"></p>

| Features (test toys) | AUROC | AUPRC | Precision | Recall | Unnecessary | Wrong order | Wrong position |
|---|---|---|---|---|---|---|---|
| Duration only | 66.7 | 36.6 | 31.3 | 38.2 | 58% | 17% | 15% |
| **Hands + model** (observable) | **84.0** | **69.2** | 65.3 | 58.1 | 82% | **37%** | 15% |
| Annotation context, past only | 80.4 | 70.6 | 98.6 | 52.2 | 97% | 0% | 0% |
| Hands + past context | **86.4** | **77.0** | 97.3 | 53.7 | 99% | 3% | 0% |
| *Annotation context incl. future (leaks)* | *96.7* | *88.0* | | | | | |

- **Observable hand data carries real signal**: 3.6x the base rate in AUPRC,
  and the only features that catch some ordering mistakes (37%).
- **The 96.7 AUROC is leakage.** "Is the same pair of parts handled again
  later?" reads the answer from the later correction. Restricting context to
  the past drops it to 80.4.
- **Past context is essentially one rule**: *detaching during an assembly is
  a mistake*. It catches unnecessary actions almost perfectly and nothing
  else. Its precision is inflated because corrections, also detaches, are
  excluded from evaluation.
- **"Should not have happened" is easy; "right action, wrong time or place"
  is not.** Catching the second kind needs to know which parts are involved
  and what the procedure expects next.

Caveats: segment boundaries are given (oracle segmentation), the classifier
is deterministic so seeds do not vary, and some mistake types have few test
examples.

## Demo

A Streamlit app shows, for any test recording: the step timeline (true,
predicted, and with abstention), confidence and tracking quality over time,
and each segment's mistake probability.

**Confidence and tracking quality** (9036-c13b): confidence drops where hand tracking drops out.

![confidence](docs/images/demo_mistakes_confidence.png)

**Mistake flags** for the same recording:

![mistakes](docs/images/demo_mistakes_table.png)

In 9036-c13b, frame accuracy is 94.9% but the model answers only 35% of
frames: hand tracking drops out repeatedly and confidence stays near the
threshold. Of two consecutive unnecessary detaches, the 4.5 s one is caught
(P = 0.66) and the 1.6 s one is missed (P = 0.07, about 8 frames at 5 fps),
with no false alarms.

## Limitations

- **Assembly is a proxy for lab work.** Toys have rigid parts and clear
  steps; lab protocols involve liquids, small volumes and instruments whose
  state matters.
- **Hands only.** No object positions or video, which caps action and
  mistake recognition, as the results show.
- **Oracle segments for mistakes.** A deployed system would also have to find
  the segment boundaries.
- **Small test set**: 48 recordings with step labels; per-type mistake
  numbers rest on few examples.
- **Simulated degradation.** Occlusion and jitter are synthetic; real tracker
  failures (e.g. hand swaps) may look different.
- **Older pose release.** The `poses@60fps` files were used; the cleaned
  release may fix the 8 truncated recordings.

## What I would do with real lab data

- **Fuse hands with object positions** from detection and tracking: the
  missing piece for actions, wrong-position and wrong-order mistakes.
- **Use the written protocol as the structure** for decoding, instead of
  transitions learned from recordings, and score deviations against it.
- **Keep the trust layer**: calibration on held-out sessions, abstention, and
  a tracking-quality gate, with per-session confidence to route review.
- **Measure the operating envelope on real sensor failures** (occlusion by
  equipment, gloves, multiple people) and set alerts from it.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
# GPU: install a PyTorch build matching your driver, e.g. CUDA 12.8:
pip install torch --index-url https://download.pytorch.org/whl/cu128
pytest -q
```

Data (not redistributed; see below): clone
`assembly-101/assembly101-mistake-detection` into `external/`, download the
coarse annotations into `data/raw/coarse-annotations/`, and the `poses@60fps`
files from the Assembly101 Hugging Face release into `data/raw/`.

| Step | Command |
|---|---|
| Explore and clean mistake labels | `python scripts/explore_mistakes.py --annot-dir external/assembly101-mistake-detection/annots` |
| Compare label sources | `python scripts/compare_labels.py --coarse-dir data/raw/coarse-annotations --mistake-dir external/assembly101-mistake-detection/annots` |
| Check tracking quality | `python scripts/inspect_poses.py --pose-dir "data/raw/poses@60fps" --coarse-dir data/raw/coarse-annotations` |
| Build training data | `python scripts/build_dataset.py --pose-dir "data/raw/poses@60fps" --coarse-dir data/raw/coarse-annotations --mistake-dir external/assembly101-mistake-detection/annots` |
| Train (3 seeds) | `for s in 1 2 3; do sbatch slurm/train.sbatch gru verb --epochs 40 --smooth 0.15 --seed $s --tag s$s; done` |
| Order-aware decoding | `python scripts/decode_segmentation.py --names seg_verb_gru_s1 seg_verb_gru_s2 seg_verb_gru_s3` |
| Robustness | `python scripts/robustness.py --names seg_verb_gru_s1 seg_verb_gru_s2 seg_verb_gru_s3` |
| Calibration | `python scripts/calibration.py --names seg_verb_gru_s1 seg_verb_gru_s2 seg_verb_gru_s3` |
| Mistake detection | `python scripts/mistake_detection.py` |
| Demo | `python scripts/export_demo.py && streamlit run demo/app.py` |

On an Open OnDemand cluster, start Streamlit **without**
`--server.baseUrlPath` and open `https://<ondemand-host>/rnode/<node>/<port>/`.

```
src/proctrust/
  data/mistakes.py, coarse.py, poses.py, dataset.py   loading, cleaning, dataset build
  features.py          140-d per-frame pose features
  models.py            MLP, BiGRU, MS-TCN, smoothing loss
  metrics.py           accuracy, edit, F1@k
  decoding.py          learned transitions + Viterbi
  robustness.py        occlusion and jitter
  calibration.py       ECE, temperature scaling, abstention
  mistake_features.py  per-segment features
scripts/               one script per experiment
slurm/                 GPU / CPU job scripts
demo/app.py            Streamlit demo
tests/                 unit tests
docs/notes.md          day-by-day lab notebook with every finding
```

## Data, license and citation

This project uses the **Assembly101** dataset (coarse action labels and 3D
hand poses) and its **mistake-detection annotations**. The data is not
included in this repository; download it from the original sources.

**License.** Assembly101 and its annotations are licensed by their authors
under the [Creative Commons Attribution-NonCommercial 4.0 International
License (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/):

- *Attribution*: appropriate credit must be given, with a link to the license
  and an indication of any changes made, in a way that does not suggest the
  licensor endorses the user or the use.
- *NonCommercial*: the material may not be used for commercial purposes.

This is a non-commercial, personal research project. It is not affiliated
with or endorsed by the Assembly101 authors.

**Changes made to the original data.** The raw files are used as downloaded.
This code derives the following from them; nothing derived is redistributed,
apart from aggregate results and a few illustrative demo screenshots:

- Cleaned mistake labels: free-text remarks with typos mapped to fixed mistake
  types, one unknown verb on a correction row inferred as `detach`, and timing
  problems flagged (all logged in `results/data_quality_issues.csv`).
- Toy-level train/val/test splits for held-out-toy evaluation.
- Alignment between coarse and mistake labels, and summary statistics.
- 3D hand poses resampled from 60 fps to the 30 fps label timeline, with
  low-confidence hands masked and short gaps interpolated; per-frame features.
- Model predictions, confidence scores, corrupted test variants for
  robustness tests, and per-segment mistake features.

**Citation.** If you use this work, please cite the original authors:

```bibtex
@article{sener2022assembly101,
    title = {Assembly101: A Large-Scale Multi-View Video Dataset for Understanding Procedural Activities},
    author = {F. Sener and D. Chatterjee and D. Shelepov and K. He and D. Singhania and R. Wang and A. Yao},
    journal = {CVPR 2022},
}

@article{ding2023every,
    title = {Every Mistake Counts in Assembly},
    author = {Ding, Guodong and Sener, Fadime and Ma, Shugao and Yao, Angela},
    journal = {arXiv preprint arXiv:2307.16453},
    year = {2023}
}
```

The code in this repository is the author's own; the dataset terms above
apply to the data and anything derived from it.
