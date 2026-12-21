# proctrust: trustworthy procedural understanding from noisy hand tracking

Can a model watch someone carry out a multi-step procedure, through noisy 3D
hand tracking alone, and tell which step they are on, flag real mistakes, and
say when it is not confident enough to be trusted?

This project studies that question on **Assembly101** (people assembling and
disassembling take-apart toys, with 3D hand poses and annotated mistakes) as a
procedural proxy for lab work: ordered steps, hand-object interaction, noisy
perception, and real human mistakes and corrections.

## Status

| Day | Goal | Status |
|---|---|---|
| 0 | Repo, environment, data access | Done |
| 1 | Load, clean and explore mistake annotations | Done |
| 2 | Hand-pose features + loader | Done |
| 3 | Held-out-toy splits, baseline segmentation | Done |
| 4-7 | Temporal model, order-aware decoding | Next |
| 8-9 | Real vs. cleaned pose noise, robustness curves | |
| 10 | Calibration and abstention | |
| 11 | Mistake detection by type | |
| 12-13 | Demo and write-up | |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Data

| Data | Source | Used for |
|---|---|---|
| Mistake labels (328 assembly sequences) | `git clone https://github.com/assembly-101/assembly101-mistake-detection external/assembly101-mistake-detection` | Mistake detection, step sequences |
| Coarse action labels + official splits | Google Drive folder linked from [assembly101-annotations](https://github.com/assembly-101/assembly101-annotations) | Step segmentation |
| 3D hand poses (`AssemblyPoses.zip`, cleaned) | Assembly101 on Hugging Face (linked from [download-scripts](https://github.com/assembly-101/assembly101-download-scripts)) | Model input |
| Older raw poses (`poses@60fps`) | Same | Real-noise comparison |

Video is not needed. Annotation frame numbers are at 30fps.

## Reproduce Day 1

```bash
python scripts/explore_mistakes.py \
    --annot-dir external/assembly101-mistake-detection/annots --out results
pytest -q
```

Outputs: `results/mistakes_summary.json`, `results/data_quality_issues.csv`,
`results/toy_split.csv`, `results/figures/mistakes_overview.png`.

## Day 1 findings

![overview](results/figures/mistakes_overview.png)

- **Scale.** 328 recordings, 3,964 coarse segments, 48 participants, 101 toys,
  357 distinct actions over 65 objects. Sequences have 3 to 55 segments
  (median 10).
- **Mistakes are common.** 707 segments (18%) are mistakes and 330 are
  corrections; 58% of recordings contain at least one mistake.
- **Most mistakes are unnecessary actions**, not ordering errors: 377
  unnecessary, 163 wrong order, 108 wrong position, 59 consequential
  (caused by an earlier ordering mistake).
- **Timing is a signal.** Median duration is 14.2 s for correct segments,
  4.9 s for mistakes and 2.0 s for corrections.
- **Mistake types happen at different times.** Wrong-order and wrong-position
  mistakes cluster early in a recording; unnecessary actions peak mid-way.
- **The labels are noisy.** 29 data-quality issues, all logged in
  `results/data_quality_issues.csv` rather than silently fixed: 17
  non-standard remarks (typos and phrasing variants), 7 file names with two
  different participant IDs, 3 overlapping segments, 1 wrong verb on a
  correction (inferred as `detach`), 1 zero-length segment.
- **Generalization is hard by construction.** Each toy has only 1 to 7
  recordings, so held-out-toy evaluation (whole toys unseen in training,
  the stand-in for a new protocol) is a demanding test.

## Design choices

- **Never silently fix data.** Cleaning returns an issues table alongside
  the data, and tests pin each rule.
- **Split by toy, not by recording**, so evaluation measures generalization
  to unseen procedures.
- **Assumption to verify:** mistake timestamps use the 30fps frame convention
  of the coarse labels. Check against `coarse_labels` once downloaded.

## Repository layout

```
src/proctrust/data/mistakes.py   loading, cleaning, issue logging, toy split
scripts/explore_mistakes.py      Day 1 statistics and figures
tests/                           unit tests + real-data test (skips if absent)
results/                         generated outputs
docs/PLAN.md                     day-by-day plan
```

## Citation

This project uses the Assembly101 dataset and its mistake-detection annotations.
If you use this work, please cite the original authors:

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

Assembly101 and its annotations are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
This is a non-commercial research project and is not affiliated with or
endorsed by the dataset authors.

## Data, license and citation

This project uses the **Assembly101** dataset (coarse action labels and 3D hand
poses) and its **mistake-detection annotations**. The data is not included in
this repository; download it from the original sources listed under Data.

**License.** Assembly101 and its annotations are licensed by their authors under
the [Creative Commons Attribution-NonCommercial 4.0 International License
(CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/):

- *Attribution*: appropriate credit must be given, with a link to the license and
  an indication of any changes made, in a way that does not suggest the
  licensor endorses the user or the use.
- *NonCommercial*: the material may not be used for commercial purposes.

This is a non-commercial, personal research project. It is not affiliated with
or endorsed by the Assembly101 authors.

**Changes made to the original data.** The raw files are used as downloaded.
This code derives the following from them (nothing derived is redistributed):

- Cleaned mistake labels: free-text remarks with typos mapped to fixed mistake
  types, one unknown verb on a correction row inferred as `detach`, and
  timing problems flagged (every change is logged in
  `results/data_quality_issues.csv`).
- Toy-level train/val/test splits for held-out-toy evaluation.
- Alignment between coarse and mistake labels, and summary statistics.
- 3D hand poses resampled from 60fps to the 30fps label timeline, with
  tracking-confidence summaries; features computed from the poses.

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

The code in this repository is the author's own; the dataset terms above apply
to the data and anything derived from it.
