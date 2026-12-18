# Plan (Dec 16 - Dec 31)

| Day | Date | Steps | Deliverable |
|---|---|---|---|
| 0 | Dec 16 | Repo, environment, request/download data | Done |
| 1 | Dec 17 | Load, clean, explore mistake labels | Done: results/mistakes_summary.json |
| 2 | Dec 18 | Download coarse labels + AssemblyPoses.zip; verify 30fps assumption; pose loader and features (velocities, inter-hand distance, joint angles) with tests | src/proctrust/data/poses.py |
| 3 | Dec 19 | Held-out-toy splits for segmentation; baseline (per-frame MLP/GRU); F1@{10,25,50}, edit | Baseline numbers |
| 4-5 | Dec 20-21 | Main temporal model (MS-TCN or small transformer); lock architecture | Beats baseline |
| 6-7 | Dec 22-23 | Order-aware decoding using valid orderings learned from correct sequences; evaluate on held-out toys | Alignment comparison |
| - | Dec 24-25 | Buffer | |
| 8 | Dec 26 | Real noise: train on cleaned poses, test on raw poses@60fps (and vice versa); add simulated noise | Real vs. simulated noise |
| 9 | Dec 27 | Robustness sweep | Robustness curves |
| 10 | Dec 28 | Temperature scaling, reliability diagram, abstention coverage curve | Calibration plots |
| 11 | Dec 29 | Mistake detection by type; optional skill-level experiment | Per-type precision/recall |
| 12 | Dec 30 | Streamlit demo | Demo |
| 13 | Dec 31 | Final README | Shareable repo |

Cut order if behind: demo polish -> skill-level experiment -> tuning on Day 5.
Never cut: real-noise comparison, calibration, README.
