import numpy as np
import pandas as pd

from proctrust.data.dataset import (build_recording, frame_labels,
                                    interpolate_gaps, mask_low_confidence)


def make_poses(T60: int, low: tuple[int, int] | None = None) -> dict:
    """Synthetic 60fps poses: hand 0 moves along x; hand 1 is constant."""
    joints = np.zeros((T60, 2, 21, 3), dtype=np.float32)
    joints[:, 0, :, 0] = np.arange(T60)[:, None]
    conf = np.full((T60, 2), 0.9, dtype=np.float32)
    if low:
        conf[low[0]:low[1], 0] = 0.0
    return {"frame_index": np.arange(T60), "timestamp": np.arange(T60) / 60,
            "joints": joints, "conf": conf}


def test_mask_low_confidence():
    j = np.ones((3, 2, 21, 3), dtype=np.float32)
    c = np.array([[0.9, 0.1], [0.2, 0.9], [0.9, 0.9]])
    out, valid = mask_low_confidence(j, c, 0.5)
    assert valid.tolist() == [[True, False], [False, True], [True, True]]
    assert np.isnan(out[0, 1]).all() and not np.isnan(out[0, 0]).any()


def test_interpolate_short_gap_only():
    T = 10
    j = np.zeros((T, 1, 21, 3), dtype=np.float32)
    j[:, 0, :, 0] = np.arange(T)[:, None]
    valid = np.ones((T, 1), dtype=bool)
    valid[3:5, 0] = False          # short gap, inside
    valid[7:10, 0] = False         # gap reaching the end: not filled
    j[~valid] = np.nan
    out, filled = interpolate_gaps(j, valid, max_gap=2)
    assert np.allclose(out[3:5, 0, 0, 0], [3, 4])   # straight line restored
    assert filled[3:5, 0].all() and not filled[7:, 0].any()
    assert np.isnan(out[7:, 0]).all()


def test_long_gap_not_filled():
    j = np.zeros((10, 1, 21, 3), dtype=np.float32)
    valid = np.ones((10, 1), dtype=bool)
    valid[2:8, 0] = False
    j[~valid] = np.nan
    out, filled = interpolate_gaps(j, valid, max_gap=3)
    assert np.isnan(out[2:8]).all() and not filled.any()


def test_frame_labels_clip_and_overwrite():
    lab = frame_labels(10, [0, 5, 8], [3, 8, 20], [1, 2, 3])
    assert lab.tolist() == [1, 1, 1, -1, -1, 2, 2, 2, 3, 3]


def test_build_recording():
    poses = make_poses(40, low=(10, 14))      # 20 label frames; low conf at 5-6
    coarse = pd.DataFrame({"start": [0, 10], "end": [10, 18], "action_id": [4, 7],
                           "kind": ["disassembly", "assembly"]})
    mistakes = pd.DataFrame({"start": [10, 14], "end": [14, 25],
                             "label": ["correct", "mistake"]})
    rec = build_recording(poses, coarse, mistakes, thr=0.5, max_gap=5)
    assert rec["joints"].shape == (20, 2, 21, 3)
    assert rec["step"][:10].tolist() == [4] * 10
    assert rec["step"][18:].tolist() == [-1, -1]
    assert rec["phase"][0] == 1 and rec["phase"][12] == 2 and rec["phase"][19] == 0
    assert rec["mistake"][9] == -1 and rec["mistake"][10] == 0 and rec["mistake"][19] == 1
    assert not rec["valid"][5, 0] and rec["filled"][5, 0]
    assert not np.isnan(rec["joints"]).any()
    assert int(rec["labels_past_end"]) == 5      # mistake label ends at 25 > 20 frames
