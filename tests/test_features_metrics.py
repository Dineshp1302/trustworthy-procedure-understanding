import numpy as np
import pytest

from proctrust.features import N_FEATURES, pose_features
from proctrust.metrics import edit_score, evaluate, f1_counts, segments


def test_features_shape_and_no_nan():
    T = 50
    j = np.random.default_rng(0).normal(size=(T, 2, 21, 3)).astype(np.float32) * 100
    j[10:20, 1] = np.nan                           # hand 1 unknown for a while
    filled = np.zeros((T, 2), dtype=bool)
    filled[5, 0] = True
    f = pose_features(j, filled)
    assert f.shape == (T, N_FEATURES)
    assert not np.isnan(f).any()
    known_h1 = f[:, -3]                            # flags: known0, known1, filled0, filled1
    assert known_h1[10:20].sum() == 0 and known_h1[:10].all()
    assert f[5, -2] == 1


def test_hand_shape_is_wrist_relative():
    j = np.zeros((2, 2, 21, 3), dtype=np.float32)
    j[1] += 500                                    # whole hand moves; shape unchanged
    f = pose_features(j, np.zeros((2, 2), dtype=bool))
    assert np.allclose(f[0, :120], f[1, :120])


def test_segments_skip_ignore():
    assert segments(np.array([-1, 1, 1, 2, -1, 2])) == [(1, 1, 3), (2, 3, 4), (2, 5, 6)]


def test_perfect_prediction():
    gt = np.array([0, 0, 1, 1, 1, 2, 2, -1])
    r = evaluate([(gt.copy(), gt)])
    assert r == {"acc": 100.0, "edit": 100.0, "F1@10": 100.0, "F1@25": 100.0, "F1@50": 100.0}


def test_over_segmentation_hurts_edit_not_accuracy_much():
    gt = np.array([0] * 10 + [1] * 10)
    pred = gt.copy()
    pred[4] = 1                                    # one flicker inside the first step
    r = evaluate([(pred, gt)])
    assert r["acc"] == 95.0
    assert r["edit"] == pytest.approx(50.0)        # [0,1,0,1] vs [0,1]: 2 edits / 4


def test_f1_overlap_threshold():
    gt = np.array([0] * 10)
    pred = np.array([0] * 3 + [1] * 7)             # IoU of class-0 segment = 0.3
    assert f1_counts(pred, gt, 0.25) == (1, 1, 0)
    assert f1_counts(pred, gt, 0.50) == (0, 2, 1)


def test_ignored_frames_do_not_count():
    gt = np.array([-1, -1, 0, 0])
    pred = np.array([5, 5, 0, 0])
    assert evaluate([(pred, gt)])["acc"] == 100.0
    assert edit_score(np.where(gt == -1, -1, pred), gt) == 100.0
