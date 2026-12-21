import numpy as np

from proctrust.robustness import corrupt, observed, occlude


def test_observed_undoes_interpolation():
    j = np.ones((5, 2, 21, 3), dtype=np.float32)
    v = np.ones((5, 2), dtype=bool)
    v[2, 0] = False
    o = observed(j, v)
    assert np.isnan(o[2, 0]).all() and not np.isnan(o[2, 1]).any()


def test_occlusion_hits_target_fraction_in_bursts():
    v = np.ones((3000, 2), dtype=bool)
    out = occlude(v, 0.2, np.random.default_rng(0))
    hidden = (~out).mean(axis=0)
    assert np.all((hidden >= 0.2) & (hidden < 0.25))
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, (~out[:, 0]).astype(int), 0])))[::2]
    assert runs.min() >= 3                      # bursts, not single frames


def test_zero_corruption_is_identity_on_tracked_frames():
    rng = np.random.default_rng(0)
    j = rng.normal(size=(100, 2, 21, 3)).astype(np.float32)
    v = np.ones((100, 2), dtype=bool)
    out, filled = corrupt(j, v, rng, 0.0, 0.0, max_gap=15)
    assert np.allclose(out, j) and not filled.any()


def test_gap_filling_switch():
    j = np.zeros((200, 2, 21, 3), dtype=np.float32)
    v = np.ones((200, 2), dtype=bool)
    on, f_on = corrupt(j, v, np.random.default_rng(1), occlusion=0.1, max_gap=90)
    off, f_off = corrupt(j, v, np.random.default_rng(1), occlusion=0.1, max_gap=0)
    assert f_on.any() and not f_off.any()
    assert np.isnan(off).any() and np.isnan(on).sum() < np.isnan(off).sum()


def test_jitter_changes_visible_joints_only():
    j = np.zeros((50, 2, 21, 3), dtype=np.float32)
    v = np.ones((50, 2), dtype=bool)
    v[10:20, 1] = False
    out, _ = corrupt(j, v, np.random.default_rng(0), jitter_mm=10.0, max_gap=0)
    assert np.isnan(out[10:20, 1]).all()
    assert 5 < np.nanstd(out) < 15
