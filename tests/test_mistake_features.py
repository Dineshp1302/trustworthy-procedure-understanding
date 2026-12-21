import numpy as np
import pandas as pd

from proctrust.mistake_features import OBSERVABLE, context_features, observable_features


def test_context_features_count_repeats_both_ways():
    seg = pd.DataFrame({"start": [0, 10, 20, 30], "verb": ["attach", "detach", "attach", "position"],
                        "this": ["arm", "arm", "arm", "cab"], "that": ["base", "base", "base", "x"],
                        "rel_pos": [0, 1 / 3, 2 / 3, 1], "pos": [0, 1, 2, 3], "n_in_seq": [4] * 4})
    c = context_features(seg)
    assert c["verb_detach"].tolist() == [0, 1, 0, 0]
    assert c["pair_seen_before"].tolist() == [0, 1, 2, 0]
    assert c["pair_seen_after"].tolist() == [2, 1, 0, 0]
    assert c["part_seen_after"].tolist() == [2, 1, 0, 0]


def test_observable_features_basic():
    T = 120
    j = np.zeros((T, 2, 21, 3), dtype=np.float32)
    j[:, 0, :, 0] = np.arange(T)[:, None] * 10.0     # hand 0 moves 10 mm/frame
    j[:, 1, :, 0] = 300.0                             # hand 1 still, 300 mm away at t=0
    filled = np.zeros((T, 2), dtype=bool)
    valid = np.ones((T, 2), dtype=bool)
    probs = np.tile([0.7, 0.3], (T // 6, 1))
    f = observable_features(j, filled, valid, probs, 0, 60, 6, verb_class=0)
    assert set(f) == set(OBSERVABLE)
    assert f["tracked_frac"] == 1.0
    assert np.isclose(f["wrist_speed_max"], 3.0)      # 10 mm/frame = 3 dm/s for hand 0
    assert np.isclose(f["model_conf_mean"], 0.7) and f["model_agree_frac"] == 1.0
    assert f["model_switches_per_s"] == 0.0


def test_observable_features_too_short_is_nan():
    j = np.zeros((10, 2, 21, 3), dtype=np.float32)
    f = observable_features(j, np.zeros((10, 2), bool), np.ones((10, 2), bool), None, 5, 6, 6, None)
    assert all(np.isnan(v) for v in f.values())
