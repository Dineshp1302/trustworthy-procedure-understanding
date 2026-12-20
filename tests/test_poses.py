import json

import numpy as np
import pytest

from proctrust.data.poses import (confidence_summary, load_pose_json,
                                  low_conf_runs, to_label_rate)


def hand(offset: float) -> list[list[float]]:
    return [[offset + j, offset + 2 * j, offset + 3 * j] for j in range(21)]


@pytest.fixture
def pose_file(tmp_path):
    frames = []
    for i in range(6):
        fr = {"frame_index": i, "timestamp": 100 + i / 60,
              "landmarks": {"0": hand(i), "1": hand(100 + i)},
              "tracking_confidence": {"0": 0.9, "1": 0.0 if i < 2 else 0.8}}
        frames.append(fr)
    del frames[3]["landmarks"]["1"]          # a frame with one hand missing
    del frames[4]["tracking_confidence"]     # a frame with no confidence at all
    frames = [frames[1], frames[0]] + frames[2:]   # out of order on purpose
    f = tmp_path / "rec.json"
    f.write_text(json.dumps(frames))
    return f


def test_shapes_and_order(pose_file):
    p = load_pose_json(pose_file)
    assert p["joints"].shape == (6, 2, 21, 3)
    assert p["conf"].shape == (6, 2)
    assert list(p["frame_index"]) == [0, 1, 2, 3, 4, 5]
    assert p["joints"][2, 0, 1].tolist() == [3.0, 4.0, 5.0]


def test_missing_hand_is_nan_and_missing_conf_is_zero(pose_file):
    p = load_pose_json(pose_file)
    assert np.isnan(p["joints"][3, 1]).all()
    assert not np.isnan(p["joints"][3, 0]).any()
    assert p["conf"][4].tolist() == [0.0, 0.0]


def test_to_label_rate_takes_every_second_frame(pose_file):
    lr = to_label_rate(load_pose_json(pose_file))
    assert list(lr["frame_index"]) == [0, 2, 4]
    assert list(lr["label_frame"]) == [0, 1, 2]
    assert lr["joints"].shape[0] == 3


def test_low_conf_runs():
    c = np.array([0.9, 0.1, 0.2, 0.9, 0.0, 0.9])
    assert low_conf_runs(c, 0.5) == [(1, 3), (4, 5)]
    assert low_conf_runs(np.array([0.1, 0.1]), 0.5) == [(0, 2)]


def test_confidence_summary(pose_file):
    s = confidence_summary(load_pose_json(pose_file)["conf"], fps=60, thr=0.5)
    assert s["hand1_low_frac"] == pytest.approx(3 / 6, abs=1e-3)
    assert s["hand1_dropouts"] == 2           # frames 0-1 and frame 4
    assert s["both_low_frac"] == pytest.approx(1 / 6, abs=1e-3)
