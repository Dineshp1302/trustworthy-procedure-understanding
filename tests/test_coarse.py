import sys
from pathlib import Path

import pytest

from proctrust.data.coarse import load_coarse, load_split_lists, parse_coarse_file
from proctrust.data.mistakes import load_mistakes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_labels import iou, match_segments  # noqa: E402

SEQ = "nusar-2021_action_both_9011-b06b_9011_user_id_2021-02-01_154253"

# First five coarse rows of 9011-b06b, exactly as printed on the cluster.
COARSE_ROWS = [
    "000002833\t000003156\tattach interior",
    "000003156\t000004607\tattach wheel",
    "000004607\t000005151\tattach turntable top",
    "000005151\t000005613\tattach hook",
    "000005613\t000006110\tattach crane arm",
]
# Matching rows from the mistake file for the same recording.
MISTAKE_ROWS = [
    "2833,3156,attach,interior,chassis,correct,",
    "3156,4607,attach,wheel,chassis,correct,",
    "4607,5151,attach,arm,turntable top,correct,",
    "5151,5613,attach,hook,arm,correct,",
    "5613,6110,attach,turntable top,chassis,correct,",
]
ACTIONS = """action_id,verb_id,noun_id,action_cls,verb_cls,noun_cls
0,0,1,attach interior,attach,interior
1,0,2,attach wheel,attach,wheel
2,0,3,attach turntable top,attach,turntable top
3,0,4,attach hook,attach,hook
4,0,5,attach crane arm,attach,crane arm
5,1,6,attempt to screw chassis,attempt to screw,chassis
"""


@pytest.fixture
def coarse_dir(tmp_path):
    labels = tmp_path / "coarse_labels"
    labels.mkdir()
    (labels / f"assembly_{SEQ}.txt").write_text("\n".join(COARSE_ROWS) + "\n")
    (labels / f"disassembly_{SEQ}.txt").write_text(
        "000010000\t000010500\tattempt to screw chassis\n")
    (tmp_path / "actions.csv").write_text(ACTIONS)
    splits = tmp_path / "coarse_splits"
    splits.mkdir()
    (splits / "train_coarse_assembly.txt").write_text(
        f"assembly_{SEQ}.txt\tshared\tb06b\tcrane\n")
    return tmp_path


@pytest.fixture
def mistake_dir(tmp_path):
    d = tmp_path / "annots"
    d.mkdir()
    (d / f"{SEQ}.csv").write_text("\n".join(MISTAKE_ROWS) + "\n")
    return d


def test_parse_handles_multiword_actions(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("000000010 000000020 attempt to screw chassis\nbroken line\n")
    seg, bad = parse_coarse_file(f)
    assert seg.loc[0, "action"] == "attempt to screw chassis"
    assert seg.loc[0, "start"] == 10 and bad == ["broken line"]


def test_load_coarse_maps_verbs_and_nouns(coarse_dir):
    df, issues = load_coarse(coarse_dir, kind="assembly")
    assert len(df) == 5 and set(df["seq"]) == {SEQ}
    assert df.loc[2, "noun"] == "turntable top" and df.loc[2, "verb"] == "attach"
    assert issues.empty


def test_kinds_are_kept_separate(coarse_dir):
    dis, _ = load_coarse(coarse_dir, kind="disassembly")
    assert len(dis) == 1 and dis.loc[0, "verb"] == "attempt to screw"


def test_unknown_action_is_flagged(coarse_dir):
    (coarse_dir / "coarse_labels" / f"assembly_{SEQ}.txt").write_text(
        "000000001\t000000002\tattach mystery part\n")
    _, issues = load_coarse(coarse_dir, kind="assembly")
    assert "action not in actions.csv" in set(issues["issue"])


def test_split_lists(coarse_dir):
    s = load_split_lists(coarse_dir, kind="assembly")
    assert s["train"] == {SEQ}


def test_iou():
    assert iou(0, 10, 0, 10) == 1.0
    assert iou(0, 10, 10, 20) == 0.0
    assert iou(0, 10, 5, 15) == pytest.approx(5 / 15)


def test_match_reproduces_real_example(coarse_dir, mistake_dir):
    coarse, _ = load_coarse(coarse_dir, kind="assembly")
    mis, _ = load_mistakes(mistake_dir)
    m = match_segments(mis, coarse)
    assert m["exact_boundaries"].all()
    assert m["verb_agrees"].all()
    # Rows 0, 1 and 3 agree on the moved object; rows 2 and 4 name a different one.
    assert list(m["object_agreement"]) == [
        "noun = this", "noun = this", "noun = that", "noun = this", "different object"]
