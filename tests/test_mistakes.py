import os
from pathlib import Path

import pytest

from proctrust.data.mistakes import (
    canonical_mistake_type, load_mistakes, make_toy_split, parse_sequence_name,
)

SEQ_A = "nusar-2021_action_both_9011-b06b_9011_user_id_2021-02-01_154253"
SEQ_B = "nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345"


def write(dirpath: Path, name: str, rows: list[str]) -> None:
    (dirpath / f"{name}.csv").write_text("\n".join(rows) + "\n")


@pytest.fixture
def annot_dir(tmp_path):
    write(tmp_path, SEQ_A, [
        "100,200,attach,interior,chassis,correct,",
        "200,300,attach,cabin,interior,mistake,worng order",       # typo
        "300,350,interior,cabin,interior,correction,",              # bad verb
        "350,350,attach,cabin,interior,correct,",                   # zero duration
    ])
    write(tmp_path, SEQ_B, [
        "500,700,attach,arm,boom,mistake,shouln't have happened",  # typo
        "650,800,detach,arm,boom,correction,",                      # overlap above
        "800,900,position,figurine,cabin,correct,",                 # valid verb
    ])
    return tmp_path


def test_parse_sequence_name():
    d = parse_sequence_name(SEQ_A)
    assert d["actor"] == "9011" and d["toy"] == "b06b" and d["toy_prefix"] == "b"


def test_parse_rejects_bad_name():
    with pytest.raises(ValueError):
        parse_sequence_name("not_a_sequence")


@pytest.mark.parametrize("remark,expected", [
    ("wrong order", "wrong_order"), ("worng order", "wrong_order"),
    ("wrong position", "wrong_position"),
    ("shouldn't have happened", "unnecessary"), ("shouln't have happened", "unnecessary"),
    ("previous one is a mistake", "consequential"), ("previous is a mistake", "consequential"),
    ("something new", "unknown"),
])
def test_canonical_mistake_type(remark, expected):
    assert canonical_mistake_type("mistake", remark) == expected


def test_non_mistakes_have_no_type():
    assert canonical_mistake_type("correct", "") == "none"


def test_cleaning(annot_dir):
    df, issues = load_mistakes(annot_dir)
    assert len(df) == 7
    a = df[df["seq"] == SEQ_A].set_index("row")
    assert a.loc[1, "mistake_type"] == "wrong_order"
    assert a.loc[2, "verb"] == "detach"            # inferred from correction
    assert set(df["verb"]) <= {"attach", "detach", "position"}
    kinds = " | ".join(issues["issue"])
    assert "non-positive duration" in kinds
    assert "overlaps next segment" in kinds
    assert "unknown verb 'interior' on correction" in kinds
    assert (issues["issue"].str.startswith("non-standard remark")).sum() == 2


def test_relative_position(annot_dir):
    df, _ = load_mistakes(annot_dir)
    a = df[df["seq"] == SEQ_A]
    assert a["rel_pos"].iloc[0] == 0 and a["rel_pos"].iloc[-1] == 1


def test_toy_split_is_disjoint_and_deterministic(annot_dir):
    df, _ = load_mistakes(annot_dir)
    s1, s2 = make_toy_split(df, seed=3), make_toy_split(df, seed=3)
    assert s1 == s2
    assert set(s1) == set(df["toy"])


REAL = Path(os.environ.get(
    "ASSEMBLY101_MISTAKES", "external/assembly101-mistake-detection/annots"))


@pytest.mark.skipif(not REAL.exists(), reason="real annotations not downloaded")
def test_real_data_loads_cleanly():
    df, issues = load_mistakes(REAL)
    assert df["seq"].nunique() == 328
    assert (df.loc[df["label"] == "mistake", "mistake_type"] != "unknown").all()
    assert set(df["label"]) == {"correct", "mistake", "correction"}


def test_parse_flags_mismatched_participant_ids():
    d = parse_sequence_name(
        "nusar-2021_action_both_9065-a17_9095_user_id_2021-02-17_114124")
    assert d["actor"] == "9065" and d["actor_id_mismatch"]
