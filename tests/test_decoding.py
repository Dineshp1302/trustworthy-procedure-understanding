import numpy as np

from proctrust.decoding import decode, log_transition, segment_stats, viterbi


def test_segment_stats_counts_transitions_and_lengths():
    seqs = [np.array([0, 0, 0, 1, 1, -1, -1, 2, 2, 2, 2]),
            np.array([0, 0, 1, 1, 1, 1, 2, 2])]
    st = segment_stats(seqs, 3, alpha=0.0)
    assert st["trans"][0, 1] == 1.0 and st["trans"][1, 2] == 1.0
    assert st["start"][0] == 1.0
    assert np.allclose(st["mean_len"], [2.5, 3.0, 3.0])
    assert np.allclose(np.diag(st["trans"]), 0)


def test_gap_inside_one_step_is_not_a_transition():
    st = segment_stats([np.array([0, 0, -1, 0, 0, 1])], 2, alpha=0.0)
    assert st["trans"][0, 1] == 1.0
    assert st["mean_len"][0] == 2.0            # two runs of length 2


def test_log_transition_rows_sum_to_one():
    st = segment_stats([np.array([0] * 10 + [1] * 5 + [2] * 20)], 3)
    A = np.exp(log_transition(st))
    assert np.allclose(A.sum(axis=1), 1.0)
    assert A[0, 0] > 0.8                       # long steps -> sticky


def test_viterbi_follows_strong_emissions():
    log_e = np.log(np.array([[0.9, 0.1], [0.1, 0.9], [0.1, 0.9]]))
    flat = np.log(np.full((2, 2), 0.5))
    assert viterbi(log_e, flat, np.log([0.5, 0.5])).tolist() == [0, 1, 1]


def test_decoding_removes_flicker():
    probs = np.tile([0.8, 0.2], (40, 1))
    probs[20:40] = [0.2, 0.8]
    probs[[5, 9, 13]] = [0.4, 0.6]             # brief, weak flickers inside step 0
    st = segment_stats([np.array([0] * 20 + [1] * 20)] * 5, 2)
    raw = decode(probs, st, lam=0)
    clean = decode(probs, st, lam=1.0)
    assert (raw[:20] == 1).sum() == 3
    assert clean.tolist() == [0] * 20 + [1] * 20


def test_decoding_respects_learned_order():
    # Training always goes 0 -> 1 -> 2; an ambiguous middle should resolve to 1.
    st = segment_stats([np.array([0] * 10 + [1] * 10 + [2] * 10)] * 20, 3, alpha=0.01)
    probs = np.full((30, 3), 1 / 3)
    probs[:10] = [0.9, 0.05, 0.05]
    probs[20:] = [0.05, 0.05, 0.9]
    probs[10:20] = [0.1, 0.45, 0.45]           # model can't tell 1 from 2
    mid = decode(probs, st, lam=1.0)[10:20]
    assert mid[0] == 1 and (mid == 1).sum() >= 9   # boundary may shift by a frame
