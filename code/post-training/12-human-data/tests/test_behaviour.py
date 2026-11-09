"""What the chapter claims about rater programs, agreement, kappa, the majority and Dawid-Skene: fast enough for CI."""
import numpy as np
import pytest
from lab import raters as R
from lab.rm_trials import chapter_pairs

PAIRS = chapter_pairs(1)[0]


def test_a_rater_is_right_at_its_stated_rate():
    labels = R.RaterPanel([0.8, 0.6], seed=3).label(PAIRS)
    true = R.truth(PAIRS)
    assert abs((labels[0] == true).mean() - 0.8) < 0.03 and abs((labels[1] == true).mean() - 0.6) < 0.03


def test_agreement_of_independent_raters_is_p_q_plus_complements():
    labels = R.RaterPanel([0.9, 0.8], seed=1).label(PAIRS)
    assert abs(R.agreement(labels[0], labels[1]) - (0.9 * 0.8 + 0.1 * 0.2)) < 0.03


def test_kappa_is_zero_for_a_rater_who_never_flags():
    x = np.array([1] * 7 + [0] * 93, dtype=np.int8)
    assert R.kappa(x, np.zeros(100, dtype=np.int8)) == pytest.approx(0.0)
    assert R.kappa(x, x) == pytest.approx(1.0)


def test_skipped_items_are_left_out_of_agreement():
    x, y = np.array([1, 0, R.SKIP, 1]), np.array([1, R.SKIP, 0, 0])
    assert R.agreement(x, y) == 0.5


def test_majority_of_three():
    labels = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.int8)
    assert R.majority(labels).tolist() == [1, 0, 0]


def test_dawid_skene_finds_the_spammer_and_beats_the_majority():
    labels = R.RaterPanel([0.9, 0.85, 0.5, 0.8, 0.5], seed=2).label(PAIRS)
    conf, prior, post = R.dawid_skene(labels)
    est = R.estimated_accuracy(conf, prior)
    assert abs(est[2] - 0.5) < 0.06 and abs(est[0] - 0.9) < 0.04
    true = R.truth(PAIRS)
    assert (post.argmax(1) == true).mean() >= (R.majority(labels) == true).mean()


def test_dawid_skene_ignores_skipped_labels():
    panel = [R.Rater(0.9), R.Rater(0.8, skip=0.5), R.Rater(0.75)]
    conf, prior, _ = R.dawid_skene(R.RaterPanel(panel, seed=4).label(PAIRS))
    assert abs(R.estimated_accuracy(conf, prior)[1] - 0.8) < 0.05


def test_a_shorter_reader_picks_the_shorter_reply():
    labels = R.RaterPanel([R.Rater(1.0, reads="shorter")], seed=0).label(PAIRS)[0]
    assert (labels == R.shorter_label(PAIRS)).all()


def test_a_copier_repeats_its_source_and_a_drifter_drifts():
    labels = R.RaterPanel([R.Rater(0.9), R.Rater(copies=0), R.Rater(0.9, drift_at=1000, drift_accuracy=0.5)],
                          seed=5).label(PAIRS)
    assert (labels[1] == labels[0]).all()
    true = R.truth(PAIRS)
    assert (labels[2][:1000] == true[:1000]).mean() > 0.85 and abs((labels[2][1000:] == true[1000:]).mean() - 0.5) < 0.05


def test_gold_accuracy_and_split():
    gold = R.gold_split(2000, 0.05, seed=0)
    assert len(gold) == 100 and gold == sorted(set(gold))
    true = R.truth(PAIRS)
    assert R.gold_accuracy(true[None, :], true, gold)[0] == 1.0


def test_biased_labelling_is_wrong_on_a_fixed_tenth_of_the_sums():
    sums = [f"{a}+{b}=?" for a in range(10) for b in range(10)]
    assert sum(R.biased(s) for s in sums) == 10
    labels = R.labelling("bias10", PAIRS, seed=1)
    wrong = labels != R.truth(PAIRS)
    assert all(R.biased(p) == w for (p, *_), w in zip(PAIRS, wrong, strict=True))
