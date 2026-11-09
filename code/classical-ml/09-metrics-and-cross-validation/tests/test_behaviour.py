"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


P = load("s03_precision")
R = load("s05_roc")
K = load("s07_kfold")
S = load("s09_stratify")


def test_report_on_known_counts():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    guess = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    precision, recall, f1 = P.report(y, guess)
    assert abs(precision - 0.6) < 1e-12
    assert abs(recall - 0.75) < 1e-12
    assert abs(f1 - 2 / 3) < 1e-12


def test_report_catches_swapped_measures():
    def swapped(y, guess):
        recall, precision, f1 = P.report(y, guess)
        return precision, recall, f1

    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    guess = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    assert abs(swapped(y, guess)[0] - 0.6) > 0.1


def test_areas_agree_with_ties():
    y = np.array([1, 0, 1, 0, 1, 0])
    score = np.array([0.9, 0.8, 0.8, 0.3, 0.2, 0.1])
    assert abs(R.auc_pairs(y, score) - 6.5 / 9) < 1e-12
    assert abs(R.auc_trapezoid(y, score) - 6.5 / 9) < 1e-12


def test_row_by_row_walk_gets_ties_wrong():
    y = np.array([1, 0, 1, 0, 1, 0])
    score = np.array([0.9, 0.8, 0.8, 0.3, 0.2, 0.1])
    order = np.argsort(-score, kind="stable")
    fpr = np.r_[0, np.cumsum(1 - y[order]) / 3]
    tpr = np.r_[0, np.cumsum(y[order]) / 3]
    assert abs(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2) - 2 / 3) < 1e-12


def test_pair_count_catches_ties_ignored():
    y = np.array([1, 0, 1, 0, 1, 0])
    score = np.array([0.9, 0.8, 0.8, 0.3, 0.2, 0.1])
    positive, negative = score[y == 1], score[y == 0]
    no_ties = np.mean(positive[:, None] > negative[None, :])
    assert abs(no_ties - R.auc_pairs(y, score)) > 0.05


def test_auc_ignores_prevalence():
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.02).astype(int)
    score = y + rng.normal(size=20000)
    keep = (y == 1) | (rng.random(20000) < 0.1)
    assert abs(R.auc_pairs(y, score) - R.auc_pairs(y[keep], score[keep])) < 0.03


def test_kfold_is_a_partition():
    folds = list(K.kfold(103, 5, 0))
    held = np.concatenate([test for _, test in folds])
    assert sorted(held.tolist()) == list(range(103))
    for train, test in folds:
        assert not set(train.tolist()) & set(test.tolist())


def test_kfold_check_catches_leaky_mutant():
    train, test = next(iter(K.kfold(103, 5, 0)))
    leaky = np.concatenate([train, test[:1]])
    assert set(leaky.tolist()) & set(test.tolist())


def test_stratified_never_leaves_a_fold_empty():
    y = np.zeros(200, dtype=int)
    y[:5] = 1
    for seed in range(20):
        for test in S.stratified(y, 3, seed):
            assert y[test].sum() >= 1


def test_plain_folds_can_leave_a_fold_empty():
    y = np.zeros(200, dtype=int)
    y[:5] = 1
    empty = sum(any(y[test].sum() == 0 for _, test in K.kfold(200, 5, seed)) for seed in range(20))
    assert empty >= 5
