"""lab.driftdetect: the tests are quiet on identical samples and fire on a moved column, the PSI is zero for equal
shares, the classifier test finds a planted shift, and BBSE recovers a pure label shift from a known matrix."""
import numpy as np
import pandas as pd
import pytest
from lab.driftdetect import bbse, classifier_test, confusion, feature_tests, psi, reweight


def frame(rng, n, shift=0.0, mix=(0.5, 0.5)):
    return pd.DataFrame({"x": rng.normal(shift, 1, n), "z": rng.normal(0, 1, n),
                         "c": pd.Categorical(rng.choice(["a", "b"], n, p=mix), categories=["a", "b"])})


def test_feature_tests_and_psi():
    rng = np.random.default_rng(0)
    ref, same, moved = frame(rng, 4_000), frame(rng, 4_000), frame(rng, 4_000, shift=0.5, mix=(0.8, 0.2))
    t0, t1 = feature_tests(ref, same), feature_tests(ref, moved)
    assert list(t0.test) == ["ks", "ks", "chi2"]
    assert (t0.p > 0.001).all() and t1.p["x"] < 1e-6 and t1.p["c"] < 1e-6 and t1.p["z"] > 0.001
    zeros = pd.Series(np.r_[np.zeros(900), np.ones(100)])
    assert psi(zeros, pd.Series(np.r_[np.zeros(800), np.ones(200)])) > 0.05  # a 0/1 column gets two bins
    assert psi(ref.x, ref.x) == pytest.approx(0.0) and psi(ref.x, moved.x) > 0.1 and psi(ref.c, moved.c) > 0.25


def test_classifier_test():
    rng = np.random.default_rng(1)
    ref = frame(rng, 2_000)
    quiet = classifier_test(ref, frame(rng, 2_000), n_perm=200)
    loud = classifier_test(ref, frame(rng, 2_000, shift=1.0), n_perm=200)
    assert quiet["p"] > 0.01 and abs(quiet["auc"] - 0.5) < 0.05
    assert loud["p"] < 0.01 and loud["auc"] > 0.7 and loud["importance"].index[0] == "x"


def test_bbse_and_reweight():
    rng = np.random.default_rng(2)
    n = 200_000
    def sample(rate):
        y = (rng.random(n) < rate).astype(int)
        pred = np.where(y == 1, rng.random(n) < 0.7, rng.random(n) < 0.05).astype(int)
        return pred, y
    pred, y = sample(0.1)
    c = confusion(pred, y)
    assert c.sum() == pytest.approx(1.0) and c[1, 1] == pytest.approx(np.mean((pred == 1) & (y == 1)))
    est = bbse(c, sample(0.3)[0])
    assert est["prior_cur"][1] == pytest.approx(0.3, abs=0.01) and est["prior_cur"].sum() == pytest.approx(1, abs=0.01)
    assert reweight(0.5, 0.1, 0.1) == pytest.approx(0.5) and reweight(0.1, 0.1, 0.5) == pytest.approx(0.5)
