"""lab.evalstats: intervals cover what they claim, tests reject what they should, corrections match their definitions."""
import math

import numpy as np
import pytest
from lab import evalstats as es


def test_naive_interval_is_mean_and_se():
    x = [1, 0, 1, 1, 0, 1, 1, 1]
    iv = es.mean_ci(x)
    se = np.std(x, ddof=1) / math.sqrt(len(x))
    assert iv.estimate == pytest.approx(0.75) and iv.se == pytest.approx(se)
    assert iv.low == pytest.approx(0.75 - 1.959964 * se, abs=1e-6) and iv.method == "normal"
    assert str(iv) == iv.fmt(3) and iv.covers(0.75) and iv.width > 0


def test_singleton_clusters_give_the_naive_se():
    x = np.random.default_rng(0).random(50)
    assert es.clustered_se(x, range(50)) == pytest.approx(es.mean_ci(x).se)


def test_clustered_se_is_wider_when_clusters_share_their_score():
    rng = np.random.default_rng(1)
    cluster_mean = rng.random(20)
    labels = np.repeat(np.arange(20), 10)
    x = (rng.random(200) < cluster_mean[labels]).astype(float)
    assert es.mean_ci(x, clusters=labels).se > 1.5 * es.mean_ci(x).se


def test_clustered_interval_covers_and_naive_does_not():
    rng = np.random.default_rng(2)
    labels = np.repeat(np.arange(30), 10)
    naive = clustered = 0
    for _ in range(400):
        p = np.clip(0.6 + rng.normal(0, 0.25, 30), 0, 1)
        x = (rng.random(300) < p[labels]).astype(float)
        truth = 0.6  # E[p] up to the clipping, which is symmetric about 0.6 here
        naive += es.mean_ci(x).covers(truth)
        clustered += es.mean_ci(x, clusters=labels).covers(truth)
    assert clustered / 400 > 0.9 and naive / 400 < 0.8


def test_wilson_matches_lab_quality():
    from lab.quality import wilson
    iv = es.mean_ci([1] * 7 + [0] * 3, method="wilson")
    assert (iv.low, iv.high) == pytest.approx(wilson(7, 10, es.z_for(0.95))) and iv.method == "wilson"
    with pytest.raises(ValueError):
        es.mean_ci([0.5, 1.0], method="wilson")


def test_paired_beats_unpaired_on_correlated_scores():
    rng = np.random.default_rng(3)
    hard = rng.random(1000)
    a = (rng.random(1000) > hard).astype(float)
    b = np.where(rng.random(1000) < 0.05, 1.0, a)  # b fixes about 5 % of items a misses, and breaks none
    paired, unpaired = es.paired_diff(b, a), es.unpaired_diff(b, a)
    assert paired.interval.estimate == pytest.approx(unpaired.interval.estimate)
    assert paired.interval.se < 0.5 * unpaired.interval.se and paired.p < unpaired.p
    with pytest.raises(ValueError):
        es.paired_diff(a, b[:-1])


def test_mcnemar_counts_and_exact_p():
    from scipy.stats import binomtest
    a = [1, 1, 0, 0, 1, 0, 1, 0, 0, 0]
    b = [1, 0, 1, 1, 1, 1, 1, 1, 0, 1]
    m = es.mcnemar(a, b)
    assert (m.b01, m.b10) == (5, 1)
    assert m.p == pytest.approx(binomtest(1, 6, 0.5).pvalue)
    assert es.mcnemar(a, a).p == 1.0


def test_permutation_test_null_and_effect():
    rng = np.random.default_rng(4)
    a = rng.random(200)
    assert es.permutation_test(a, a + rng.normal(0, 0.01, 200), n=2000) > 0.01
    assert es.permutation_test(a + 0.2, a, n=2000) == pytest.approx(1 / 2001)
    p = es.permutation_test(a, a[::-1], n=2000, clusters=np.arange(200) // 10)
    assert 0 < p <= 1


def test_permutation_rejects_at_about_alpha_under_the_null():
    rng = np.random.default_rng(5)
    rejects = sum(es.permutation_test(rng.random(60), rng.random(60), n=400, seed=s) < 0.05 for s in range(200))
    assert 2 <= rejects <= 20


def test_bootstrap_agrees_with_the_normal_interval():
    rng = np.random.default_rng(6)
    a, b = rng.random(500), rng.random(500)
    boot, normal = es.paired_bootstrap(a, b, n=4000), es.paired_diff(a, b).interval
    assert boot.low == pytest.approx(normal.low, abs=0.01) and boot.high == pytest.approx(normal.high, abs=0.01)
    labels = np.arange(500) // 25
    assert es.paired_bootstrap(a, b, n=2000, clusters=labels).method == "bootstrap"


def test_power_formula_and_items_for_power():
    assert es.power_paired(1.0, 0.0, 100) == pytest.approx(0.05)
    assert es.power_paired(1.0, 0.2, 100) < es.power_paired(1.0, 0.2, 400)
    n = es.items_for_power(1.0, 0.2)
    assert n == 197 and es.power_paired(1.0, 0.2, n) >= 0.8 > es.power_paired(1.0, 0.2, n - 1)
    assert es.mde(1.0, n) == pytest.approx(0.2, rel=0.01)


def test_power_formula_matches_simulation():
    rng = np.random.default_rng(7)
    sims = [es.paired_diff(rng.normal(0.15, 1, 200), np.zeros(200)).p < 0.05 for _ in range(600)]
    assert np.mean(sims) == pytest.approx(es.power_paired(1.0, 0.15, 200), abs=0.06)


def test_holm_matches_lab_verify_and_bh_known_case():
    from lab.verify import holm as verify_holm
    p = [0.01, 0.04, 0.03, 0.005, 0.5]
    assert es.holm(p, alpha=0.05) == verify_holm(np.array(p), alpha=0.05) == [True, False, False, True, False]
    assert es.bh(p, q=0.05) == [True, True, True, True, False]
    assert es.bh([0.2, 0.3], q=0.05) == [False, False]
