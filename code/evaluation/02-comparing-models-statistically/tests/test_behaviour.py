"""What ch. 2 relies on without a trained model: CI checks this. The template suite's shape, and the statistics of
the steps on synthetic per-task differences: pairing, McNemar, permutation, power, peeking and the corrections."""
import sys
from pathlib import Path

import numpy as np
from lab.evalstats import bh, holm, items_for_power, mcnemar, paired_diff, permutation_test, unpaired_diff

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
from templates import template_suite  # noqa: E402


def test_template_suite_has_144_wordings_of_50_tasks():
    suite = template_suite()
    clusters = [it.meta["cluster"] for it in suite.items]
    assert len(suite.items) == 7200 and len(set(clusters)) == 144
    assert {clusters.count(c) for c in set(clusters)} == {50}
    fams = {it.meta["family"] for it in suite.items}
    assert len(fams) == 6 and all(sum(it.meta["family"] == f for it in suite.items) == 1200 for f in fams)


def counts_vectors(b01=110, b10=68, right=899, wrong=123):  # s03's counts; A scores 0.806
    a = np.array([0] * b01 + [1] * b10 + [1] * right + [0] * wrong, dtype=float)
    b = np.array([1] * b01 + [0] * b10 + [1] * right + [0] * wrong, dtype=float)
    return a, b


def test_paired_beats_unpaired_on_correlated_scores():
    a, b = counts_vectors()
    p, u = paired_diff(b, a), unpaired_diff(b, a)
    assert abs(p.interval.estimate - 0.035) < 1e-12 and p.interval.se < u.interval.se
    assert round(p.statistic, 2) == 3.16
    m = mcnemar(a, b)
    assert (m.b01, m.b10) == (110, 68) and round(m.p, 3) == 0.002
    assert abs(permutation_test(b, a, n=2000, seed=0) - p.p) < 0.002


def test_power_formula_and_items():
    assert items_for_power(1 / 3, 0.03) == 969
    assert items_for_power(0.380, 0.03) < items_for_power(0.519, 0.03)


def test_peeking_inflates_and_corrections_hold():
    rng = np.random.default_rng(0)
    once = peek = 0
    for _ in range(300):
        d = rng.choice([1.0, -1.0, 0.0], size=1000, p=[0.0725, 0.0725, 0.855])
        ps = [paired_diff(d[:n], np.zeros(n)).p for n in range(100, 1001, 100)]
        once += ps[-1] < 0.05
        peek += min(ps) < 0.05
    assert peek > 2 * once
    p = [0.005, 0.022, 0.027, 0.050] + [0.3] * 16
    assert sum(p_ < 0.05 for p_ in p) == 3 and not any(holm(p)) and not any(bh(p))
    assert holm([0.001, 0.2]) == [True, False] and bh([0.01, 0.02, 0.03, 0.9]) == [True, True, True, False]
