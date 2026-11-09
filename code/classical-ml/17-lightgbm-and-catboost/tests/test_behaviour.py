"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


HI = load("s01_histogram")
SU = load("s02_subtraction")
GO = load("s05_goss")
EF = load("s07_bundling")
TS = load("s10_greedy_ts")
OT = load("s11_other_ts")
OR = load("s12_ordered_ts")


def mutant(step, old, new, name):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8").split("\n\nif __name__")[0]
    assert source.count(old) == 1, old
    space = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), "mutant", "exec"), space)
    return space[name]


def first_round(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (x + rng.normal(0, 0.7, n) > 0.3).astype(float)
    return x, 0.5 - y, np.full(n, 0.25)


def test_histogram_with_one_bin_per_value_is_exact():
    x, g, h = first_round()
    x = np.round(x, 1)  # few distinct values
    edges = (np.unique(x)[:-1] + np.unique(x)[1:]) / 2
    assert abs(HI.best_from_histogram(x, g, h, edges)[0] - HI.best_exact(x, g, h)[0]) < 1e-9


def test_histogram_never_beats_exact():
    x, g, h = first_round()
    for bins in (4, 15, 63):
        assert HI.best_from_histogram(x, g, h, HI.bin_edges(x, bins))[0] <= HI.best_exact(x, g, h)[0] + 1e-9


def test_subtraction_reads_at_most_half_and_matches():
    rng = np.random.default_rng(1)
    B = rng.integers(0, 8, size=(400, 3))
    y = (B[:, 0] + rng.integers(0, 3, 400) > 5).astype(float)
    visits = {"naive": 0, "subtraction": 0, "equal": 0, "splits": 0}
    rows = np.arange(400)
    SU.grow(B, 0.5 - y, np.full(400, 0.25), rows, SU.histograms(B, 0.5 - y, np.full(400, 0.25), rows, 8), 3, 8,
            visits)
    assert visits["splits"] > 0 and visits["equal"] == visits["splits"]
    assert visits["subtraction"] <= visits["naive"] / 2


def test_mutant_building_the_larger_child_is_caught():
    grow = mutant("s02_subtraction", "visits[\"subtraction\"] += len(small)", "visits[\"subtraction\"] += len(large)",
                  "grow")
    rng = np.random.default_rng(1)
    B = rng.integers(0, 8, size=(400, 3))
    y = (B[:, 0] > 5).astype(float)
    visits = {"naive": 0, "subtraction": 0, "equal": 0, "splits": 0}
    rows = np.arange(400)
    g, h = 0.5 - y, np.full(400, 0.25)
    grow(B, g, h, rows, SU.histograms(B, g, h, rows, 8), 2, 8, visits)
    assert visits["subtraction"] > visits["naive"] / 2


def test_goss_keeps_the_top_and_weights_the_rest():
    g = np.random.default_rng(0).normal(size=1000)
    used, w = GO.goss(g, 0.1, 0.2, np.random.default_rng(1))
    top = np.argsort(-np.abs(g))[:100]
    assert set(top) <= set(used) and len(used) == 300
    assert np.allclose(w[top], 1.0) and np.allclose(w[np.setdiff1d(used, top)], 0.9 / 0.2)


def test_goss_estimate_unbiased_on_the_rest():
    g = np.random.default_rng(0).normal(size=2000)
    rest = np.argsort(-np.abs(g))[200:]
    est = []
    for s in range(400):
        used, w = GO.goss(g, 0.1, 0.1, np.random.default_rng(s))
        drawn = np.setdiff1d(used, np.argsort(-np.abs(g))[:200])
        est.append((g[drawn] * w[drawn]).sum())
    assert abs(np.mean(est) - g[rest].sum()) < 3 * np.std(est) / np.sqrt(400)


def test_mutant_unweighted_goss_is_caught():
    goss = mutant("s05_goss", "w[drawn] = (1 - a) / b", "w[drawn] = 1.0", "goss")
    g = np.random.default_rng(0).normal(size=2000) + 0.3
    rest = np.argsort(-np.abs(g))[200:]
    est = []
    for s in range(200):
        used, w = goss(g, 0.1, 0.1, np.random.default_rng(s))
        drawn = np.setdiff1d(used, np.argsort(-np.abs(g))[:200])
        est.append((g[drawn] * w[drawn]).sum())
    assert abs(np.mean(est) - g[rest].sum()) > 10 * np.std(est) / np.sqrt(200)


def test_exclusive_columns_make_one_bundle():
    F = np.eye(6)[np.random.default_rng(0).integers(0, 6, 300)]
    assert len(EF.greedy_bundles(F)) == 1
    F[0, :] = 1  # one row where every column is non-zero
    assert len(EF.greedy_bundles(F)) == 6 and len(EF.greedy_bundles(F, 15)) == 1


def test_greedy_statistic_of_a_singleton_is_its_label():
    ids = np.array([0, 1, 1, 2])
    y = np.array([1.0, 0.0, 1.0, 0.0])
    ts = TS.greedy_ts(ids, y, ids, a=1.0)
    assert np.allclose(ts[[0, 3]], [(1 + 0.5) / 2, (0 + 0.5) / 2])


def test_leave_one_out_inverts_a_constant_column():
    y = np.random.default_rng(0).integers(0, 2, 200).astype(float)
    loo = OT.leave_one_out_ts(np.zeros(200, dtype=int), y)
    assert roc_auc_score(y, loo) == 0.0


def test_ordered_statistic_sees_only_earlier_rows():
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 5, 100)
    y = rng.integers(0, 2, 100).astype(float)
    ts = OR.ordered_ts(ids, y, seed=3)
    order = np.random.default_rng(3).permutation(100)
    for position, i in enumerate(order):
        earlier = order[:position][ids[order[:position]] == ids[i]]
        assert abs(ts[i] - (y[earlier].sum() + y.mean()) / (len(earlier) + 1)) < 1e-12


def test_mutant_ordered_including_self_is_caught():
    ordered = mutant("s12_ordered_ts",
                     "        out[i] = (sums.get(k, 0.0) + a * p) / (counts.get(k, 0) + a)\n"
                     "        sums[k] = sums.get(k, 0.0) + y[i]\n        counts[k] = counts.get(k, 0) + 1",
                     "        sums[k] = sums.get(k, 0.0) + y[i]\n        counts[k] = counts.get(k, 0) + 1\n"
                     "        out[i] = (sums.get(k, 0.0) + a * p) / (counts.get(k, 0) + a)", "ordered_ts")
    ids = np.arange(300)  # all singletons
    y = np.random.default_rng(0).integers(0, 2, 300).astype(float)
    assert roc_auc_score(y, ordered(ids, y)) == 1.0
    assert roc_auc_score(y, OR.ordered_ts(ids, y)) == 0.5
