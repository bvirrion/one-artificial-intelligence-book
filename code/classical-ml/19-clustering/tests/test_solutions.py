"""Every numerical answer in the solutions file, recomputed."""
import contextlib
import importlib.util
import io
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
EX = HERE / "exercises"
sys.path.insert(0, str(EX))
sys.path.insert(0, str(HERE / "steps"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def test_lloyd_by_hand():
    labels, first, centres, history = load("lloyd_by_hand").main()
    assert labels == [0, 0, 1, 1, 1] and first == 60.0 and centres == [1.0, 8.0] and history == [60.0, 18.75, 10.0]
    x = np.array([0, 1, 2, 6, 10.0])
    cuts = {i: ((x[:i] - x[:i].mean()) ** 2).sum() + ((x[i:] - x[i:].mean()) ** 2).sum() for i in range(1, 5)}
    assert cuts[3] == 10.0 and sorted(cuts.values())[1] == 20.75


def test_scale_first():
    assert load("scale_first").main() == (0.64, 0.95)


def test_ari_chance():
    renamed, mean, worst, rand = load("ari_chance").main()
    assert (renamed, mean, worst, rand) == (1.0, 0.0001, 0.0178, 0.557)
    p = 99 / 299
    assert round(p, 3) == 0.331 and round(p**2 + (1 - p) ** 2, 3) == 0.557


def test_mean_is_best():
    assert load("mean_is_best").main() == (39.559004, 39.559004)


def test_choose_k():
    assert load("choose_k").main() == ((3, 13.58, 3), (4, 3.08, 6))


def test_average_linkage():
    assert load("average_linkage").main() == {"blobs": (0.91, 1.0), "moons": (0.43, 1.0), "bridge": (0.85, 1.0)}


def test_exact_line():
    assert load("exact_line").main() == (162.412, 1.0, 1.1623, 0.53)


def test_exact_line_dp_against_enumeration():
    exact = load("exact_line").exact
    x = np.random.default_rng(3).normal(size=9)
    costs = []
    for lab in itertools.product(range(2), repeat=9):  # every labelling, so runs of sorted values are not assumed
        lab = np.array(lab)
        if 0 < lab.sum() < 9:
            costs.append(sum(((x[lab == c] - x[lab == c].mean()) ** 2).sum() for c in (0, 1)))
    assert abs(exact(x, 2) - min(costs)) < 1e-9


def test_one_uniform_centre():
    assert load("one_uniform_centre").main() == 2.0


def test_delivery_hubs():
    m = load("delivery_hubs")
    X = m.town()
    best, labels = m.optimum(X)
    assert round(best, 3) == 37.868 and np.bincount(labels).tolist() == [4, 3, 5]
    seeded, final = m.ratios(X, best)
    assert round(seeded.mean(), 3) == 2.451 and round(seeded.max(), 3) == 6.652
    assert round(final.mean(), 4) == 1.1619 and round(final.max(), 3) == 2.619 and np.mean(final < 1 + 1e-9) == 0.7
    assert np.all(final >= 1 - 1e-9) and np.all(final <= seeded + 1e-9)  # the named result's check
    assert seeded.mean() <= 8 * (math.log(3) + 2) and round(8 * (math.log(3) + 2), 2) == 24.79
    assert (3**12 - 3 * 2**12 + 3) // 6 == 86526 and 3**12 - 3 * 2**12 + 3 == 519156
    assert f"{3**100 / 6:.1e}" == "8.6e+46" and round(0.3**10 * 1e6) == 6


@pytest.mark.parametrize("h,w", [(0.1, 10.0)])
def test_rectangle_counterexample(h, w):
    from s01_lloyd import lloyd
    X = np.array([[0, 0], [0, h], [w, 0], [w, h]])
    bad = [lloyd(X, X[list(p)])[2][-1] for p in itertools.combinations(range(4), 2)]
    assert sum(abs(b - w**2) < 1e-9 for b in bad) == 2 and min(bad) == pytest.approx(h**2)
