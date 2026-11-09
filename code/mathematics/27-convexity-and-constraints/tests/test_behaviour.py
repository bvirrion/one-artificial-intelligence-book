"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


FIVE = load("s01_five_starts")
CHORD = load("s02_chord")
LAG = load("s04_lagrange")
KKT = load("s07_kkt")
PROJ = load("s09_project")
ENT = load("s10_maxent")
DUAL = load("s11_dual")
GAP = load("s12_gap")


def test_bowl_has_one_answer_bumpy_has_several():
    starts = (-4.0, -2.0, 0.0, 2.0, 4.0)
    assert np.allclose([FIVE.descend(FIVE.bowl, s) for s in starts], 0.0, atol=1e-6)
    assert len({round(FIVE.descend(FIVE.bumpy, s), 3) for s in starts}) == 5


def test_chord_search_catches_a_non_convex_function_and_passes_a_convex_one():
    assert CHORD.chord_violation(lambda v: v[:, 0] ** 2, -3, 3)[0] <= 1e-12
    assert CHORD.chord_violation(lambda v: -(v[:, 0] ** 2), -3, 3)[0] > 1.0


def test_lagrange_point_is_the_constrained_minimum():
    x, y, lam = LAG.lagrange(2.0)
    best = min(LAG.f([t, 2 - t]) for t in np.linspace(-5, 5, 20_001))
    assert LAG.f([x, y]) == pytest.approx(best, abs=1e-6)
    assert np.allclose([2 * (x - 3), 4 * (y - 2)], [lam, lam])


def test_kkt_search_finds_only_the_minimum_and_the_flipped_sign_does_not():
    found = KKT.kkt()
    assert len(found) == 1 and np.allclose(found[0][1], [1.5, 0.5])
    grid = [(a, b) for a in np.linspace(0, 2, 201) for b in np.linspace(0, 2, 201) if a + b <= 2]
    assert KKT.f(found[0][1]) == pytest.approx(min(KKT.f(p) for p in grid), abs=1e-4)
    wrong = [v for _, v, _ in KKT.kkt(sign=-1.0)]
    assert not any(np.allclose(v, [1.5, 0.5]) for v in wrong)


def test_projection_onto_the_simplex():
    rng = np.random.default_rng(0)
    for _ in range(200):
        v = rng.normal(size=6)
        p = PROJ.project_to_simplex(v)
        assert p.min() >= 0 and p.sum() == pytest.approx(1.0)
        for _ in range(20):        # nearer than random points of the simplex
            q = rng.dirichlet(np.ones(6))
            assert np.sum((p - v) ** 2) <= np.sum((q - v) ** 2) + 1e-12
    # mutant: clipping then renormalising is a valid vector but not the nearest one
    v = np.array([0.9, 0.6, -0.2, 0.1])
    clipped = np.maximum(v, 0) / np.maximum(v, 0).sum()
    assert np.sum((PROJ.project_to_simplex(v) - v) ** 2) < np.sum((clipped - v) ** 2)


def test_max_entropy_beats_other_distributions_with_the_same_mean():
    _, p = ENT.max_entropy(4.5)
    rng = np.random.default_rng(1)
    for _ in range(200):
        d = rng.normal(size=6)
        d -= d.mean()
        d -= (d @ (ENT.FACES - ENT.FACES.mean())) / np.sum((ENT.FACES - ENT.FACES.mean()) ** 2) * (ENT.FACES - 3.5)
        q = p + 0.02 * d
        if q.min() > 0:
            assert q @ ENT.FACES == pytest.approx(4.5) and ENT.entropy(q) < ENT.entropy(p)


def test_weak_duality_and_the_gap():
    assert all(DUAL.dual(mu) <= 0.5 + 1e-12 for mu in np.linspace(0, 5, 51))
    primal = 0.2941
    values = [GAP.dual(mu)[0] for mu in np.linspace(0, 1.5, 151)]
    assert max(values) <= primal and primal - max(values) > 0.1
