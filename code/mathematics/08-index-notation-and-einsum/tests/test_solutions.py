"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
import runpy
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth08x_{name}", CH / "exercises" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ex1_ex3():
    A, B, x = np.ones((2, 3)), np.ones((3, 4)), np.ones(3)
    assert np.einsum("ij,j->i", A, x).shape == (2,)
    assert np.einsum("ij,jk->", A, B).shape == ()
    P, Q = np.arange(30.0).reshape(2, 3, 5), np.arange(70.0).reshape(2, 5, 7)
    assert np.array_equal(np.einsum("bij,bjk->bi", P, Q), (P @ Q).sum(axis=2))


def test_ex4_ex6():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(3, 5)), rng.normal(size=(5, 3))
    assert np.trace(A @ B) == pytest.approx(np.trace(B @ A))
    assert np.einsum("ij,ji->", A, B) == pytest.approx(np.trace(A @ B))
    assert np.allclose((A @ B).T, B.T @ A.T)
    M = rng.normal(size=(3, 3))
    assert np.allclose(np.einsum("ij,jh", M, M), (M @ M).T)
    assert np.array_equal(np.einsum("ba", M), M.T)


def test_ex5():
    m = load("mini_many")
    rng = np.random.default_rng(1)
    M = rng.normal(size=(3, 3))
    assert m.mini_many("ii->", M) == pytest.approx(np.trace(M))
    a, b, c = rng.normal(size=(2, 3)), rng.normal(size=(3, 4)), rng.normal(size=(4, 5))
    assert np.allclose(m.mini_many("ij,jk,kl->il", a, b, c), a @ b @ c)


def test_ex7(capsys):
    runpy.run_path(str(CH / "exercises" / "pairwise.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "80.0 GB" in out and "0.8 GB" in out
    assert "broadcast, first point to its neighbour: 3.0000" in out
    assert "einsum, first point to its neighbour:    -2.0" in out
    assert "entries below zero: 1 of 4" in out


def test_ex8(capsys):
    runpy.run_path(str(CH / "exercises" / "patches_by_hand.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "(24, 16, 16, 3)  same as rearrange: True" in out
    assert "true one: 0 of 24" in out


def test_problem_rule_and_plans():
    m = load("price_of_einsum")
    sizes = {"a": 3, "b": 4, "c": 5}
    for spec in ("ab,bc->ac", "ab,bc->a", "ab,bc->", "ab,ab->", "a,b->ab"):
        assert m.counted_pair(spec, sizes) == m.rule_pair(spec, sizes)
    plans = m.plans((50, 4, 60, 3, 40))
    assert sorted(plans.values()) == [7320, 9200, 24800, 27000, 139200]
    assert plans["((M0 (M1 M2)) M3)"] == 7320
    assert m.chain_dp((50, 4, 60, 3, 40)) == 7320
    assert 1440000 / 7320 == pytest.approx(196.7, abs=0.1)
    assert 139200 / 7320 == pytest.approx(19.0, abs=0.1)
    assert 27000 / 7320 == pytest.approx(3.69, abs=0.01)
    arrays = [np.zeros((a, b)) for a, b in ((50, 4), (4, 60), (60, 3), (3, 40))]
    assert m.flops("ab,bc,cd,de->ae", arrays, "optimal") == 14640
    assert m.flops("ab,bc,cd,de->ae", arrays, "greedy") == 14640
    big = m.plans((400, 40, 800, 20, 600))
    assert big["((M0 M1) (M2 M3))"] / big["((M0 (M1 M2)) M3)"] == pytest.approx(37.2, abs=0.05)
    assert m.chain_dp((49, 58, 51, 50, 34, 2)) == 20100


def test_dp_matches_brute_force_on_random_chains():
    m = load("price_of_einsum")
    rng = np.random.default_rng(3)
    for _ in range(20):
        d = tuple(int(x) for x in rng.integers(2, 30, size=6))
        assert m.chain_dp(d) == min(m.plans(d).values())


@pytest.mark.reference
def test_greedy_count(capsys):
    runpy.run_path(str(CH / "exercises" / "price_of_einsum.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "greedy worse than optimal on 368 of 500" in out
    assert "worst ratio 17.74" in out
    assert "worst chain, greedy path:  [(0, 1), (0, 3), (0, 2), (0, 1)]" in out
    assert "worst chain, optimal path: [(3, 4), (2, 3), (1, 2), (0, 1)]" in out
