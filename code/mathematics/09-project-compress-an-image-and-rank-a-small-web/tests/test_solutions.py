"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
import runpy
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth09x_{name}", CH / "exercises" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ex1_ex2():
    assert 273280 / 2 / 1068 == pytest.approx(128, abs=0.5)
    assert 273280 / 2 / 1068 / 4 == pytest.approx(32, abs=0.1)
    assert (300 % 256, 256 % 256, (-5) % 256) == (44, 0, 251)


def test_ex3_ex4():
    L = np.array([[0, 0, 1], [0.5, 0, 0], [0.5, 1, 0]])
    assert np.allclose(L @ [0.4, 0.2, 0.4], [0.4, 0.2, 0.4])
    assert np.allclose(np.sort(np.linalg.eigvals(np.array([[0.0, 1.0], [1.0, 0.0]]))), [-1, 1])


def test_ex6():
    m = load("link_farm")
    expected = {0: 0.0188, 1: 0.0308, 5: 0.0606, 20: 0.0964, 100: 0.1194}
    for extra, value in expected.items():
        got, formula, _ = m.rank_of_target(extra)
        assert got == pytest.approx(value, abs=5e-5)
        assert formula == pytest.approx(got, abs=1e-12)
    assert m.rank_of_target(0)[2] == 8
    assert m.rank_of_target(100)[2] == 4
    assert 0.15 * 0.85 == pytest.approx(0.1275)
    assert 0.15 / (8 + 10 ** 6) * (1 + 0.85 * 10 ** 6) == pytest.approx(0.1275, abs=1e-5)


@pytest.mark.reference
def test_ex7(capsys):
    runpy.run_path(str(CH / "exercises" / "quantised.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "10   10870       19.60       19.60      23.04" in out
    assert "20   21740       21.00       21.00      25.42" in out
    assert "50   54350       23.47       23.48      31.66" in out


def test_ex8(capsys):
    runpy.run_path(str(CH / "exercises" / "blocks.py"), run_name="__main__")
    out = capsys.readouterr().out
    for line in ("global k=20    21360   21.00", "global k=50    53400   23.48", "64x64 rank 2    17640   20.47",
                 "32x32 rank 2    35560   22.06", "16x16 rank 1    35440   21.45", "8x8 rank 1    73040   23.05",
                 "shared 8x8, 4    17280   21.33", "shared 8x8, 8    34496   22.51"):
        assert line in out


def test_problem():
    m = load("rank_chapters")
    names, rows = m.load()
    assert (len(names), len(rows)) == (170, 832)
    L = m.link_matrix(names, rows)
    r, steps = m.pagerank(L)
    assert steps == 25
    assert names[r.argmax()] == "g10/01-numbers-and-sets"
    assert np.sort(r)[-1] == pytest.approx(0.0505, abs=5e-5)
    assert np.sort(r)[-2] == pytest.approx(0.0473, abs=5e-5)
    values = np.sort(np.abs(np.linalg.eigvals(m.google_matrix(L))))[::-1]
    assert values[1] == pytest.approx(0.3827, abs=1e-3)
    assert np.log(1e-10) / np.log(values[1]) == pytest.approx(24.0, abs=0.1)
    assert int((L.sum(axis=0) == 0).sum()) == 9


@pytest.mark.parametrize("size", [50, 170])
def test_problem_ring(size):
    m = load("rank_chapters")
    ring = np.roll(np.eye(size), 1, axis=0)
    start = np.zeros(size)
    start[0] = 1.0
    assert m.pagerank(ring, start=start)[1] == 147
    assert np.log(5e-11) / np.log(0.85) == pytest.approx(146, abs=0.5)
    values = np.sort(np.abs(np.linalg.eigvals(m.google_matrix(ring))))[::-1]
    assert values[1] == pytest.approx(0.85)


@pytest.mark.reference
def test_problem_robustness(capsys):
    runpy.run_path(str(CH / "exercises" / "rank_chapters.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "d = 0.5 against 0.85: 0.9992" in out
    assert "lowest correlation 0.9714" in out
    assert "stayed on top: 11 of 20" in out
    assert "free of cycles: True" in out and "longest chain: 14" in out
    assert "groups of more than one chapter: 0" in out
