"""Every numerical answer in the solutions file, recomputed."""
import importlib.util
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
    spec.loader.exec_module(module)
    return module


def test_shrink():
    s = load("svd_shrink")
    gap, d, factor = s.shrink_check()
    assert gap < 1e-12
    assert [f"{v:.3f}" for v in factor] == ["0.994", "0.974", "0.832", "0.480", "0.069", "0.013"]
    assert [f"{v:.3f}" for v in d] == ["4.124", "1.948", "0.703", "0.304", "0.086", "0.037"]


def test_min_norm():
    rank, gaps, error = load("svd_shrink").min_norm()
    assert rank == 49 and error < 1e-27
    assert [f"{g:.2e}" for _, g in gaps] == ["4.06e-03", "4.10e-05", "4.10e-07"]


def test_df():
    rows = load("svd_shrink").degrees_of_freedom()
    assert [f"{d:.2f}" for _, d, _ in rows] == ["8.77", "6.60", "5.35", "3.89", "2.27", "0.98"]
    assert [f"{t:.4f}" for _, _, t in rows] == ["0.0962", "0.0827", "0.0825", "0.1231", "0.2769", "0.5060"]


def test_soft():
    for _, _, soft, brute in load("soft_threshold").main():
        assert abs(soft - brute) < 1e-3


def test_units():
    raw, scaled = load("units_lasso").main()
    assert raw.tolist() == [True, False, False, True]
    assert scaled.tolist() == [True, True, False, False]


def test_twins():
    single, w, half, v = load("twins").main()
    assert f"{w[0]:.4f}" == f"{w[1]:.4f}" == "1.5366"
    assert f"{half:.4f}" == "3.0731" and f"{w.sum():.4f}" == "3.0731"
    assert f"{single:.4f}" == "3.0583" and f"{v[0]:.3f}" == "2.990" and v[1] == 0


def test_more_points():
    rows = load("more_points").main()
    assert [f"{r[1]:.4f}" for r in rows] == ["0.0783", "0.0478", "0.0247", "0.0119", "0.0059"]
    assert [f"{r[2]:.4f}" for r in rows] == ["0.1029", "0.0202", "0.0057", "0.0022", "0.0011"]


def test_sweeps():
    rows = load("sweeps").main()
    assert [r[1] for r in rows] == [8, 21, 148, 814, 687]
    assert [r[2] for r in rows] == [4, 4, 4, 3, 1]


def test_audit_small():
    a = load("audit")
    pick = a.five_fold(*a.sample(25, np.random.default_rng(0)))
    assert 0 <= pick < a.GRID.size


@pytest.mark.reference
def test_audit():
    a = load("audit")
    curve, best, choices, excess = a.audit(n=25)
    assert f"{a.GRID[best]:.3g}" == "3.16" and f"{curve[best]:.4f}" == "0.2192"
    assert f"{np.median(choices):.3g}" == "0.1"
    assert f"{excess.mean():+.4f}" == "+0.1752" and f"{np.median(excess):+.4f}" == "-0.0587"
    assert f"{excess.max():.2f}" == "13.54" and round(excess.max() / excess.sum(), 2) == 0.77
    curve, best, choices, excess = a.audit(n=100)
    assert f"{a.GRID[best]:.3g}" == "0.1" and f"{curve[best]:.4f}" == "0.0714"
    assert f"{np.median(choices):.3g}" == "0.0562"
    assert f"{excess.mean():+.4f}" == "+0.0012" and f"{np.median(excess):+.4f}" == "+0.0004"


@pytest.mark.reference
def test_edges_and_floor():
    a = load("audit")
    mean, median, gap_top, gap_median, share = a.edges()
    assert (f"{mean:.2f}", f"{median:.3f}", f"{gap_top:.2f}", f"{gap_median:.3f}") == ("1.47", "0.061", "0.16", "0.048")
    assert round(share, 2) == 0.59
    m, med, top = a.floored()
    assert (f"{m:+.4f}", f"{med:+.4f}", f"{top:.2f}") == ("+0.0436", "-0.0644", "3.63")
