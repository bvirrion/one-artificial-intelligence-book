"""Every numerical answer in the solutions file, recomputed."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np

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


def test_threshold_need():
    assert load("threshold_need").needs() == (90, 93)


def test_test_set_size():
    t = load("test_set_size")
    assert t.rows_for() == 4612
    assert round(t.margin(), 4) == 0.0429 and round(t.margin_reused(), 4) == 0.0616


def test_two_intervals():
    t = load("two_intervals")
    assert t.shattered(4) and not t.shattered(5) and t.first_missing(5) == (1, 0, 1, 0, 1)
    assert t.shattered(6, k=3) and not t.shattered(7, k=3)


def test_best_of_k():
    b = load("best_of_k")
    assert (b.rows_needed(), b.rows_needed(k=1000)) == (738, 2120)
    assert round(b.coverage(738), 3) == 0.026 and round(b.coverage(2120), 3) == 0.997


def test_halfplanes():
    h = load("halfplanes")
    assert h.collinear() is False and h.random_fours() == 0


def test_boxes3d():
    b = load("boxes3d")
    assert b.six() and b.random_sevens() == 0


def test_conjunction_need():
    c = load("conjunction_need")
    assert [c.need(n) for n in (10, 20, 40, 80)] == [34, 46, 56, 66]
    assert [c.bound(n) for n in (10, 20, 40, 80)] == [100, 169, 308, 585]
    assert 0.8**4 * 0.2 < 0.1 < 0.8**4 * (1 - 0.8**2)


def test_rates():
    r = load("rates")
    assert [r.need(e, 0.0) for e in (0.1, 0.05, 0.025)] == [27, 61, 126]
    assert [r.need(e, 0.2) for e in (0.1, 0.05, 0.025)] == [45, 86, 174]
    assert [r.coin_need(e) for e in (0.1, 0.05, 0.025)] == [56, 250, 1040]
    assert round((1.645 / 0.2) ** 2) == 68


def test_weekend_looseness():
    w = load("weekend")
    out = w.solve(0.1, 0.05)
    assert [out[k]["need"] for k in ("thresholds", "intervals", "rectangles")] == [29, 46, 70]
    factors = [out[k]["looseness"] for k in ("thresholds", "intervals", "rectangles")]
    assert np.allclose(factors, [43.7, 48.7, 59.8], atol=0.05) and factors == sorted(factors)
    assert [round(out[k]["vc"]) for k in out] == [1267, 2239, 4183]
    assert [round(out[k]["finite"]) for k in out] == [474, 917, 1804]
    # strip arguments of Part II and the delta term of Part III
    assert int(np.ceil(np.log(2 / 0.05) / -np.log(0.95))) == 72
    assert int(np.ceil(np.log(4 / 0.05) / -np.log(0.975))) == 174
    assert round(80 * np.log(5)) == 129 and round(160 * np.log(16 * np.e / 0.1)) == 972 and round(80 * np.log(40)) == 295
    assert round(0.95**58, 4) == 0.0510 and int(np.ceil(np.log(0.05) / np.log(0.95))) == 59
    rng = np.random.default_rng(1)
    assert [round(float(f(50, rng, 20000).mean()), 4) for f, _ in w.CLASSES.values()] == [0.0196, 0.0393, 0.0722]


def test_interview_numbers():
    assert round(np.log(40) / (2 * 0.01**2)) == 18444
    assert int(np.ceil(np.log(40) / (2 * 0.01**2))) == 18445
    assert round(np.sqrt(np.log(400 / 0.05) / 2000), 3) == 0.067
