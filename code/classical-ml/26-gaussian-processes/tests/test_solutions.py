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


def test_by_hand():
    assert load("by_hand").main() == [0.6065, ([0.8825, 0.8825], 0.0, 0.0305), ([0.1353, 0.6065], -1.1975, 0.5466)]
    rho = np.exp(-0.5)
    assert round(1 - 2 * np.exp(-0.25) / (1 + rho), 4) == 0.0305 and round(1 / (1 - rho), 4) == 2.5415


def test_half_correlation():
    assert load("half_correlation").main() == (1.1774, 1.6783, 0.969)


def test_interpolate():
    assert load("interpolate").main() == {"exact": (2.838, 7.987), "noise 0.3": (0.178, 1.002)}


def test_evidence_length():
    out = load("evidence_length").main()
    assert out == (1.585, 0.185, 1.122, 0.177)
    assert round(out[1] - out[3], 3) == 0.008 and round(out[0] / out[2], 2) == 1.41


def test_rough():
    out = load("rough").main()
    assert out == {"RBF": (0.513, 34.3, 0.0637), "Matern 3/2": (1.813, 43.75, 0.054)}
    gap = out["Matern 3/2"][1] - out["RBF"][1]
    assert round(gap, 2) == 9.45 and 12000 < np.exp(gap) < 13000


def test_wrong_period():
    out = load("wrong_period").main()
    assert out == {2.4: [0.036, 0.036, 0.037], 2.5: [0.453, 1.051, 1.335]}
    slip = [360 * (1 / 2.4 - 1 / 2.5) * (s + 1.2 - 5) for s in (10, 20, 40)]
    predicted = [np.sqrt(1 - np.cos(np.radians(p))) for p in slip]
    assert [round(p) for p in slip] == [37, 97, 217] and [round(p, 2) for p in predicted] == [0.45, 1.06, 1.34]


def test_gradient():
    out = load("gradient").main()
    assert [g for g, _ in out] == [[2.7416, -13.6862], [4.8294, -6.2975], [-0.2324, -6.6947]]
    assert all(float(d) < 1e-9 for _, d in out)


def test_titsias_bound():
    out = load("titsias_bound").main()
    assert out == {"exact": -173.31, 10: (-2648.97, 2475.66, 1573.85), 20: (-1245.83, 1072.53, 786.88),
                   40: (-218.28, 44.98, 52.04), 80: (-173.32, 0.01, 0.01)}
    assert all(out[m][1] >= 0 for m in (10, 20, 40, 80))
    assert round(1 / (2 * 0.09), 1) == 5.6 and round(50 / 9, 1) == 5.6 and round(50 / 79, 2) == 0.63


def test_weekend():
    out = load("weekend").main()
    assert out == {"c": "1.39e-11", "speed": "2.4e+10", "hour": 63700.0, "hundred": 13700.0, "memory": 48700.0,
                   "minutes": 27, "two": 34500.0, "two_minutes": 9.5, "faster": 127500.0, "exact": (0.0404, 4.33),
                   "same": (50, 619), "n_ind": "9.6e+08", "K_mn_GB": 768}
    c = float(out["c"])
    assert round(c * 600**3, 3) == 0.003 and round(600**2 * 8 / 1e6, 1) == 2.9
    assert 365 * 24 * 60 == 525600 and round(0.015 / (4000 * 100**2), 12) == 3.75e-10
    assert round(0.1494 / 0.0404, 1) == 3.7
