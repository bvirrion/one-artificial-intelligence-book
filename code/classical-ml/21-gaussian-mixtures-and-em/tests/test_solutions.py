"""Every numerical answer in the solutions file, recomputed."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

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


def test_resp_by_hand():
    assert load("resp_by_hand").main() == ([0.0685, 0.084], [0.4495, 0.5505])


def test_m_by_hand():
    assert load("m_by_hand").main() == {"w": [0.5, 0.5], "mu": [0.7, 3.3], "sd": [0.9, 0.9]}


def test_one_component():
    assert load("one_component").main() == (2, 0.847, 1.9321, 0.847, 1.9321)


def test_hard_em():
    soft, hard, ll_soft, ll_hard = load("hard_em").main()
    assert soft == {"w": [0.404, 0.596], "mu": [-0.917, 2.04], "sd": [1.033, 1.417]}
    assert hard == {"w": [0.458, 0.542], "mu": [-0.914, 2.337], "sd": [0.917, 1.156]}
    assert (ll_soft, ll_hard) == (-1229.44, -1239.09)


def test_bic_by_hand():
    assert load("bic_by_hand").main() == {2: (11, -2402.5, 4875.3, 4875.3), 4: (23, -1809.6, 3766.3, 3766.3)}


def test_wine_mixture():
    bic, ari = load("wine_mixture").main()
    assert bic == {1: 1474.8, 2: 1337.7, 3: 1313.4, 4: 1325.8, 5: 1352.8, 6: 1364.8} and ari == 0.914
    assert min(bic, key=bic.get) == 3


def test_hard_limit_check():
    worst, smallest = load("hard_limit_check").main()
    assert worst < 1e-12 and smallest == 1.0


def test_gem():
    assert load("gem").main() == (True, -1833.66, -1833.65, -1833.94, -1833.76)


def test_sensor():
    out = load("sensor").main()
    assert out == {4.0: (21, 3.964, 0.0), 2.0: (107, 1.978, 0.0), 1.0: (4873, 1.28, 0.0), 0.5: (4708, 1.286, 0.0)}
    assert all(gap < 1e-8 for _, _, gap in out.values())
    assert out[4.0][0] < out[2.0][0] < out[1.0][0]  # the named result: the slowdown as the regimes merge


def test_sensor_fast_case():
    n_iter, found, gap, history = load("sensor").run(4.0)
    assert (n_iter, round(found, 3), gap) == (21, 3.964, 0.0)
    assert all(b >= a - 1e-9 for a, b in zip(history, history[1:], strict=False))


@pytest.mark.reference
def test_sensor_details():
    out = load("sensor").details()
    assert out[1.0] == ([[0.813, 0.187], [0.251, 1.532], [1.037, 0.797]], 3086.2, 3068.1)
    assert out[0.5][1:] == (2931.3, 2913.0) and out[2.0][1:] == (3531.1, 3530.9) and out[4.0][1:] == (4144.2, 4446.9)
    assert out["d = 1, after more steps"] == ([[0.82, 0.18], [0.259, 1.545], [1.039, 0.792]], 0.0003)
