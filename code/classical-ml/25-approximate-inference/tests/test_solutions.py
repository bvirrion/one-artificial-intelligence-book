"""Every numerical answer in the solutions file, recomputed."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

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


def test_laplace_by_hand():
    assert load("laplace_by_hand").main() == ([1.12, 1.5245, 1.6003, 1.6022], 1.2987, 2.0193, 1.3247)


def test_acceptance():
    assert load("acceptance").main() == ([1.0, 0.2231, 0.0041], 0.0558)


def test_kl_meanfield():
    assert load("kl_meanfield").main() == ({0.5: 0.144, 0.9: 0.83, 0.99: 1.959}, 0.9299, 0.3678)


def test_burn_in():
    out = load("burn_in").main()
    assert out == (138, 2.848, 3.145, 3.1, 0.206)
    assert out[3] - out[1] > 0.2 and abs(out[2] - out[3]) < out[4] / 20**0.5 * 1.5


def test_rhat():
    assert load("rhat").main() == {0.02: (6.105, [1.6, 6.76, 6.72, 2.44]), 1.0: (1.005, [3.18, 3.02, 3.08, 3.24])}


def test_evidence_n():
    out = load("evidence_n").main()
    assert out == {10: (-7.072, -0.0656, -0.0258), 30: (-14.254, -0.0257, -0.0738),
                   100: (-45.918, -0.0173, -0.0228), 300: (-147.27, -0.0059, -0.0205)}
    laplace = [abs(out[n][1]) for n in (10, 30, 100, 300)]
    assert laplace == sorted(laplace, reverse=True)


def test_centre_x():
    assert load("centre_x").main() == (0.879, 0.13, [1.013, 0.945], [0.908, 0.885])


def test_importance():
    assert load("importance").main() == {0.5: (-0.2225, 0.2295, 232), 1.0: (-0.0089, 0.0394, 1753),
                                         1.5: (-0.0121, 0.0222, 1391)}


def test_gibbs():
    assert load("gibbs").main() == {0.5: (0.255, 0.25, 1.009, 12000), 0.9: (0.812, 0.81, 1.014, 2099),
                                    0.99: (0.982, 0.9801, 1.088, 201)}


def test_weekend():
    cavi, (vi, chains), moments = load("weekend").main()
    assert cavi == {0.5: (0.75, 20, 20), 0.9: (0.19, 112, 112), 0.99: (0.0199, 1042, 1042)}
    for rho, (var, _, _) in cavi.items():
        assert abs(var - round(1 - rho**2, 4)) < 1e-12
    assert vi == (0.0287, 0.086)
    assert chains == {1000: (0.0627, 0.0802), 3000: (0.0582, 0.0372), 10000: (0.0436, 0.0219),
                      30000: (0.0181, 0.0102)}
    assert chains[1000][1] < vi[1] and chains[10000][0] > vi[0] > chains[30000][0]
    assert moments == (3.059, "0.087", "1.6e-06")
