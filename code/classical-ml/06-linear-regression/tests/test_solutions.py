"""Every numerical answer in the solutions file, recomputed."""
import importlib.util
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
EX = HERE / "exercises"
sys.path.insert(0, str(EX))
sys.path.insert(0, str(HERE / "steps"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_negative():
    rmse, r2, constant = load("negative").main()
    assert (round(rmse), round(r2, 3), round(constant, 3)) == (1329, 0.063, -0.94)


def test_baseline():
    wa, wb, gap = load("reference_level").main()
    assert [round(v) for v in wa] == [2287, 3071, -526, -1981]
    assert [round(v) for v in wb] == [306, 3071, 1981, 1455]
    assert gap < 1e-10


def test_conditioning():
    rows = load("conditioning").main()
    assert f"{rows[0][1]:.1f}" == "51.5"
    assert f"{rows[1][2]:.1f}" == "147071.5"
    assert all(abs(c * c / cc - 1) < 1e-6 for _, c, cc, _ in rows)


def test_units():
    wa, wb, gap, ca, cb = load("units").main()
    assert abs(wa[1] / 41 - wb[1]) < 1e-6
    assert abs(wa[2] / 41**2 - wb[2]) < 1e-6
    assert (round(ca), round(cb)) == (40, 3398)


def test_busy():
    assert {k: round(v, 3) for k, v in load("busy").main().items()} == {
        "quiet": 0.969, "middle": 0.914, "busy": 0.819, "all": 0.901}


def test_delta():
    d = load("delta")
    clean, bad, rows = d.sweep()
    assert (round(clean), bad) == (3087, 6)
    assert [round(s) for _, s in rows] == [4793, 3185, 3217, 3233, 3213, 3442]
    before, squares, after, _ = d.bad_input()
    assert (round(before), round(squares), round(after)) == (3198, 430, 1950)


def test_omitted():
    correlation, alone, both = load("omitted").main()
    assert (round(correlation, 2), round(alone), round(both)) == (-0.95, -2046, 1823)


def test_planner():
    p = load("planner")
    assert [round(v) if abs(v) > 1 else round(v, 3) for v in p.averaged()] == [0.902, 0.561, -770]
    assert round(p.averaged(leverage=True)[1], 3) == 0.584
    assert round(p.averaged(columns=[0, 1, 3, 4, 5, 6])[1], 3) == 0.53
    near, far, bias = p.averaged(hinge=True)
    assert (round(far, 3), round(bias)) == (0.568, 79)
    table = p.limits()
    assert [round(row[2], 3) for row in table] == [0.559, 0.553, 0.561, 0.589, 0.647]
    assert f"{math.sqrt(0.09 / 3000):.4f}" == "0.0055"
