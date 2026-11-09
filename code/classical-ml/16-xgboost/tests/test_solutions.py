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


def test_squared_leaf():
    out, n, mean = load("squared_leaf").main()
    assert n == 442 and round(mean, 2) == 152.13
    assert [round(out[lam][1], 4) for lam in (0.0, 1.0, 100.0)] == [52.1335, 52.0158, 42.5148]
    assert all(abs(a - b) < 1e-4 for a, b in out.values())


def test_gamma_prune():
    assert load("gamma_prune").main() == {0.0: 2, 1.0: 2, 2.1: 2, 2.2: 1}


def test_hist_exact():
    m = load("hist_exact")
    assert m.main(50) == 0.0 and round(m.main(1000), 3) == 1.817


def test_l1_leaf():
    out = load("l1_leaf").main()
    assert [out[a][0] for a in (0.0, 0.5, 1.0)] == [[-0.5, 1.0], [-0.25, 0.75], [0.0, 0.5]]
    assert all(out[a][0] == out[a][1] for a in (0.0, 0.5, 1.0)) and out[2.0][0] == [0.0]


def test_weighted_quantiles():
    plain, weighted, median, unsure, total = load("weighted_quantiles").main()
    assert plain == [81.39, 91.29, 105.8, 133.5] and weighted == [88.28, 101.7, 108.8, 116.6]
    assert (round(median, 1), unsure) == (108.4, 43)


def test_missing_linear():
    out = load("missing_linear").main()
    assert round(out["mean imputed"], 4) == 0.6488 and round(out["plus a missing flag"], 4) == 0.5030


def test_softmax_leaf():
    library, rows, split = load("softmax_leaf").main()
    assert split == "f2" and round(library[0], 2) == 66.67 and round(library[1], 4) == 1.5
    assert round(rows["2 p(1 - p)"][1], 4) == 1.5 and round(rows["p(1 - p)"][1], 4) == 3.0


def test_mcw_rows():
    out = load("mcw_rows").main()
    assert {p: v[0] for p, v in out.items()} == {0.5: 8, 0.9: 24, 0.99: 204}
    assert all(v[0] == v[1] for v in out.values())


def test_leaf_by_hand():
    out = load("leaf_by_hand").main()
    free, held = out[0.0], out[1.0]
    assert free["leaves"] == [[-0.2, 0.0, 0.3], [-0.1807, 0.0, 0.2582]]
    assert free["margin"] == free["library margin"] or all(
        abs(a - b) < 1e-4 for a, b in zip(free["margin"], free["library margin"], strict=True))
    assert free["cuts"] == [[4.5, 2.5], [4.5, 2.5]] and free["training log-loss"] == 0.5297
    assert held["leaves"] == [[-0.15, 0.3], [0.086]] and held["training log-loss"] == 0.5982
    assert "gain=1.65503573" in free["dumps"][1] and "0:leaf=0.085990943" in held["dumps"][1]
    assert free["stats"][1][0][0] == 0.4502 and free["stats"][1][1][4] == 0.2445
