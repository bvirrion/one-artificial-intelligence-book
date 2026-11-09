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


def test_bins_effect():
    assert load("bins_effect").main() == {8: 0.9062, 16: 0.9123, 64: 0.9104, 256: 0.9141}


def test_forest_size():
    assert load("forest_size").main() == {10: 0.9086, 30: 0.9141, 100: 0.9141}


def test_grid_toy():
    grid, share, median = load("grid_toy").main()
    assert round(grid, 4) == -0.0144 and round(share, 4) == 0.9867 and round(median, 5) == -0.00045
    assert abs(share - (1 - 0.76**16)) < 0.003


def test_ours_early_stop():
    assert load("ours_early_stop").main() == (22, 0.3752, 22, 0.3739)


def test_shapley_and():
    out = load("shapley_and").main()
    assert out[(1, 1, 0, 0)] == ([0.375, 0.375, 0.0, 0.0], 1.0, 1.0)
    assert out[(1, 0, 0, 0)] == ([0.125, -0.375, 0.0, 0.0], 0.0, 0.0)
    assert out[(0, 0, 0, 0)] == ([-0.125, -0.125, 0.0, 0.0], 0.0, 0.0)


def test_duplicate_order():
    assert load("duplicate_order").main() == ((0.349, 0.0), (0.349, 0.0))


def test_interventional():
    path, inter, base = load("interventional").main()
    assert path == [1.3652, 0.1074, -0.452, 0.0] and inter == [1.3711, 0.1078, -0.4582, 0.0] and base == -0.536


@pytest.mark.reference
def test_noise_count():
    assert load("noise_count").main() == {0: (0.8867, 0.9223), 10: (0.8762, 0.9225), 40: (0.8765, 0.9214)}


def test_noise_count_small():
    out = load("noise_count").main(counts=(0, 5), epochs=2)
    assert set(out) == {0, 5} and all(0.5 < v < 1 for pair in out.values() for v in pair)


def test_explain_by_hand():
    out = load("explain_by_hand").main()
    assert out["x"] == [11.542, 0.281, 0.475]
    v = out["v"]
    assert (v[()], v[(0,)], v[(2,)], v[(0, 2)]) == (-0.5392, 0.431, -1.0673, -0.3914)
    assert v[(1,)] == v[()] and v[(0, 1, 2)] == v[(0, 2)]
    assert out["orders"][(0, 1, 2)] == [0.9702, 0.0, -0.8224] and out["orders"][(2, 1, 0)] == [0.6759, 0.0, -0.5281]
    assert out["shapley"] == [0.823, 0.0, -0.6753] and out["library"][:3] == [0.8231, 0.0, -0.6752]
    assert "f0<10.582346" in out["tree"] and "leaf=0.970718741,cover=280.75" in out["tree"]
