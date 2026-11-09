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


def test_bins_lost():
    out = load("bins_lost").main()
    assert [round(out[b][0], 3) for b in (4, 8, 15, 31, 63, 127, 255)] == [0.838, 0.915, 0.96, 0.974, 0.985, 0.99, 1.0]
    assert [round(out[b][1], 3) for b in (4, 8, 15, 31, 63, 127, 255)] == [0.287, 0.385, 0.421, 0.514, 0.681, 0.824,
                                                                            0.876]
    assert [out[b][2] for b in (4, 8, 15, 31, 63, 127, 255)] == [0, 0, 3, 1, 9, 6, 19]


def test_subtraction_bound():
    out = load("subtraction_bound").main()
    assert out == {1: (569, 190, 1), 2: (1138, 242, 3), 3: (1707, 279, 7), 4: (2091, 291, 12), 5: (2119, 293, 14),
                   6: (2119, 293, 14)}


def test_tiny_min():
    assert load("tiny_min").main() == (42, 4, (22, 20))


def test_goss_weight():
    target, algorithm, error, text, ratio = load("goss_weight").main()
    assert (round(target, 2), round(algorithm, 2), round(error, 2), round(text, 2), round(ratio, 3)) == (
        -51.82, -49.48, 2.94, -41.01, 0.791)
    assert abs(algorithm - target) < 2 * error and abs(text - target) > 3 * error


def test_efb_conflicts():
    assert load("efb_conflicts").main() == {0: 9, 10: 6, 50: 3, 200: 2}


def test_kfold_k():
    out = load("kfold_k").main()
    assert [round(out[k], 3) for k in (2, 5, 20, 200)] == [0.49, 0.474, 0.462, 0.347]
    assert out["leave-one-out"] == 0.0


@pytest.mark.reference
def test_ordered_small():
    out = load("ordered_small").main()
    assert [round(v, 4) for v in out[200][:2]] == [0.4161, 0.4169] and out[200][2] == 3
    assert [round(v, 4) for v in out[2000][:2]] == [0.3236, 0.3246] and out[2000][2] == 4


def test_ordered_small_runs_small():
    out = load("ordered_small").main(rows=(100,), seeds=1)
    assert 0 < out[100][0] < 1 and 0 < out[100][1] < 1


def test_path_lengths():
    mean, deepest, trees = load("path_lengths").main()
    assert (round(mean, 2), deepest, trees) == (7.51, 18, 100)


def test_singleton_leak():
    m = load("singleton_leak")
    out = m.main()
    assert round(out["no column"], 4) == 0.8762
    expected = {30: (0.0, 0.0, 0.5559, 0.8773, 0.878), 300: (0.0, 0.0, 0.6877, 0.8578, 0.8775),
                1500: (0.141, 0.1353, 0.8625, 0.6575, 0.8754), 3000: (0.3617, 0.3679, 0.9434, 0.6325, 0.8775),
                30000: (0.925, 0.9049, 0.9993, 0.745, 0.8766)}
    for k, row in expected.items():
        assert tuple(round(v, 4) for v in out[k]) == row, k
    assert tuple(round(v, 4) for v in m.singleton_spread()) == (0.9052, 0.0064)
