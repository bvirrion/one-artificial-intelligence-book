"""Every numerical answer in the solutions file, recomputed."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"
spec = importlib.util.spec_from_file_location("mctd_route", EXERCISES / "route.py")
route = importlib.util.module_from_spec(spec)
spec.loader.exec_module(route)


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True).stdout


def test_by_hand():
    assert 0.5 + 0.1 * (1 - 0.5) == pytest.approx(0.55)
    assert 0.9**4 == pytest.approx(0.6561) and 0.9**2 == pytest.approx(0.81)
    assert round(1 - 0.9**10, 3) == 0.651
    low, high = 1 / 3 - 0.3, 2 / 3 + 0.3
    assert round(((high - low) / 2) ** 2, 4) == 0.2178 and (low + high) / 2 == pytest.approx(0.5)
    assert round((1 / 6) ** 2, 4) == 0.0278


def test_route_formula_and_rule():
    assert [round(route.formula(20, 3, 0.2, n)) for n in (1, 5, 10, 15, 18, 19, 20)] == [1453, 945, 490, 235, 178, 175, 180]
    assert route.rule(20, 3, 0.2) == 18.875 and route.rule(20, 8, 0.2) == 12 and route.rule(20, 3, 0.05) == 2
    assert route.rule(20, 8, 0.05) == 1 and route.rule(40, 8, 0.2) == 32 and route.rule(40, 3, 0.05) == 22
    assert route.rule(80, 8, 0.2) == 72 and route.rule(80, 8, 0.05) == 1
    assert 64 / (2 * 0.25) == 128


def test_the_floor_formula_at_the_three_steps():
    assert [round(a / (2 - a) * 0.25, 5) for a in (0.05, 0.1, 0.3)] == [0.00641, 0.01316, 0.04412]


def test_route_table():
    out = run("route.py")
    for row in ("   1    1453.0    1453.1", "   5     945.0     945.8", "  10     490.0     490.9", "  19     175.0     175.3",
                "20 stops: 1:22.2 2:20.6 4:17.6 8:13.2 12:10.9 16:9.4 20:8.7",
                "40 stops: 1:45.3 2:43.6 4:40.2 8:33.9 12:28.8 16:24.9 20:22.1 30:17.8 40:16.0",
                "5 episodes: best n 20, RMS 18.3", "20 episodes: best n 20, RMS 8.3",
                "100 episodes: best n 8, RMS 3.3", "400 episodes: best n 1, RMS 2.8; n=1 2.8; n=20 4.6"):
        assert row in out


@pytest.mark.reference
def test_mc_floor():
    out = run("mc_floor.py")
    for row in ("0.05                        0.00696                  0.00641",
                "0.10                        0.01302                  0.01316",
                "0.30                        0.04060                  0.04412"):
        assert row in out


@pytest.mark.reference
def test_replacing():
    out = run("replacing.py")
    for row in (" 0.05    0.4        0.486      0.489", " 0.05    0.9        0.340      0.421",
                " 0.20    1.0       12.383      0.306", " 0.40    0.4        8.859      4.379",
                " 0.40    1.0    26221.608      0.402"):
        assert row in out


@pytest.mark.reference
def test_certainty():
    out = run("certainty.py")
    assert "10                    4.7e-07               0.1323               0.1691" in out
    assert "30                    1.5e-07               0.0735               0.1084" in out
    assert "100                    4.1e-08               0.0400               0.0543" in out


def test_batch_td_equals_the_counted_model_on_a_small_set():
    names = {}
    source = (EXERCISES / "certainty.py").read_text(encoding="utf8").split('\nprint("episodes')[0]
    sys.path.insert(0, str(EXERCISES))
    exec(source, names)
    rng = np.random.default_rng(0)
    data = [names["walk"](rng) for _ in range(5)]
    assert np.abs(names["batch_td"](data, alpha=0.02) - names["counted_model"](data)).max() < 1e-5
