"""Every numerical answer in the solutions file, recomputed along its printed path."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth01_{name}", EXERCISES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exercise_1():
    assert (np.array([100], dtype=np.int8) + 100)[0] == -56
    assert (np.array([200], dtype=np.uint8) + 100)[0] == 44
    assert (np.array([32767], dtype=np.int16) + 1)[0] == -32768


def test_exercise_2():
    assert float(np.spacing(np.float32(1000.0))) == 2.0**-14 and f"{2.0**-14:.2e}" == "6.10e-05"
    assert float(np.spacing(1000.0)) == 2.0**-43 and f"{2.0**-43:.2e}" == "1.14e-13"


def test_exercise_3():
    assert 0.5 + 0.25 == 0.75 and not (0.1 + 0.7 == 0.8) and 1e16 + 2 - 1e16 == 2 and repr(0.1 + 0.7) == "0.7999999999999999"


def test_exercise_4():
    totals = np.cumsum(np.full(17_000_000, np.float32(2.0)))
    stuck = np.nonzero(totals[1:] == totals[:-1])[0][0] + 2
    assert stuck == 16_777_217 and totals[stuck - 1] == 2**25
    assert round(float(totals[-1]) / 1e8, 3) == 0.336


def test_exercise_5():
    assert round(math.log(2**21) + 0.577, 2) == 15.13
    k = 2**48
    assert f"{k:.2e}" == "2.81e+14" and round(math.log(k), 2) == 33.27
    assert 32 < math.log(k) + 0.58 < 64
    assert round(k / 1e9 / 86400, 1) == 3.3


def test_exercise_6():
    assert 1e16 + 1.0 - 1e16 == 0.0 and 1e16 - 1e16 + 1.0 == 1.0
    assert math.fsum([1e16, 1.0, -1e16]) == 1.0
    assert sum(sorted([1e16, 1.0, -1e16], key=abs)) == 0.0
    assert round(2.22e-16 * 1e16 / 2, 1) == 1.1


def test_exercise_7_bounds_and_values():
    m = load("pairwise")
    x = np.full(10_000_000, np.float32(0.1))
    assert float(m.pairwise(x)) == 1_000_000.0 == float(np.float32(float(np.sum(x, dtype=np.float64))))
    terms = 1 / np.arange(1, 10_000_001, dtype=np.float32)
    exact = float(np.sum(terms, dtype=np.float64))
    assert f"{float(m.pairwise(terms)):.6f}" == "16.695314" and f"{exact:.6f}" == "16.695311"
    half_eps = float(np.finfo(np.float32).eps) / 2
    assert round(half_eps * 24 * 1e6, 2) == 1.43 and f"{half_eps * 24 * exact:.1e}" == "2.4e-05"
    assert abs(float(m.pairwise(terms)) - exact) < half_eps * 24 * exact


@pytest.mark.reference
def test_exercise_7_np_sum_digits():
    x = np.full(10_000_000, np.float32(0.1))
    assert f"{float(np.sum(x)):.2f}" == "999989.44"
    assert f"{float(np.sum(1 / np.arange(1, 10_000_001, dtype=np.float32))):.6f}" == "16.695326"


def test_exercise_8_all_six_rows():
    per_tick = 0.1 - int(0.1 * 2**23) / 2**23
    assert int(0.1 * 2**23) == 838860
    assert f"{0.8 / 2**23:.4e}" == "9.5367e-08"
    assert f"{0.3433 / 3_600_000:.2e}" == "9.54e-08"
    table = {1: 0.0034, 8: 0.0275, 20: 0.0687, 48: 0.1648, 72: 0.2472, 100: 0.3433}
    for hours, printed in table.items():
        assert round(hours * 36_000 * per_tick, 4) == printed
    assert round(687 / 0.3433, -2) == 2000


def test_problem_part_1():
    assert 0.1 * 2**27 == pytest.approx(13421772.8) and 2**23 <= 13421773 < 2**24
    assert float(np.float32(0.1)) == 13421773 * 2.0**-27
    assert f"{0.2 * 2.0**-27:.2e}" == "1.49e-09"
    assert round(3_600_000 * 1.49e-9, 5) == 0.00536
    assert f"{3_600_000 * 5.55e-18:.1e}" == "2.0e-11"


def test_problem_table():
    m = load("drifting_timer")
    rows = {j: (gap, step) for j, gap, step in m.step_table(15, 21)}
    assert rows[15] == (0.00390625, 0.1015625) and rows[16] == (0.0078125, 0.1015625)
    assert rows[17] == (0.015625, 0.09375) and rows[18] == (0.03125, 0.09375)
    assert rows[19] == (0.0625, 0.125) and rows[20] == (0.125, 0.125)
    assert float(np.float32(2.0**21) + np.float32(0.1)) == 2.0**21


def test_problem_stopping_estimate():
    widths = [(2**15, 0.1015625), (2**16, 0.1015625), (2**17, 0.09375), (2**18, 0.09375), (2**19, 0.125), (2**20, 0.125)]
    ticks = [round(w / s) for w, s in widths]
    assert ticks == [322639, 645278, 1398101, 2796203, 4194304, 8388608]
    assert round((327680 + sum(ticks)) / 1e6, 2) == 18.07
    assert round(2_097_152 / 86_400, 1) == 24.3 and 2_592_000 > 2_097_152


def test_problem_estimates_by_the_printed_path():
    assert round(-(1 - 15 / 16) * (360_000 - 131_072)) == -14308
    a, b, c = 2**15 * (1 - 0.1 / 0.1015625), 2**16 * (1 - 0.1 / 0.1015625), 2**17 * (1 - 0.1 / 0.09375)
    assert (round(a, 1), round(b, 1), round(c, 1)) == (504.1, 1008.2, -8738.1)
    assert round(a + b + c, 1) == -7225.8
    assert round(2**18 + 7225.8, 1) == 269369.8
    rest = -(360_000 - 269_369.8) / 16
    assert round(rest, 1) == -5664.4
    assert round(a + b + c + rest) == -12890


def test_problem_exact_drift():
    m = load("drifting_timer")
    readings = m.clock(3_600_000)
    assert f"{float(readings[-1]):.2f}" == "347024.78"
    drift = float(readings[-1]) - 360_000
    assert f"{drift:.2f}" == "-12975.22"
    assert round(abs(drift) / 3600, 1) == 3.6 and round(100 * abs(drift) / 360_000, 1) == 3.6
    assert round(abs(-14308 - drift)) == 1333 and round(abs(-12890 - drift)) == 85
    assert f"{abs(drift) / 0.00536:.1e}" == "2.4e+06"


def test_problem_drift_signs():
    m = load("drifting_timer")
    want = {1: 1.16, 8: -74.88, 24: 745.84, 50: -1725.22, 150: -24225.22, 200: 17937.06}
    for hours, printed in want.items():
        assert round(float(m.clock(hours * 36_000)[-1]) - hours * 3600.0, 2) == printed


def test_problem_stops_where_it_says():
    m = load("drifting_timer")
    clock = m.clock(18_100_000)
    stuck = np.nonzero(clock[1:] == clock[:-1])[0][0] + 2
    assert stuck == 18_073_721 and clock[stuck - 1] == 2.0**21 and np.all(clock[stuck - 1 :] == 2.0**21)
    assert round(stuck * 0.1 / 86_400, 1) == 20.9


def test_problem_integer_clock():
    assert f"{2.0**-35:.1e}" == "2.9e-11"
    assert float(np.spacing(360_000.0)) == 2.0**-34
    assert 3_600_000 / 10 == 360_000.0
    assert round((2**31 - 1) * 0.1 / (365.25 * 86_400), 1) == 6.8
    assert f"{(2**63 - 1) * 0.1 / (365.25 * 86_400):.1e}" == "2.9e+10"
    # Mutant: a float32 count of ticks would stall; the integer one does not.
    assert np.float32(2**24) + 1 == 2**24 and np.int64(2**24) + 1 == 2**24 + 1


def test_interview_numbers():
    assert float(np.spacing(np.float32(1.8e9))) == 128.0
    assert np.float32(2**24) + 1 == 2**24
    half = float(np.finfo(np.float64).eps) / 2
    assert f"{half * (1e10) ** 2 / 2:.1e}" == "5.6e+03"
    assert f"{half * (1e10) ** 2 / 2 / 1e10:.1e}" == "5.6e-07"
    assert 2**33 <= 1e10 < 2**34 and f"{2.0 ** (33 - 52):.1e}" == "1.9e-06"
    assert f"{1 / (float(np.finfo(np.float32).eps) / 2):.1e}" == "1.7e+07"
