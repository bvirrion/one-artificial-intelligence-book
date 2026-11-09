"""What the chapter claims, run from its steps, with mutants: the same code with the cause removed must lose the effect."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"
TERMS = 1 / np.arange(1, 10_000_001, dtype=np.float32)


def load(step):
    spec = importlib.util.spec_from_file_location(f"mth01_{step}", STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_source(step, *replacements):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    for old, new in replacements:
        assert old in source, old
        source = source.replace(old, new)
    names = {}
    exec(source, names)
    return names


def test_integers_wrap_silently_and_python_integers_do_not():
    a = np.array([127], dtype=np.int8)
    assert (a + 1)[0] == -128
    assert (np.array([3], dtype=np.uint8) - 5)[0] == 254
    assert np.prod(np.arange(1, 21)) == math.factorial(20)
    assert np.prod(np.arange(1, 22)) != math.factorial(21)
    assert np.prod(np.arange(1, 26)) > 0 and np.prod(np.arange(1, 26)) != math.factorial(25)


def test_out_of_bounds_python_integer_raises():
    with pytest.raises(OverflowError, match="300 out of bounds"):
        np.array([127], dtype=np.int8) + 300


def test_a_tenth_and_its_neighbours():
    assert np.nextafter(0.3, 1.0) == 0.1 + 0.2
    assert 0.5 + 0.25 == 0.75
    assert (0.1).as_integer_ratio()[1] == 2**55


@pytest.mark.parametrize("x,k", [(1000.0, 9), (300000.0, 18), (1e8, 26), (1.5, 0)])
def test_gap_formula_float32(x, k):
    assert float(np.spacing(np.float32(x))) == 2.0 ** (k - 23)


def test_rounding_bound_on_many_numbers():
    rng = np.random.default_rng(0)
    x = np.exp(rng.uniform(-20, 20, 10_000))
    relative = np.abs(x.astype(np.float32).astype(np.float64) - x) / x
    assert relative.max() <= float(np.finfo(np.float32).eps) / 2


def test_absorption_is_half_a_gap_and_ties_go_even():
    x = 1e16
    assert x + 0.9 == x and x + 1.0 == x and x + 1.1 == x + 2 and x + 3.0 == x + 4 and x + 5.0 == x + 4


def test_counter_stalls_only_above_two_to_the_24(capsys):
    stuck = run_source("s08_stuck_counter")
    assert stuck["n"] == 2**24 and stuck["steps"] == stuck["budget"]
    # Mutant: a target below the stall. Now the loop ends on its own, so the stall was not the budget's doing.
    fine = run_source("s08_stuck_counter", ("target = 16_777_220", "target = 16_777_215"))
    assert fine["n"] == 16_777_215 and fine["steps"] < fine["budget"]


def test_cumsum_is_the_plain_running_sum():
    total = np.float32(0)
    for term in TERMS[:3000]:
        total = total + term
    assert total == np.cumsum(TERMS[:3000])[-1]


def test_sum_depends_on_order_because_of_float32():
    up, down = np.cumsum(TERMS)[-1], np.cumsum(TERMS[::-1])[-1]
    assert abs(float(up) - 15.40) < 0.01 and abs(float(down) - 16.69) < 0.01
    # Mutant: the same code in float64. The order no longer shows at this scale.
    names = run_source("s09_sum_up_down", ("dtype=np.float32", "dtype=np.float64"))
    assert abs(names["up"][-1] - names["true"]) < 1e-10 and abs(names["down"][-1] - names["true"]) < 1e-10


def test_the_stall_and_the_overshoot_before_it():
    up = np.cumsum(TERMS)
    stuck = 2**21
    assert np.all(up[stuck - 1 :] == up[-1])
    assert up[stuck - 2] != up[-1] or up[stuck - 3] != up[stuck - 2]
    # Before the stall every term is rounded up to one whole gap: the reason the sum overshoots.
    steps = np.diff(up[2**20 + 10 : 2**21 - 10])
    assert np.all(steps == 2.0**-20)
    lost = float(np.sum(1 / np.arange(2.0**21 + 1, 10_000_001.0)))
    assert abs(lost - 1.56) < 0.01


def test_the_error_bound_holds_on_several_sums():
    half_eps = float(np.finfo(np.float32).eps) / 2
    for terms in (TERMS, TERMS[::-1], np.full(1_000_000, np.float32(0.1))):
        exact = np.cumsum(terms.astype(np.float64))
        assert abs(float(np.cumsum(terms)[-1]) - exact[-1]) <= half_eps * np.sum(exact[1:])


def test_a_binary_tick_does_not_drift():
    # Mutant of the three sums: 0.125 needs no rounding, so copies of it sum exactly.
    x = np.full(3_600_000, np.float32(0.125))
    assert float(np.cumsum(x)[-1]) == 450000.0


def test_float_equality_loops():
    names = run_source("s13_float_equality")
    assert names["steps"] == 11  # the second loop leaves its count behind
    x = 0.0
    for _ in range(10):
        x += 0.1
    assert x != 1.0 and x < 1.0
    assert np.isclose(1e-9, 2e-9) and not np.isclose(1e-9, 2e-9, atol=0)


def test_nan_and_inf_edges():
    with np.errstate(all="ignore"):
        assert np.exp(710.0) == np.inf and np.isfinite(np.exp(709.0))
        assert np.exp(-745.0) > 0 and np.exp(-746.0) == 0
        assert np.isnan(0 * np.inf) and np.isnan(np.inf - np.inf)
    assert np.nan != np.nan


def test_best_so_far_depends_on_where_the_nan_lands():
    m = load("s15_min_with_nan")
    nan = float("nan")
    assert math.isnan(m.best_so_far([nan, 0.9, 0.5, 0.2]))
    assert m.best_so_far([0.9, 0.5, nan, 0.2]) == 0.2
    # Without the NaN, the tracker is right: the NaN is the cause.
    assert m.best_so_far([0.9, 0.5, 0.2]) == 0.2


def test_underflow_counts_and_logs():
    assert np.prod(np.full(80, 1e-4)) > 0 and np.prod(np.full(81, 1e-4)) == 0
    assert np.prod(np.full(11, 1e-4, dtype=np.float32)) > 0 and np.prod(np.full(12, 1e-4, dtype=np.float32)) == 0
    assert abs(np.sum(np.log(np.full(100, 2e-4))) - np.sum(np.log(np.full(100, 1e-4))) - 100 * math.log(2)) < 1e-9
