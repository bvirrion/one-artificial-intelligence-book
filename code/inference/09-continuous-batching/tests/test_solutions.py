"""Every number in chapter 9's solutions that does not depend on the machine, recomputed; the reference tests run the
exercise scripts and check what they print that is not a time (ex4, ex5 and ex7 are simulations: their digits are
exact)."""
import math
import subprocess
import sys
from pathlib import Path

import pytest
from lab.servesim import Cost

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"


def test_exercise_1_little():
    assert 30 * 0.2 == pytest.approx(6) and 30 * 0.15 == pytest.approx(4.5)
    tail = 1 - sum(math.exp(-4.5) * 4.5**k / math.factorial(k) for k in range(9))  # P(N > 8), N Poisson of mean 4.5
    assert round(100 * tail) == 4


def test_exercise_2_static_batch():
    outputs = [12, 20, 9, 15, 30, 11, 18, 100]
    assert max(outputs) - 1 == 99 and 8 * 99 == 792
    assert sum(o - 1 for o in outputs) == 207 and round(100 * 207 / 792) == 26 and 792 - 207 == 585
    assert 99 + 9 == 108 and 207 + 9 == 216
    assert 8 + 9 < 99  # the ninth, in request 2's slot, ends inside the long request's steps


def test_exercise_3_line():
    t_b = (5.875 - 1.493) / 63
    assert round(t_b, 4) == 0.0696 and round(1.493 - t_b, 3) == 1.423
    assert round(1 / 1.493e-3) == 670 and round(8 / ((1.423 + 8 * t_b) * 1e-3), -1) == 4040
    assert round(8 / 2.061e-3, -1) == 3880 and round(64 / 5.875e-3, -1) == 10890
    assert round(1.423 + 2 * t_b, 2) == 1.56 and round(100 * (1 - 1.5622 / 2.148)) == 27


def test_exercise_4_limits():
    assert round(1 / (1 - 0.34), 2) == 1.52 and round(1 / (1 - 0.57), 2) == 2.33  # 1.53 and 2.32 from unrounded shares


def test_exercise_5_capacity():
    torch = Cost(1.4e-3, 0.2e-3, 0.0, 0.07e-3)
    per_ms = [b / (1.4 + 0.2 * b) for b in (1, 8, 16, 64)]
    assert per_ms[0] == 0.625 and [round(x, 2) for x in per_ms[1:]] == [2.67, 3.48, 4.51]
    assert 45 * 56 == 2520 and round(1000 * torch.prefill(16), 2) == 2.52 and round(45 * torch.prefill(16), 2) == 0.11
    assert 2.67 * (1 - 0.113) * 1000 < 2520 < 3.48 * (1 - 0.113) * 1000
    assert round(90 * torch.prefill(16), 2) == 0.23 and round(4.51 * (1 - 0.227), 1) == 3.5 and 3.5 * 1000 < 5040
    cpp = Cost(0.0, 0.1e-3, 0.0, 0.05e-3)
    assert round(1 / cpp.t_b) == 10_000
    assert round(100 * 45 * (56 * cpp.t_b + 16 * 0.05e-3)) == 29 and round(100 * 90 * (56 * cpp.t_b + 16 * 0.05e-3)) == 58


def test_exercise_6_correction():
    assert 188 - 163 == 25 and round(2.0 / 0.080) == 25
    assert abs(1901.8 - 1954.3) / 1954.3 < 0.03 and 552.6 / 1878.8 < 1 / 3


def test_exercise_7_gaps():
    cost = Cost(1.4e-3, 0.2e-3, 0.0, 0.07e-3)
    assert round(1000 * cost.prefill(1024), 1) == 73.1 and round(1000 * cost.prefill(1536), 1) == 108.9
    assert round(73.1 + 2.0, 1) == 75.1 and round(108.9 + 2.2, 1) == 111.1
    assert round(1.4 + 8 * 0.2 + 0.07 * 256, 1) == 20.9 and 1536 / 256 == 6 and round(5 * 1.4) == 7
    assert round(4 * 108.9 / 1000, 2) == 0.44 and 250 < (1 - 0.436) / 2.2e-3 < 350 and 250 < (1 - 0.292) / 2.0e-3 < 360


def test_exercise_8_crossover():
    assert round((0.508 + 0.0712) / 0.0014028) == 413
    assert round((3.087 - 1.261) / 1936 * 1000, 2) == 0.94
    assert 8 * 2000 * 4 * 128 * 2 * 4 == 65_536_000  # rows, tokens, layers, width, keys and values, bytes


def test_problem_two_runs():
    for (t_a, t_b, p), ceiling, capacity, e2e, in_system in [((1.371, 0.1590, 0.0541), 48.2, 44.3, 0.205, 9.1),
                                                              ((1.530, 0.2270, 0.0903), 37.9, 33.2, 0.233, 7.7)]:
        assert round(8 / (56 * (t_a + 8 * t_b) + 8 * (t_a + 16 * p)) * 1000, 1) == ceiling
        assert round(capacity * e2e, 1) == in_system
    assert round(100 * 44.3 / 48.2) == 92 and round(100 * 33.2 / 37.9) == 88
    assert round(1.25 * 44.3, 1) == 55.4 and round(0.75 * 33.2, 1) == 24.9 and round(1.25 * 33.2, 1) == 41.5
    assert 0.40 < 0.2270 / 0.1590 - 1 < 0.70 and 0.40 < 0.0903 / 0.0541 - 1 < 0.70
    assert 6 < 1.530 / 0.2270 < 1.371 / 0.1590 < 9


@pytest.mark.reference
@pytest.mark.parametrize("script,printed", [
    ("ex4_gain.py", "uniform 16-96: idle share 0.34, so the gain is at most 1.53"),
    ("ex4_gain.py", "  t_a/t_b  1000: gain 1.45"),
    ("ex4_gain.py", "lognormal chat: idle share 0.57, so the gain is at most 2.32"),
    ("ex4_gain.py", "  t_a/t_b  1000: gain 2.24"),
    ("ex5_slots.py", "PyTorch  rate  45/s, slots 1-64:   0.0   0.1   0.2   6.6  43.9  43.9  43.9"),
    ("ex5_slots.py", "C++      rate  90/s, slots 1-64:  89.2  89.2  89.2  89.2  89.2  89.2  89.2"),
    ("ex7_prefill.py", "prompts of 1024 tokens: prefill   73.1 ms; ITL p50   2.0 ms, p99   75.3 ms; TTFT p90  140.4 ms"),
    ("ex7_prefill.py", "prompts of 1536 tokens: prefill  108.9 ms; ITL p50   2.2 ms, p99  111.7 ms; TTFT p90  347.4 ms"),
    ("ex6_correct.py", "closed, corrected"),
    ("ex8_context.py", "with context:    t_a"),
    ("pb_capacity.py", "3. simulated capacity at TTFT p90 <= 250 ms:"),
])
def test_exercise_scripts(script, printed):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, check=True,
                         cwd=EXERCISES.parent).stdout
    assert printed in out
