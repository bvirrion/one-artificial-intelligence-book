"""Every number in chapter 5's solutions, recomputed. The reference tests read lab.nas's cache, or train (minutes)."""
import subprocess
import sys
from math import comb
from pathlib import Path

import pytest
from lab.gpt import GPTConfig
from lab.nas import count_params, flops_per_token

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"


def test_exercise_1():
    block = 4 * 96 + 4 * 96**2 + (96 * 384 + 384 + 384 * 96 + 96)
    assert block == 111_456 and 528 * 96 == 50_688 and 64 * 96 == 6_144
    assert 50_688 + 6_144 + 3 * block + 192 + 50_688 == 442_080 == count_params(GPTConfig(528, 96, 2, 3, 64, 4))
    matrices = 3 * (4 * 96**2 + 2 * 96 * 384) + 528 * 96
    assert matrices == 382_464 and 3 * 2 * 2 * 32 * 96 == 36_864
    assert 2 * matrices + 36_864 == 801_792 == flops_per_token(GPTConfig(528, 96, 2, 3, 64, 4), 32)


def test_exercise_3():
    quarter = [3, 4, 1, 2, 5, 6, 8, 7, 9, 10]
    d2 = sum((q - f) ** 2 for f, q in enumerate(quarter, start=1))
    assert d2 == 18 and round(1 - 6 * d2 / (10 * 99), 3) == 0.891
    reversed_pairs = sum(quarter[i] > quarter[j] for i in range(10) for j in range(i + 1, 10))
    assert reversed_pairs == 5 and round((45 - 2 * reversed_pairs) / 45, 3) == 0.778


def test_exercise_4_and_8():
    assert round(3.4413 - 3.4089, 3) == 0.032
    assert round(1 - comb(39, 10) / comb(42, 10), 3) == 0.568 and round(10 / 42, 3) == 0.238


def test_problem():
    assert round(1 - (32 * 31 * 30) / (42 * 41 * 40), 3) == 0.568
    assert next(n for n in range(1, 43) if n / 42 >= 0.9) == 38
    assert 32 / 16 + 16 / 8 + 8 / 4 + 4 / 2 + 2 == 10
    top = [3.4413, 3.4471, 3.5785, 3.5799, 3.6154]
    assert [round(b - a, 4) for a, b in zip(top, top[1:], strict=False)] == [0.0058, 0.1314, 0.0014, 0.0355]
    assert 2**-5 < 0.05 < 2**-4
    assert 942_848 - 844_544 == 98_304


@pytest.mark.reference
@pytest.mark.parametrize("script,printed", [
    ("ex4_beyond_edge.py", " 64   1      96,768   1033  3.4089\n 96   1     163,584    611  3.5196"),
    ("ex5_halving_eta4.py", " 1 candidates at budget 1.0000: best 3.5785; spent 3.00\npick: d 64, heads 2, layers 1, ff 4"),
    ("ex6_finetune_subnets.py", "     2     256      3.4026  3.7440\nSpearman -0.929"),
    ("ex7_darts_delay2.py", "step 1500: edge 1 skip conv pool 0.27 0.46 0.27   edge 2 0.27 0.46 0.27\n"
                            "DARTS picks ['conv', 'conv']"),
    ("ex8_random_draws.py", "a draw of 10 contains one of the top 1: 0.240\na draw of 10 contains one of the top 3: 0.569"),
    ("pb_search.py", "quarter-budget winner: d 64, heads 4, layers 1, ff 2; full-budget rank 2\n"
                     "2 heads against 4, same shape: gaps from 0.0013 to 0.3372, median 0.0102"),
])
def test_exercise_scripts(script, printed):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, check=True).stdout
    assert printed in out
